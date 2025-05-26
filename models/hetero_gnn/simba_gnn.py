import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import Linear, LayerNorm
from .hgtconv_edge import HGTConvEdge
from torch_geometric.utils import dropout_edge
import numpy as np
from torch_geometric.data import HeteroData
from torch_scatter import scatter_mean, scatter_sum
from torch_geometric.utils import softmax as pyg_softmax

class HeteroGNN(nn.Module):
    _forward_debug_counters = {"ssl": 0, "supervised": 0, "finetune": 0, "inference": 0}
    _max_forward_debug_prints_per_stage = 2

    def __init__(self, node_features, d_model=768, num_layers=3, num_heads=12, dropout=0.2, edge_dropout=0.1, feature_mask=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.edge_dropout = edge_dropout
        self.feature_mask = feature_mask
        
        self.node_features = node_features
        
        self.node_encoders = nn.ModuleDict()
        for node_type, in_dim in node_features.items():
            self.node_encoders[node_type] = Linear(in_dim, d_model)
        
        node_types = list(node_features.keys())
        
        edge_types = [
            ('microbe', 'has', 'pathway'),
            ('pathway', 'rev_has', 'microbe'),
            ('microbe', 'sim', 'microbe'),
            ('microbe', 'prod', 'metabolite'),
            ('metabolite', 'rev_prod', 'microbe'),
            ('metabolite', 'cons', 'microbe'),
            ('microbe', 'rev_cons', 'metabolite')
        ]
        
        self.metadata = (node_types, edge_types)
        
        self.convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        for _ in range(num_layers):
            conv = HGTConvEdge(
                in_channels=d_model,
                out_channels=d_model,
                metadata=self.metadata,
                heads=num_heads
            )
            self.convs.append(conv)
            
            layer_norm_dict = nn.ModuleDict()
            dropout_dict = nn.ModuleDict()
            for node_type in node_types:
                layer_norm_dict[node_type] = LayerNorm(d_model)
                dropout_dict[node_type] = nn.Dropout(dropout)
            
            self.layer_norms.append(layer_norm_dict)
            self.dropouts.append(dropout_dict)
        
        self.presence_head = Linear(d_model, 1)
        self.abundance_head = Linear(d_model, 1)
        self.flux_head = Linear(d_model, 1)
    
    def to_bfloat16(self):
        self.bfloat16_applied = True
        for param in self.parameters():
            param.data = param.data.to(torch.bfloat16)
        return self
    
    def forward(self, data, return_embeddings=False, stage="supervised"):
        x_dict_original = {}
        for node_type, x_feat in data.x_dict.items():
            if hasattr(self, 'bfloat16_applied') and x_feat.dtype != torch.bfloat16:
                x_dict_original[node_type] = x_feat.to(torch.bfloat16)
            else:
                x_dict_original[node_type] = x_feat

        # Determine if the batch is simulation data
        is_simulation_batch = False
        if hasattr(data, 'is_experimental') and data.is_experimental is not None and data.is_experimental.numel() > 0:
            is_simulation_batch = not data.is_experimental[0].item()

        x_dict_processed = {}
        if self.training and self.feature_mask > 0 and stage != "finetune":
            for node_type, x_val in x_dict_original.items():
                apply_masking_to_this_type = True
                                
                if apply_masking_to_this_type:
                    if x_val.size(0) > 0: 
                        node_feature_mask = torch.rand(x_val.size(0), device=x_val.device) > self.feature_mask
                        temp_x = x_val.clone()
                        temp_x[~node_feature_mask] = 0.0 
                        x_dict_processed[node_type] = temp_x
                    else:
                        x_dict_processed[node_type] = x_val # No nodes to mask
                else:
                    x_dict_processed[node_type] = x_val # Masking skipped for this type/condition
        else:
            x_dict_processed = x_dict_original
        
        # Encode node features
        h_dict = {}
        for node_type, x_enc_in in x_dict_processed.items():
            if node_type not in self.node_encoders:
                raise KeyError(f"Node type '{node_type}' not found in node_encoders. Available types: {list(self.node_encoders.keys())}")
            
            if isinstance(x_enc_in, list): x_enc_in = torch.tensor(x_enc_in, device=next(self.parameters()).device)
            if x_enc_in.dim() == 1: x_enc_in = x_enc_in.unsqueeze(0)
            
            encoded_x = self.node_encoders[node_type](x_enc_in)
            
            if stage == "finetune":
                h_dict[node_type] = encoded_x
            else: # Not finetune, apply F.dropout conditionally
                apply_f_dropout = True
                                
                if apply_f_dropout:
                    h_dict[node_type] = F.dropout(encoded_x, p=self.dropout, training=self.training)
                else:
                    h_dict[node_type] = encoded_x
        
        # Initial edge_index and edge_attr from data object
        processed_edge_index_dict = data.edge_index_dict
        raw_edge_weight_dict = {}
        for etype in data.edge_index_dict.keys():
            if hasattr(data[etype], 'edge_attr') and data[etype].edge_attr is not None:
                attr = data[etype].edge_attr
                if attr.ndim == 2 and attr.shape[1] == 1: raw_edge_weight_dict[etype] = attr.squeeze(-1)
                elif attr.ndim == 1: raw_edge_weight_dict[etype] = attr
        
        final_processed_edge_index_dict = {}
        final_processed_edge_weight_dict = {} if raw_edge_weight_dict else None # Initialize based on whether raw_edge_weight_dict has keys


        if self.training and self.edge_dropout > 0 and stage != "finetune":
            for edge_type, edge_index_val in processed_edge_index_dict.items():
                edge_attr_val = raw_edge_weight_dict.get(edge_type, None)
                edge_index_adj, edge_mask = dropout_edge(
                    edge_index_val, p=self.edge_dropout, 
                    force_undirected=False, training=self.training
                )
                final_processed_edge_index_dict[edge_type] = edge_index_adj
                if final_processed_edge_weight_dict is not None and edge_attr_val is not None and edge_attr_val.numel() > 0:
                    final_processed_edge_weight_dict[edge_type] = edge_attr_val[edge_mask]
                elif final_processed_edge_weight_dict is not None and edge_type in raw_edge_weight_dict: # Handle case where edge_attr might be None or empty
                        final_processed_edge_weight_dict[edge_type] = raw_edge_weight_dict[edge_type] # Keep original if no specific masking needed or possible
            
            processed_edge_weight_dict_for_conv = final_processed_edge_weight_dict
            processed_edge_index_dict_for_conv = final_processed_edge_index_dict
        else:
            processed_edge_weight_dict_for_conv = raw_edge_weight_dict
            processed_edge_index_dict_for_conv = processed_edge_index_dict
        
        # Apply HGT layers
        for i, conv_layer in enumerate(self.convs):
            layer_norm_module_dict = self.layer_norms[i]
            dropout_module_dict = self.dropouts[i]
            
            final_edge_weight_dict_for_layer = None
            if processed_edge_weight_dict_for_conv:
                final_edge_weight_dict_for_layer = {}
                for edge_type, edge_attr_val in processed_edge_weight_dict_for_conv.items():
                    if edge_attr_val is not None and edge_attr_val.numel() > 0: # Check if not None and not empty
                        if hasattr(self, 'bfloat16_applied') and edge_attr_val.dtype != torch.bfloat16:
                            final_edge_weight_dict_for_layer[edge_type] = edge_attr_val.to(torch.bfloat16)
                        else:
                            final_edge_weight_dict_for_layer[edge_type] = edge_attr_val
                    # else: if edge_attr_val is None or empty, it won't be added to the dict for HGTConvEdge
            
            h_dict_conv = conv_layer(h_dict, processed_edge_index_dict_for_conv, edge_weight_dict=final_edge_weight_dict_for_layer)
            
            temp_h_dict = {}
            for node_type, node_tensor_conv_out in h_dict_conv.items():
                node_tensor_processed = node_tensor_conv_out
                if node_tensor_processed.numel() > 0:
                    if node_type in layer_norm_module_dict:
                        node_tensor_processed = layer_norm_module_dict[node_type](node_tensor_processed)
                    
                    if stage != "finetune" and self.training: # General condition for dropout
                        apply_layer_dropout = True
                                                
                        if apply_layer_dropout and node_type in dropout_module_dict:
                            node_tensor_processed = dropout_module_dict[node_type](node_tensor_processed)
                temp_h_dict[node_type] = node_tensor_processed
            h_dict = temp_h_dict
        
        if return_embeddings:
            return h_dict
        
        out = {'embeddings': h_dict}
        
        if 'microbe' in h_dict and h_dict['microbe'].numel() > 0:
            microbe_embeddings = h_dict['microbe']
            out['presence'] = {'microbe': self.presence_head(microbe_embeddings)}
            
            # inside forward, after you have `data` and `h_dict['microbe']`:
            microbe_embeddings = h_dict['microbe']               # [N_total_microbes, d_model]
            logits  = self.abundance_head(microbe_embeddings)    # [N_total_microbes, 1]
            logits  = logits.squeeze(-1)                         # [N_total_microbes]

            batch_index = data['microbe'].batch                  # [N_total_microbes] -> graph id per node
            probs = pyg_softmax(logits, batch_index).unsqueeze(-1)
            out['abundance'] = {'microbe': probs}
        else:
            out['presence'] = {'microbe': torch.empty(0, 1, device=next(self.parameters()).device)}
            out['abundance'] = {'microbe': torch.empty(0, 1, device=next(self.parameters()).device)}

        if 'metabolite' in h_dict and h_dict['metabolite'].numel() > 0:
            metabolite_embeddings = h_dict['metabolite']
            out['flux'] = {'metabolite': self.flux_head(metabolite_embeddings)}
        else:
            out['flux'] = {'metabolite': torch.empty(0, 1, device=next(self.parameters()).device)}
            
        return out
    
    def compute_similarity(self, x1, x2):
        x1_norm = F.normalize(x1, p=2, dim=1)
        x2_norm = F.normalize(x2, p=2, dim=1)
        return torch.mm(x1_norm, x2_norm.transpose(0, 1))
