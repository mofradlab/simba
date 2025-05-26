import math
from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.nn import Parameter

from torch_geometric.nn.conv import HGTConv
from torch_geometric.nn.dense import HeteroDictLinear, HeteroLinear
from torch_geometric.nn.inits import ones
from torch_geometric.nn.parameter_dict import ParameterDict
from torch_geometric.typing import Adj, EdgeType, Metadata, NodeType
from torch_geometric.utils import softmax
from torch_geometric.utils.hetero import construct_bipartite_edge_index


class HGTConvEdge(HGTConv):
    """
    Extension of PyG's HGTConv that accepts external edge_weight_dict to modulate attention.
    """
    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Adj],
        edge_weight_dict: Optional[Dict[EdgeType, Tensor]] = None,
    ) -> Dict[NodeType, Optional[Tensor]]:
        F = self.out_channels
        H = self.heads
        D = F // H

        # 1) Compute K, Q, V
        kqv_dict = self.kqv_lin(x_dict)
        k_dict, q_dict, v_dict = {}, {}, {}
        for key, val in kqv_dict.items():
            k, q, v = torch.tensor_split(val, 3, dim=1)
            k_dict[key] = k.view(-1, H, D)
            q_dict[key] = q.view(-1, H, D)
            v_dict[key] = v.view(-1, H, D)

        # 2) Flatten Q and prepare K/V and relation offsets
        q, dst_offset = self._cat(q_dict)
        k, v, src_offset = self._construct_src_node_feat(
            k_dict, v_dict, edge_index_dict)

        # 3) Build combined edge_attr_dict for passing to construct_bipartite_edge_index
        # This dictionary should use the original EdgeType (tuple) as keys.
        bipartite_edge_attr_dict: Dict[EdgeType, Tensor] = {}
        for edge_type_tuple, adj in edge_index_dict.items():
            # Use the original tuple edge_type for p_rel lookup as well, assuming p_rel uses string keys.
            p_rel_key = '__'.join(edge_type_tuple)
            p = self.p_rel[p_rel_key]              # [1, H]
            E = adj.size(1)
            p = p.expand(E, -1)             # [E, H]
            
            current_edge_attr = p # Default to p_rel
            if edge_weight_dict and edge_type_tuple in edge_weight_dict:
                w = edge_weight_dict[edge_type_tuple]
                # Ensure w has the same number of dimensions as p for broadcasting, or is [E, 1] or [E, H]
                if w.dim() == 1: # if w is [E], unsqueeze to [E,1]
                    w = w.unsqueeze(-1)
                # If w is [E,H] it will broadcast with p [E,H] (element-wise)
                # If w is [E,1] it will broadcast with p [E,H]
                current_edge_attr = p * w # Element-wise product, broadcasts w if it's [E,1]
            
            bipartite_edge_attr_dict[edge_type_tuple] = current_edge_attr

        # 4) Construct global edge_index + edge_attr
        edge_index, edge_attr = construct_bipartite_edge_index(
            edge_index_dict,
            src_offset,
            dst_offset,
            edge_attr_dict=bipartite_edge_attr_dict, # Pass the dict with EdgeType keys
            num_nodes=k.size(0),
        )

        # 5) Message passing
        out = self.propagate(edge_index, k=k, q=q, v=v, edge_attr=edge_attr)

        # 6) Reconstruct and transform per-node-type outputs
        out_dict: Dict[NodeType, Optional[Tensor]] = {}
        for node_type, start in dst_offset.items():
            end = start + q_dict[node_type].size(0)
            if node_type in self.dst_node_types:
                out_dict[node_type] = out[start:end]

        a_dict = self.out_lin({
            n: torch.nn.functional.gelu(v) if v is not None else v
            for n, v in out_dict.items()
        })

        # 7) Apply skip & return
        for ntype, h in out_dict.items():
            h2 = a_dict[ntype]
            if h2.size(-1) == x_dict[ntype].size(-1):
                alpha = self.skip[ntype].sigmoid()
                h2 = alpha * h2 + (1 - alpha) * x_dict[ntype]
            out_dict[ntype] = h2

        return out_dict
