import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR, ConstantLR
import numpy as np
import pandas as pd # For WandB table
import wandb # For WandB table
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score, average_precision_score, precision_recall_fscore_support, accuracy_score
from scipy.stats import spearmanr, kendalltau
from scipy.special import kl_div
from scipy.spatial.distance import jensenshannon

class HeteroGNNTrainer(pl.LightningModule):
    def __init__(self, model, config, stage="supervised", edge_drop=0.1, feature_mask=0.1, log_every_n_steps=10):
        super().__init__()
        self.model = model
        self.config = config
        self.stage = stage
        self.edge_drop = edge_drop
        self.feature_mask = feature_mask
        self.log_every_n_steps = log_every_n_steps
        self.step_counter = 0
        self.validation_step_counter = 0
        
        # Save hyperparameters except model
        self.save_hyperparameters(ignore=["model"])
        
        # Get stage-specific config
        # Direct access to avoid hiding potential errors
        stage_config = config.training.stages[self.stage]
        
        # Setup presence loss - check if both the loss type AND its specific parameters exist
        has_stage_presence_name = (hasattr(stage_config.loss, 'presence') and 
                                 hasattr(stage_config.loss.presence, 'name'))
        presence_name = stage_config.loss.presence.name if has_stage_presence_name else config.training.loss.presence.name
        self.presence_loss_fn = self._get_loss_fn(presence_name, reduction='mean')
        
        has_stage_presence_weight = (hasattr(stage_config.loss, 'presence') and 
                                   hasattr(stage_config.loss.presence, 'weight'))
        self.presence_weight = stage_config.loss.presence.weight if has_stage_presence_weight else config.training.loss.presence.weight
        
        # Setup abundance loss
        has_stage_abundance_name = (hasattr(stage_config.loss, 'abundance') and 
                                  hasattr(stage_config.loss.abundance, 'name'))
        abundance_name = stage_config.loss.abundance.name if has_stage_abundance_name else config.training.loss.abundance.name
        
        has_stage_abundance_delta = (hasattr(stage_config.loss, 'abundance') and 
                                  hasattr(stage_config.loss.abundance, 'delta'))
        delta = stage_config.loss.abundance.delta if has_stage_abundance_delta else config.training.loss.abundance.delta
        self.abundance_loss_fn = self._get_loss_fn(abundance_name, delta=delta, reduction='none')
        
        has_stage_abundance_weight = (hasattr(stage_config.loss, 'abundance') and 
                                    hasattr(stage_config.loss.abundance, 'weight'))
        self.abundance_weight = stage_config.loss.abundance.weight if has_stage_abundance_weight else config.training.loss.abundance.weight
        
        # Setup rank loss
        has_stage_rank_name = (hasattr(stage_config.loss, 'rank') and 
                             hasattr(stage_config.loss.rank, 'name'))
        rank_name = stage_config.loss.rank.name if has_stage_rank_name else config.training.loss.rank.name
        
        has_stage_rank_margin = (hasattr(stage_config.loss, 'rank') and 
                               hasattr(stage_config.loss.rank, 'margin'))
        margin = stage_config.loss.rank.margin if has_stage_rank_margin else config.training.loss.rank.margin
        self.rank_loss_fn = self._get_loss_fn(rank_name, margin=margin, reduction='mean')
        
        has_stage_rank_weight = (hasattr(stage_config.loss, 'rank') and 
                               hasattr(stage_config.loss.rank, 'weight'))
        self.rank_weight = stage_config.loss.rank.weight if has_stage_rank_weight else config.training.loss.rank.weight
        
        # Setup flux loss
        has_stage_flux_name = (hasattr(stage_config.loss, 'flux') and 
                             hasattr(stage_config.loss.flux, 'name'))
        flux_name = stage_config.loss.flux.name if has_stage_flux_name else config.training.loss.flux.name
        self.flux_pos_weight = None # Needs to be set based on dataset statistics for true weighting
        if self.flux_pos_weight is not None:
            self.flux_loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.flux_pos_weight)
        else:
            self.flux_loss_fn = nn.BCEWithLogitsLoss() # Default, no weighting
        
        has_stage_flux_weight = (hasattr(stage_config.loss, 'flux') and 
                               hasattr(stage_config.loss.flux, 'weight'))
        self.flux_weight = stage_config.loss.flux.weight if has_stage_flux_weight else config.training.loss.flux.weight
        
        # For contrastive learning in SSL stage
        has_contrastive_weight = (hasattr(stage_config.loss, 'contrastive') and 
                                hasattr(stage_config.loss.contrastive, 'weight'))
        self.temperature = 0.1  # Default value
        if has_contrastive_weight:
            # Use the weight as temperature if available
            self.temperature = stage_config.loss.contrastive.weight
        
        # Initialize validation step outputs lists
        self.presence_preds_list = []
        self.presence_targets_list = []
        self.abundance_preds_list = []
        self.abundance_targets_list = []
        self.flux_preds_list = []
        self.flux_targets_list = []
        self._reset_validation_lists()
    
    def _reset_validation_lists(self):
        self.val_outputs_all = [] # To store all necessary data for table logging and metrics
    
    def custom_log(self, name, value, **kwargs):
        # Default batch_size for logging, can be overridden if a specific batch_size for this log is needed
        # PL automatically infers batch_size from dataloader for automatic loss logging if sync_dist=True.
        # For manual logging, providing it can be useful if it varies or is not 1.
        log_batch_size = self.config.training.stages[self.stage].batch_size 
        # Check if batch_size is already in kwargs, if so, use that value
        if 'batch_size' in kwargs:
            log_batch_size = kwargs.pop('batch_size')

        # Prepend stage to validation metric names for clarity in logs
        final_metric_name = name
        if name.startswith("val_"):
            # Remove "val_" prefix, add "{self.stage}_val_" prefix
            metric_base_name = name[len("val_"):]
            final_metric_name = f"{self.stage}_val_{metric_base_name}"
        
        # For training metrics, they are already prefixed with stage in training_step
        # e.g., self.custom_log(f"{self.stage}_train_loss", ...)
        # So, if name already starts with self.stage, use it as is.
        elif name.startswith(f"{self.stage}_"):
            final_metric_name = name
        # For global metrics like learning_rate, gpu_memory_mb, don't add stage prefix unless already part of name
        elif name in ["learning_rate", "gpu_memory_mb"]:
            final_metric_name = name 
            # Ensure it is not prefixed again if called like "train_learning_rate"
            if final_metric_name.startswith("train_") or final_metric_name.startswith("val_") : pass

        self.log(final_metric_name, value, batch_size=log_batch_size, **kwargs)
            
    def _get_loss_fn(self, name, reduction='mean', **kwargs):
        """Get loss function by name with optional parameters."""
        if name == "BCEWithLogitsLoss":
            return nn.BCEWithLogitsLoss(reduction=reduction)
        elif name == "MSELoss":
            return nn.MSELoss(reduction=reduction)
        elif name == "HuberLoss":
            delta = kwargs.get("delta", 1.0)
            return nn.HuberLoss(delta=delta, reduction=reduction)
        elif name == "MarginRankingLoss":
            margin = kwargs.get("margin", 0.0)
            return nn.MarginRankingLoss(margin=margin, reduction=reduction)
        else:
            raise ValueError(f"Unknown loss function: {name}")
    
    def forward(self, batch):
        return self.model(batch, stage=self.stage)
    
    def _parse_model_output(self, output, stage="supervised"):
        """Parse model output which could be a dictionary or a tuple."""
        if isinstance(output, dict):
            # New format (dictionary with nested node types)
            if stage == "ssl":
                # SSL output is typically just embeddings_dict
                return output # Assuming SSL output is already h_dict
            else:
                # For supervised/finetune, predictions are nested
                presence_pred_dict = output.get('presence', {})
                abundance_pred_dict = output.get('abundance', {})
                flux_pred_dict = output.get('flux', {})
                embeddings_dict = output.get('embeddings', {})
                return presence_pred_dict, abundance_pred_dict, flux_pred_dict, embeddings_dict
        else:
            # Old format (tuple) - This path should ideally be deprecated
            # For backward compatibility, or raise error if not expected
            print("Warning: Received model output in old tuple format. Please update model to return dict.")
            return output
    import torch
    import torch.nn.functional as F

    def tweedie_deviance_loss(self, y_true, y_pred, p=1.5, eps=1e-6, reduction='mean'):
        """
        y_true, y_pred: [total_microbes] with y_pred > 0
        p: Tweedie power, 1<p<2 for compound Poisson–Gamma
        """
        mu = y_pred.clamp(min=eps)
        y  = y_true

        # Following the definition of unit deviance for Tweedie:
        term1 = y.pow(2 - p) / ((1 - p) * (2 - p))
        term2 = y * mu.pow(1 - p) / (1 - p)
        term3 = mu.pow(2 - p) / (2 - p)

        dev = 2.0 * (term1 - term2 + term3)

        if reduction == 'mean':
            return dev.mean()
        elif reduction == 'sum':
            return dev.sum()
        else:
            return dev

    def training_step(self, batch, batch_idx):
        self.step_counter += 1
        
        metrics = {} 
        total_loss = torch.tensor(0.0, device=self.device)

        if self.stage == "ssl":
            output_view1 = self.model(batch, stage="ssl", return_embeddings=True)
            output_view2 = self.model(batch, stage="ssl", return_embeddings=True)
            microbe_embeds_v1 = output_view1.get('microbe', torch.empty(0, device=self.device))
            microbe_embeds_v2 = output_view2.get('microbe', torch.empty(0, device=self.device))

            if microbe_embeds_v1.numel() > 0 and microbe_embeds_v2.numel() > 0 and microbe_embeds_v1.shape == microbe_embeds_v2.shape:
                with torch.no_grad():
                    emb_norm = torch.norm(microbe_embeds_v1, dim=1).mean()
                    emb_std = microbe_embeds_v1.std()
                    self.custom_log("train_emb_norm", emb_norm, on_step=True, on_epoch=True, prog_bar=True)
                    self.custom_log("train_emb_std", emb_std, on_step=False, on_epoch=True)
                
                microbe_embeds_v1_norm = F.normalize(microbe_embeds_v1, p=2, dim=1)
                microbe_embeds_v2_norm = F.normalize(microbe_embeds_v2, p=2, dim=1)
                sim_matrix = torch.matmul(microbe_embeds_v1_norm, microbe_embeds_v2_norm.t()) / self.temperature
                numerator = torch.exp(torch.diag(sim_matrix))
                denominator = torch.sum(torch.exp(sim_matrix), dim=1)
                denominator = torch.clamp(denominator, min=1e-8)
                contrastive_loss = -torch.log(numerator / denominator).mean()
                metrics["contrastive_loss"] = contrastive_loss
                total_loss = contrastive_loss 
            else:
                metrics["contrastive_loss"] = torch.tensor(0.0, device=self.device)
        
        else: # Supervised learning or fine-tuning
            output = self.model(batch, stage=self.stage)
            presence_pred_dict, abundance_pred_dict, flux_pred_dict, _ = self._parse_model_output(output, stage=self.stage)
            
            if 'microbe' in presence_pred_dict and hasattr(batch, 'microbe_presence'):
                presence_target = batch.microbe_presence.float()
                presence_pred_logits = presence_pred_dict['microbe']
                pred_ndim = presence_pred_logits.ndim
                target_ndim = presence_target.ndim
                pred_shape = presence_pred_logits.shape
                target_shape = presence_target.shape
                presence_target_for_loss = presence_target
                if pred_shape[0] == target_shape[0]:
                    if pred_shape == target_shape:
                        pass 
                    elif pred_ndim == 2 and pred_shape[1] == 1 and target_ndim == 1:
                        presence_target_for_loss = presence_target.unsqueeze(-1)
                    elif pred_ndim == 1 and target_ndim == 2 and target_shape[1] == 1:
                        presence_target_for_loss = presence_target.squeeze(-1)
                        presence_pred_logits = presence_pred_logits.unsqueeze(-1) 
                    else: 
                        try:
                            num_elements_pred = presence_pred_logits.numel()
                            num_elements_target = presence_target.numel()
                            if num_elements_pred == num_elements_target and num_elements_pred > 0 and pred_shape[0] > 0 and num_elements_pred % pred_shape[0] == 0 :
                                common_dim_0 = pred_shape[0]
                                presence_pred_logits = presence_pred_logits.view(common_dim_0, -1)
                                presence_target_for_loss = presence_target.view(common_dim_0, -1)
                                if presence_pred_logits.shape[1] != 1 or presence_target_for_loss.shape[1] != 1:
                                     presence_pred_logits = None
                            else:
                                presence_pred_logits = None
                        except Exception:
                             presence_pred_logits = None 
                    if presence_pred_logits is not None and presence_pred_logits.numel() > 0 and \
                       presence_target_for_loss.numel() > 0 and presence_pred_logits.shape == presence_target_for_loss.shape:
                        current_presence_loss = self.presence_loss_fn(presence_pred_logits, presence_target_for_loss)
                        metrics["presence_loss"] = current_presence_loss
                        if self.presence_weight > 0: total_loss += self.presence_weight * current_presence_loss
            
            if 'microbe' in abundance_pred_dict and hasattr(batch, 'microbe_abundance') and hasattr(batch, 'microbe_presence'):
                abundance_target_raw = batch.microbe_abundance.float() 
                abundance_pred_probs = abundance_pred_dict['microbe']
                microbe_presence_mask = batch.microbe_presence.bool().squeeze()
                if microbe_presence_mask.ndim == 0: 
                    microbe_presence_mask = microbe_presence_mask.unsqueeze(0)
                if microbe_presence_mask.shape[0] != abundance_target_raw.shape[0]: 
                    microbe_presence_mask = torch.ones_like(abundance_target_raw.squeeze(), dtype=torch.bool)
                if abundance_pred_probs.numel() > 0 and abundance_target_raw.numel() > 0 and abundance_pred_probs.shape == abundance_target_raw.shape and microbe_presence_mask.sum() > 0:
                    # Filter based on presence mask if needed (though KLDiv typically uses full distributions)
                    # For this implementation, we'll use the full distributions as KLDiv expects.
                    # If only present microbes should contribute, masking would be applied here or to the inputs.
                    
                    # abundance_pred = abun_probs # [total_nodes,1] -> This is abundance_pred_probs
                    # abundance_true = batch.microbe_abundance.squeeze(-1) # [total_nodes], sums to 1 per graph -> This is abundance_target_raw.squeeze(-1) if it was squeezed.
                                                                      # However, KLDiv in PyTorch expects log-probabilities for input and probabilities for target.
                                                                      # Let's assume abundance_pred_probs are probabilities and abundance_target_raw are target probabilities.
                    
                    # Ensure shapes are compatible for KLDiv: input [N, C], target [N, C] or input [N], target [N] for unbatched
                    # Assuming abundance_pred_probs and abundance_target_raw are already [total_nodes] or [total_nodes, 1]
                    # And they represent distributions (or values that can be normalized into distributions if needed per graph)
                    
                    # The user's snippet implies abundance_true sums to 1 per graph.
                    # PyTorch F.kl_div(log_pred, target, reduction='batchmean') 
                    # If reduction is 'batchmean', the loss is averaged over the batch dimension (dim 0).
                    # If inputs are [N,C], it's sum_i sum_j target_ij * (log(target_ij) - log_pred_ij) / N
                    # If inputs are [N], it's sum_i target_i * (log(target_i) - log_pred_i) / N

                    # We need to ensure inputs sum to 1 if they represent distributions for true KL divergence.
                    # However, the user's snippet applies it directly. Let's follow that.
                    # The target should be probabilities, and the input to kl_div should be log-probabilities.
                    
                    # Make sure abundance_pred_probs and abundance_target_raw are of the same shape and squeezed if necessary
                    pred_for_loss = abundance_pred_probs
                    target_for_loss = abundance_target_raw

                    if pred_for_loss.ndim > 1 and pred_for_loss.shape[-1] == 1:
                        pred_for_loss = pred_for_loss.squeeze(-1)
                    if target_for_loss.ndim > 1 and target_for_loss.shape[-1] == 1:
                        target_for_loss = target_for_loss.squeeze(-1)

                    # Ensure they are still matching after potential squeeze
                    if pred_for_loss.shape != target_for_loss.shape:
                        # This case should be handled by outer if, but as a safeguard:
                        print(f"Shape mismatch for KLDiv: pred {pred_for_loss.shape}, target {target_for_loss.shape}")
                        current_abundance_loss = torch.tensor(0.0, device=self.device)
                    elif pred_for_loss.numel() > 0: # Ensure not empty
                        log_pred = torch.log(pred_for_loss + 1e-8) # Add epsilon for numerical stability
                        # Make sure target_for_loss is also probabilities (e.g., sum to 1 if it's a distribution per graph)
                        # The user snippet does not show normalization for target, so we follow that.
                        # If target_for_loss is not probabilities, kl_div might behave unexpectedly.
                        # current_abundance_loss = F.kl_div(log_pred, target_for_loss, reduction='batchmean', log_target=False)
                        # abun_probs = out['abundance']['microbe'].squeeze(-1)     # from your softmax head
                        # abun_true  = batch.microbe_abundance.squeeze(-1)         # sums to 1

                        current_abundance_loss = self.tweedie_deviance_loss(target_for_loss, pred_for_loss, p=1.5)
                        # self.custom_log("abundance_tweedie_loss", loss_tweedie, on_step=False, on_epoch=True)
                        # total_loss += self.abundance_weight * loss_tweedie

                        # If target_for_loss contains log-probabilities, then log_target=True should be used.
                        # User snippet: F.kl_div(log_pred, abundance_true, reduction='batchmean')
                        # This implies abundance_true is probabilities, not log-probabilities.
                    else:
                        current_abundance_loss = torch.tensor(0.0, device=self.device)

                    metrics["abundance_loss"] = current_abundance_loss
                    if self.abundance_weight > 0: total_loss += self.abundance_weight * current_abundance_loss
            
            if self.rank_weight > 0 and 'microbe' in abundance_pred_dict and hasattr(batch, 'rank_indices') and hasattr(batch, 'rank_targets'):
                if batch.rank_indices.numel() > 0:
                    abundance_pred_for_rank = abundance_pred_dict['microbe'] 
                    if abundance_pred_for_rank.dim() == 2 and abundance_pred_for_rank.shape[1] == 1:
                        abundance_pred_for_rank = abundance_pred_for_rank.squeeze(-1)
                    if abundance_pred_for_rank.numel() > 0: # Ensure not empty after squeeze
                        max_idx = abundance_pred_for_rank.size(0) -1
                        valid_mask = (batch.rank_indices[:, 0] <= max_idx) & (batch.rank_indices[:, 1] <= max_idx)
                        if valid_mask.any(): 
                            valid_rank_indices = batch.rank_indices[valid_mask]
                            valid_rank_targets = batch.rank_targets[valid_mask]
                            if valid_rank_indices.numel() > 0:
                                pred_i = abundance_pred_for_rank[valid_rank_indices[:, 0]]
                                pred_j = abundance_pred_for_rank[valid_rank_indices[:, 1]]
                                current_rank_loss = self.rank_loss_fn(pred_i, pred_j, valid_rank_targets)
                                metrics["rank_loss"] = current_rank_loss
                                total_loss += self.rank_weight * current_rank_loss
            
            if self.flux_weight > 0 and 'metabolite' in flux_pred_dict and hasattr(batch, 'metabolite_interaction_prob_target'):
                flux_target_probs = batch.metabolite_interaction_prob_target.float()
                flux_pred_logits = flux_pred_dict['metabolite']
                pred_squeezed = flux_pred_logits.squeeze() if flux_pred_logits.ndim > 1 and flux_pred_logits.shape[-1] == 1 else flux_pred_logits
                target_squeezed = flux_target_probs.squeeze() if flux_target_probs.ndim > 1 and flux_target_probs.shape[-1] == 1 else flux_target_probs
                if pred_squeezed.numel() > 0 and target_squeezed.numel() > 0 and pred_squeezed.shape == target_squeezed.shape:
                    compute_flux_loss = True
                    if hasattr(batch, 'is_experimental') and batch.is_experimental.any():
                         if not hasattr(batch, 'metabolite_interaction_prob_target') or batch.metabolite_interaction_prob_target is None or batch.metabolite_interaction_prob_target.numel()==0:
                             compute_flux_loss = False 
                    if compute_flux_loss:
                        current_flux_loss = self.flux_loss_fn(pred_squeezed, target_squeezed)
                        metrics["flux_loss"] = current_flux_loss
                        if self.flux_weight > 0: total_loss += self.flux_weight * current_flux_loss
        
        log_prefix = f"{self.stage}_train_" 
        if self.stage == "ssl": log_prefix = "ssl_train_" 
        
        self.custom_log(f"{log_prefix}loss_epoch", total_loss, on_step=False, on_epoch=True)
        self.custom_log(f"{log_prefix}loss_step", total_loss, on_step=True, on_epoch=False, prog_bar=True)

        for loss_name, loss_val in metrics.items():
            if self.stage == "ssl" and loss_name == "contrastive_loss":
                 self.custom_log(f"{log_prefix}contrastive_loss_epoch", loss_val, on_step=False, on_epoch=True)
            else:
                self.custom_log(f"{log_prefix}{loss_name}_epoch", loss_val, on_step=False, on_epoch=True)
                self.custom_log(f"{log_prefix}{loss_name}_step", loss_val, on_step=True, on_epoch=False, prog_bar=(loss_name=='presence_loss'))

        if self.trainer.optimizers and self.trainer.optimizers[0].param_groups:
            current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
            self.custom_log("learning_rate", current_lr, on_step=True, on_epoch=False, prog_bar=False)
            
        return {"loss": total_loss}
    
    def validation_step(self, batch, batch_idx):
        if self.stage == "ssl":
            output_view1 = self.model(batch, stage="ssl", return_embeddings=True)
            output_view2 = self.model(batch, stage="ssl", return_embeddings=True)
            microbe_embeds_v1 = output_view1.get('microbe', torch.empty(0, device=self.device))
            microbe_embeds_v2 = output_view2.get('microbe', torch.empty(0, device=self.device))
            val_loss = torch.tensor(0.0, device=self.device)
            val_emb_norm = torch.tensor(0.0, device=self.device)
            if microbe_embeds_v1.numel() > 0 and microbe_embeds_v2.numel() > 0 and microbe_embeds_v1.shape == microbe_embeds_v2.shape:
                with torch.no_grad():
                    val_emb_norm = torch.norm(microbe_embeds_v1, dim=1).mean()
                    microbe_embeds_v1_norm = F.normalize(microbe_embeds_v1, p=2, dim=1)
                    microbe_embeds_v2_norm = F.normalize(microbe_embeds_v2, p=2, dim=1)
                    sim_matrix = torch.matmul(microbe_embeds_v1_norm, microbe_embeds_v2_norm.t()) / self.temperature
                    numerator = torch.exp(torch.diag(sim_matrix))
                    denominator = torch.sum(torch.exp(sim_matrix), dim=1)
                    denominator = torch.clamp(denominator, min=1e-8)
                val_loss = -torch.log(numerator / denominator).mean()
            self.custom_log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True)
            self.custom_log("val_emb_norm", val_emb_norm, on_step=False, on_epoch=True, prog_bar=True)
            return {"val_loss": val_loss, "val_emb_norm": val_emb_norm}
        else:
            output = self.model(batch, stage=self.stage)
            presence_pred_dict, abundance_pred_dict, flux_pred_dict, embeds_dict = self._parse_model_output(output, stage=self.stage)
            self.val_outputs_all.append({
                'batch': batch, 
                'presence_pred_dict': presence_pred_dict,
                'abundance_pred_dict': abundance_pred_dict,
                'flux_pred_dict': flux_pred_dict,
                'embeddings_dict': embeds_dict
            })
            return {}

    def on_validation_epoch_start(self):
        self._reset_validation_lists()
        self.validation_step_counter = 0
    
    def on_validation_epoch_end(self):
        if self.stage == "ssl":
            self.val_outputs_all.clear()
            return

        if not self.val_outputs_all:
            self._log_default_presence_metrics(prog_bar=True)
            self._log_default_abundance_metrics(prog_bar=True)
            self.custom_log("val_interaction_prob_accuracy", 0.0, on_epoch=True)
            self.custom_log("val_interaction_prob_f1", 0.0, on_epoch=True, prog_bar=True)
            self.custom_log("val_interaction_prob_r2", 0.0, on_epoch=True)
            return

        agg_m_pres_true, agg_m_pres_logits = [], []
        agg_m_abun_true, agg_m_abun_probs = [], []
        agg_met_int_true, agg_met_int_logits = [], []
        table_samples_data = []

        for batch_output in self.val_outputs_all:
            batch = batch_output['batch']
            # Batched predictions (concatenated for all graphs in this batch)
            b_pres_logits = batch_output['presence_pred_dict'].get('microbe', torch.empty(0, device=self.device))
            b_abun_probs = batch_output['abundance_pred_dict'].get('microbe', torch.empty(0, device=self.device))
            b_met_int_logits = batch_output['flux_pred_dict'].get('metabolite', torch.empty(0, device=self.device))

            # Pointer for slicing batched predictions
            current_m_start_idx = 0
            current_met_start_idx = 0
            
            for graph_data in batch.to_data_list():
                num_microbes = graph_data.num_nodes_dict.get('microbe', 0)
                num_metabolites = graph_data.num_nodes_dict.get('metabolite', 0)

                # --- Aggregate for Metrics ---
                if num_microbes > 0:
                    if hasattr(graph_data, 'microbe_presence'): agg_m_pres_true.append(graph_data.microbe_presence)
                    if b_pres_logits.numel() > 0: agg_m_pres_logits.append(b_pres_logits[current_m_start_idx : current_m_start_idx + num_microbes])
                    if hasattr(graph_data, 'microbe_abundance'): agg_m_abun_true.append(graph_data.microbe_abundance)
                    if b_abun_probs.numel() > 0: agg_m_abun_probs.append(b_abun_probs[current_m_start_idx : current_m_start_idx + num_microbes])
                
                if num_metabolites > 0:
                    if hasattr(graph_data, 'metabolite_interaction_prob_target'): agg_met_int_true.append(graph_data.metabolite_interaction_prob_target)
                    if b_met_int_logits.numel() > 0: agg_met_int_logits.append(b_met_int_logits[current_met_start_idx : current_met_start_idx + num_metabolites])

                # --- Collect for Table Logging (per-graph) ---
                sample_entry = {
                    'id': graph_data.sample_id if hasattr(graph_data, 'sample_id') else 'N/A',
                    'type': 'exp' if hasattr(graph_data, 'is_experimental') and graph_data.is_experimental[0].item() else 'sim'
                }
                if num_microbes > 0:
                    sample_entry['m_pres_true'] = graph_data.microbe_presence.cpu().float().tolist() if hasattr(graph_data, 'microbe_presence') else []
                    sample_entry['m_pres_pred_logit'] = b_pres_logits[current_m_start_idx : current_m_start_idx + num_microbes].cpu().float().tolist() if b_pres_logits.numel() > 0 else []
                    sample_entry['m_abun_true'] = graph_data.microbe_abundance.cpu().float().tolist() if hasattr(graph_data, 'microbe_abundance') else []
                    sample_entry['m_abun_pred_prob'] = b_abun_probs[current_m_start_idx : current_m_start_idx + num_microbes].cpu().float().tolist() if b_abun_probs.numel() > 0 else []
                else:
                    sample_entry['m_pres_true'] = []; sample_entry['m_pres_pred_logit'] = []
                    sample_entry['m_abun_true'] = []; sample_entry['m_abun_pred_prob'] = []
                
                if num_metabolites > 0:
                    sample_entry['met_int_prob_true'] = graph_data.metabolite_interaction_prob_target.cpu().float().tolist() if hasattr(graph_data, 'metabolite_interaction_prob_target') else []
                    sample_entry['met_int_pred_logit'] = b_met_int_logits[current_met_start_idx : current_met_start_idx + num_metabolites].cpu().float().tolist() if b_met_int_logits.numel() > 0 else []
                table_samples_data.append(sample_entry)
                
                current_m_start_idx += num_microbes
                current_met_start_idx += num_metabolites

        # --- Metric Calculation --- 
        # Microbe Presence
        if agg_m_pres_true and agg_m_pres_logits:
            cat_presence_true = torch.cat(agg_m_pres_true).cpu().float().squeeze()
            cat_presence_logits = torch.cat(agg_m_pres_logits).cpu().float().squeeze()
            if cat_presence_true.numel() > 0 and cat_presence_logits.numel() == cat_presence_true.numel():
                presence_probs = torch.sigmoid(cat_presence_logits)
                presence_preds_binary = (presence_probs > 0.5).int()
                presence_targets_binary = cat_presence_true.int()
                prec, rec, f1, _ = precision_recall_fscore_support(presence_targets_binary.numpy(), presence_preds_binary.numpy(), average='binary', zero_division=0)
                acc = accuracy_score(presence_targets_binary.numpy(), presence_preds_binary.numpy())
                self.custom_log("val_presence_accuracy", acc, on_epoch=True, prog_bar=True)
                self.custom_log("val_presence_precision", prec, on_epoch=True); self.custom_log("val_presence_recall", rec, on_epoch=True); self.custom_log("val_presence_f1", f1, on_epoch=True, prog_bar=True)
                try:
                    self.custom_log("val_presence_auroc", roc_auc_score(presence_targets_binary.numpy(), presence_probs.numpy()), on_epoch=True)
                    self.custom_log("val_presence_auprc", average_precision_score(presence_targets_binary.numpy(), presence_probs.numpy()), on_epoch=True)
                except ValueError: self.custom_log("val_presence_auroc", 0.5); self.custom_log("val_presence_auprc", 0.0)
            else: self._log_default_presence_metrics(prog_bar=True)
        else: self._log_default_presence_metrics(prog_bar=True)

        # Microbe Abundance
        if agg_m_abun_true and agg_m_abun_probs:
            cat_abun_true = torch.cat(agg_m_abun_true).cpu().float().view(-1)
            cat_abun_pred = torch.cat(agg_m_abun_probs).cpu().float().view(-1)
            
            # Calculate metrics on all values (including zeros)
            abun_true_np = cat_abun_true.numpy()
            abun_pred_np = cat_abun_pred.numpy()
            if len(abun_true_np) > 1 and len(abun_pred_np) == len(abun_true_np):
                try:
                    # R2 and Spearman on all values
                    self.custom_log("val_abundance_r2_all", r2_score(abun_true_np, abun_pred_np), on_epoch=True, prog_bar=True)
                    spearman_r, _ = spearmanr(abun_true_np, abun_pred_np)
                    self.custom_log("val_abundance_spearman_all", spearman_r if not np.isnan(spearman_r) else 0.0, on_epoch=True)
                    
                    # KL and JS divergence for abundances
                    # Add small epsilon to avoid log(0)
                    epsilon = 1e-10
                    abun_true_norm = abun_true_np + epsilon
                    abun_pred_norm = abun_pred_np + epsilon
                    abun_true_norm = abun_true_norm / abun_true_norm.sum()
                    abun_pred_norm = abun_pred_norm / abun_pred_norm.sum()
                    
                    kl_divergence = np.sum(kl_div(abun_true_norm, abun_pred_norm))
                    js_divergence = jensenshannon(abun_true_norm, abun_pred_norm)
                    self.custom_log("val_abundance_kl_divergence", kl_divergence, on_epoch=True)
                    self.custom_log("val_abundance_js_divergence", js_divergence, on_epoch=True)
                except Exception as e:
                    print(f"Error calculating abundance metrics on all values: {e}")
                    self._log_default_abundance_metrics(prog_bar=True)
            
            # Calculate metrics only on non-zero values
            valid_abun_mask = cat_abun_true > 1e-6
            abun_true_nz = cat_abun_true[valid_abun_mask].numpy()
            abun_pred_nz = cat_abun_pred[valid_abun_mask].numpy()
            if len(abun_true_nz) > 1 and len(abun_pred_nz) == len(abun_true_nz):
                try:
                    # Kendall tau only on non-zero values
                    kendall_t, _ = kendalltau(abun_true_nz, abun_pred_nz)
                    self.custom_log("val_abundance_kendall_nonzero", kendall_t if not np.isnan(kendall_t) else 0.0, on_epoch=True)
                except Exception as e:
                    print(f"Error calculating abundance metrics on non-zero values: {e}")
                    self._log_default_abundance_metrics(prog_bar=True)
            else:
                self._log_default_abundance_metrics(prog_bar=True)
        else:
            self._log_default_abundance_metrics(prog_bar=True)

        # Metabolite Interaction Probability
        if agg_met_int_true and agg_met_int_logits:
            cat_met_int_true = torch.cat(agg_met_int_true).cpu().float().squeeze()
            cat_met_int_logits = torch.cat(agg_met_int_logits).cpu().float().squeeze()
            if cat_met_int_true.numel() > 0 and cat_met_int_logits.numel() == cat_met_int_true.numel():
                met_int_probs_pred = torch.sigmoid(cat_met_int_logits)
                met_int_true_binary = (cat_met_int_true > 1e-6).int()
                met_int_pred_binary = (met_int_probs_pred > 0.5).int()
                prec_f, rec_f, f1_f, _ = precision_recall_fscore_support(met_int_true_binary.numpy(), met_int_pred_binary.numpy(), average='binary', zero_division=0)
                acc_f = accuracy_score(met_int_true_binary.numpy(), met_int_pred_binary.numpy())
                self.custom_log("val_interaction_prob_accuracy", acc_f)
                self.custom_log("val_interaction_prob_precision", prec_f)
                self.custom_log("val_interaction_prob_recall", rec_f)
                self.custom_log("val_interaction_prob_f1", f1_f, prog_bar=True)
                
                # Calculate metrics on all values
                probs_true_np = cat_met_int_true.numpy()
                probs_pred_np = met_int_probs_pred.numpy()
                if len(probs_true_np) > 1 and len(probs_pred_np) == len(probs_true_np):
                    try:
                        self.custom_log("val_interaction_prob_r2_all", r2_score(probs_true_np, probs_pred_np))
                        s_f, _ = spearmanr(probs_true_np, probs_pred_np)
                        self.custom_log("val_interaction_prob_spearman_all", s_f if not np.isnan(s_f) else 0.0)
                        
                        # KL and JS divergence for metabolite probabilities
                        epsilon = 1e-10
                        probs_true_norm = probs_true_np + epsilon
                        probs_pred_norm = probs_pred_np + epsilon
                        probs_true_norm = probs_true_norm / probs_true_norm.sum()
                        probs_pred_norm = probs_pred_norm / probs_pred_norm.sum()
                        
                        kl_divergence = np.sum(kl_div(probs_true_norm, probs_pred_norm))
                        js_divergence = jensenshannon(probs_true_norm, probs_pred_norm)
                        self.custom_log("val_interaction_prob_kl_divergence", kl_divergence)
                        self.custom_log("val_interaction_prob_js_divergence", js_divergence)
                    except Exception as e:
                        print(f"Error calculating metabolite probability metrics: {e}")
                        self.custom_log("val_interaction_prob_r2_all", 0.0)
                        self.custom_log("val_interaction_prob_spearman_all", 0.0)
                        self.custom_log("val_interaction_prob_kl_divergence", float('inf'))
                        self.custom_log("val_interaction_prob_js_divergence", 1.0)
                else:
                    self.custom_log("val_interaction_prob_r2_all", 0.0)
                    self.custom_log("val_interaction_prob_spearman_all", 0.0)
                    self.custom_log("val_interaction_prob_kl_divergence", float('inf'))
                    self.custom_log("val_interaction_prob_js_divergence", 1.0)
            else:
                self.custom_log("val_interaction_prob_accuracy", 0.0)
                self.custom_log("val_interaction_prob_f1", 0.0, prog_bar=True)
                self.custom_log("val_interaction_prob_r2_all", 0.0)
                self.custom_log("val_interaction_prob_spearman_all", 0.0)
                self.custom_log("val_interaction_prob_kl_divergence", float('inf'))
                self.custom_log("val_interaction_prob_js_divergence", 1.0)
        else:
            self.custom_log("val_interaction_prob_accuracy", 0.0)
            self.custom_log("val_interaction_prob_f1", 0.0, prog_bar=True)
            self.custom_log("val_interaction_prob_r2_all", 0.0)
            self.custom_log("val_interaction_prob_spearman_all", 0.0)
            self.custom_log("val_interaction_prob_kl_divergence", float('inf'))
            self.custom_log("val_interaction_prob_js_divergence", 1.0)

        # --- WandB Table Logging ---
        final_table_samples = []
        current_sim_logged, current_exp_logged = 0, 0
        num_table_samples_to_log = 2
        for s_data in table_samples_data: # Iterate through graph-level data collected
            if s_data['type'] == 'sim' and current_sim_logged < num_table_samples_to_log:
                final_table_samples.append(s_data); current_sim_logged += 1
            elif s_data['type'] == 'exp' and current_exp_logged < num_table_samples_to_log:
                final_table_samples.append(s_data); current_exp_logged += 1
            if current_sim_logged >= num_table_samples_to_log and current_exp_logged >= num_table_samples_to_log: break
        
        if final_table_samples and hasattr(self.logger, 'log_table') and self.logger.experiment is not None:
            table_data_for_wandb = []
            def format_list_for_table(data_list, precision=".3f", is_int=False):
                formatted_items = [] 
                for item_x in data_list: 
                    val_to_format = item_x
                    if isinstance(item_x, (list, tuple)) and item_x: 
                        val_to_format = item_x[0]
                    if isinstance(val_to_format, (int, float)):
                        if is_int: formatted_items.append(f"{int(round(val_to_format)):d}")
                        else: formatted_items.append(f"{val_to_format:{precision}}")
                    else: formatted_items.append(str(val_to_format)) 
                return str(formatted_items)

            for sample in final_table_samples:
                table_data_for_wandb.append([
                    sample.get('id', 'N/A'), 
                    sample.get('type', 'N/A'),
                    format_list_for_table(torch.tensor(sample.get('m_pres_true', [])).tolist(), is_int=True),
                    format_list_for_table(torch.sigmoid(torch.tensor(sample.get('m_pres_pred_logit', []))).round().tolist(), is_int=True),
                    format_list_for_table(sample.get('m_abun_true', [])),
                    format_list_for_table(sample.get('m_abun_pred_prob', [])),
                    format_list_for_table(sample.get('met_int_prob_true', [])), # Use .get() here
                    format_list_for_table(torch.sigmoid(torch.tensor(sample.get('met_int_pred_logit', []))).tolist())
                ])
            columns = ["Sample ID", "Type", "M_Pres_True_Full", "M_Pres_Pred_Binary_Full", 
                       "M_Abun_True_Full", "M_Abun_Pred_Prob_Full", 
                       "Met_Int_Prob_True_Full", "Met_Int_Pred_Prob_Full"]
            table_key = f"Val_Sample_Predictions_{self.stage}"
            try: self.logger.log_table(key=table_key, columns=columns, data=table_data_for_wandb)
            except Exception as e: print(f"Error logging WandB table: {e}")

        self.val_outputs_all.clear()
    
    def _log_default_presence_metrics(self, prog_bar=False):
        self.custom_log(f"val_presence_auroc", 0.5, on_epoch=True, prog_bar=prog_bar)
        self.custom_log(f"val_presence_auprc", 0.0, on_epoch=True, prog_bar=prog_bar)
        self.custom_log(f"val_presence_accuracy", 0.0, on_epoch=True, prog_bar=prog_bar)

    def _log_default_abundance_metrics(self, prog_bar=False):
        self.custom_log(f"val_abundance_r2", 0.0, on_epoch=True, prog_bar=prog_bar)
        self.custom_log(f"val_abundance_mse", float('inf'), on_epoch=True, prog_bar=prog_bar)
        self.custom_log(f"val_abundance_rmse", float('inf'), on_epoch=True, prog_bar=prog_bar)
        self.custom_log(f"val_spearman", 0.0, on_epoch=True, prog_bar=prog_bar)
        self.custom_log(f"val_kendall_tau", 0.0, on_epoch=True, prog_bar=prog_bar)
    
    def configure_optimizers(self):
        # Get stage-specific configurations directly
        stage_config = self.config.training.stages[self.stage]
        
        # Get optimizer parameters from config
        has_stage_optimizer_lr = (hasattr(stage_config, 'optimizer') and 
                               hasattr(stage_config.optimizer, 'lr'))
        lr = stage_config.optimizer.lr if has_stage_optimizer_lr else self.config.training.optimizer.lr
        
        # Create optimizer
        optimizer = AdamW(self.parameters(), lr=lr)
        
        # Get scheduler parameters from config
        has_stage_scheduler_name = (hasattr(stage_config, 'scheduler') and 
                                 hasattr(stage_config.scheduler, 'name'))
        scheduler_name = stage_config.scheduler.name if has_stage_scheduler_name else self.config.training.scheduler.name
        
        # Create scheduler based on config
        if scheduler_name == "OneCycleLR":
            has_stage_scheduler_max_lr = (hasattr(stage_config, 'scheduler') and 
                                       hasattr(stage_config.scheduler, 'max_lr'))
            max_lr = stage_config.scheduler.max_lr if has_stage_scheduler_max_lr else self.config.training.scheduler.max_lr
            
            pct_start = stage_config.scheduler.pct_start 
            
            scheduler = OneCycleLR(
                optimizer,
                max_lr=max_lr,
                total_steps=self.trainer.estimated_stepping_batches,
                pct_start=pct_start
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step"
                }
            }
        elif scheduler_name == "ConstantLR":
            has_stage_scheduler_factor = (hasattr(stage_config, 'scheduler') and 
                                       hasattr(stage_config.scheduler, 'factor'))
            factor = stage_config.scheduler.factor if has_stage_scheduler_factor else 1.0
            
            has_stage_scheduler_total_iters = (hasattr(stage_config, 'scheduler') and 
                                            hasattr(stage_config.scheduler, 'total_iters'))
            total_iters = stage_config.scheduler.total_iters if has_stage_scheduler_total_iters else 1
            
            scheduler = ConstantLR(optimizer, factor=factor, total_iters=total_iters)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch"
                }
            }
        else:
            # No scheduler - just return optimizer
            return optimizer
 