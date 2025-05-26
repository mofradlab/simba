#!/usr/bin/env python
import os
import wandb
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import torch
import yaml
from omegaconf import OmegaConf, DictConfig
import argparse

from models.hetero_gnn.simba_gnn import HeteroGNN
from models.hetero_gnn.lightning_module import HeteroGNNTrainer
from models.hetero_gnn.data_module import HeteroGraphDataModule

def load_model_weights_from_checkpoint(checkpoint_path, model: HeteroGNN):
    """Load model weights from a checkpoint file."""
    print(f"Loading model weights from checkpoint: {checkpoint_path}")
    try:
        # Try loading with weights_only=True first
        checkpoint_data = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    except Exception:
        print("Failed to load checkpoint with weights_only=True, trying weights_only=False.")
        checkpoint_data = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    if 'state_dict' in checkpoint_data:
        state_dict = checkpoint_data['state_dict']
        # Remove 'model.' prefix if it exists
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_state_dict[k[len('model.'):]] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict, strict=False)
        print("Model weights loaded successfully from state_dict.")
    elif isinstance(checkpoint_data, dict): # Might be a raw state_dict
        model.load_state_dict(checkpoint_data, strict=False)
        print("Model weights loaded successfully from raw dictionary checkpoint.")
    else:
        print("Warning: Checkpoint does not contain 'state_dict' and is not a raw state_dict. Weight loading might fail or be incorrect.")
        # Attempt to load directly if it's not a dict (less likely for weights)
        try:
            model.load_state_dict(checkpoint_data, strict=False)
            print("Attempted to load checkpoint data directly as state_dict.")
        except Exception as e:
            print(f"Could not load model weights from checkpoint: {e}")
            raise
    return model

def train_model_with_wandb_from_checkpoint(args_checkpoint_path: str, args_starting_stage: str):
    # Initialize a wandb run first
    # Project name can be adjusted as needed
    wandb_run = wandb.init(project="MetaBiomeX_Resumed_Sweep", entity="mypersonalteam") 
    
    # Get hyperparameters managed by wandb
    config = wandb.config
    
    # Determine d_model and num_heads
    d_model_val = config.get('model.encoder.d_model', 768) # Default if not in sweep
    if d_model_val <= 512:
        num_heads_val = 8
    else:
        num_heads_val = 12
        
    edge_drop_val = config.get('model.edge_drop', 0.2)
    feature_mask_val = config.get('model.feature_mask', 0.1)
    similarity_threshold_val = config.get('data.similarity_threshold', 0.85)
    rank_loss_weight_finetune = config.get('training.stages.finetune.loss.rank.weight', 'defaultRW')

    # Create a descriptive name for the run
    base_run_name = f"SIMBA-D{d_model_val}-H{num_heads_val}-ED{edge_drop_val}-FM{feature_mask_val}-ST{similarity_threshold_val}-RankW{rank_loss_weight_finetune}"
    wandb_run.name = f"{base_run_name}-Sweep{wandb_run.sweep_id or 'local'}-{args_starting_stage.upper()}"
    wandb_run.save()
    
    # Create a config dict similar to Hydra's format, populated by wandb.config
    hydra_config = {
        "model": {
            "encoder": {
                "d_model": d_model_val,
                "num_layers": config.get('model.encoder.num_layers', 3),
                "num_heads": num_heads_val, # Overridden based on d_model
                "dropout": config.get('model.encoder.dropout', 0.2),
            },
            "edge_drop": edge_drop_val,
            "feature_mask": feature_mask_val,
        },
        "data": {
            "data_dir": "/home/aac/Mohammad/GNN/MetaBiome/data", # Keep as absolute or use env var
            "num_workers": config.get('data.num_workers', 1),
            "train_ratio": 0.8, "val_ratio": 0.1, "test_ratio": 0.1,
            "shuffle": True, "use_test_data": True,
            "sample_fraction": config.get("data.sample_fraction", 1.0),
            "similarity_threshold": similarity_threshold_val
        },
        "training": {
            "gradient_clip_val": config.get('training.gradient_clip_val', 1.0),
            "gradient_clip_algorithm": "norm",
            "loss": { # General loss definitions (can be overridden by stage-specific)
                "presence": {"name": "BCEWithLogitsLoss", "weight": 1.0},
                "abundance": {"name": "HuberLoss", "delta": 0.5, "weight": 1.0}, # Will be KLD in lightning_module if changed
                "rank": {"name": "MarginRankingLoss", "margin": 0.1, "weight": 0.1},
                "flux": {"name": "BCEWithLogitsLoss", "weight": 1.0}, 
                "contrastive": {"weight": 1.0} 
            },
            "stages": {
                "ssl": {
                    "epochs": config.get("training.stages.ssl.epochs", 50),
                    "batch_size": config.get("training.stages.ssl.batch_size", 256),
                    "accumulate_grad_batches": 1,
                    "optimizer": {"lr": 1.0e-3, "weight_decay": 1e-4, "betas": [0.9, 0.98]},
                    "scheduler": {"name": "OneCycleLR", "max_lr": 2e-3, "pct_start": 0.1, "div_factor": 5, "final_div_factor": 100},
                    "loss": { # Stage-specific SSL loss weights
                        "contrastive": {"weight": config.get("training.stages.ssl.loss.contrastive.weight", 1.0)},
                        "presence": {"weight": config.get("training.stages.ssl.loss.presence.weight", 1.0)},
                        "abundance": {"weight": config.get("training.stages.ssl.loss.abundance.weight", 1.0)},
                        "flux": {"weight": config.get("training.stages.ssl.loss.flux.weight", 0.0)},
                        "rank": {"weight": config.get("training.stages.ssl.loss.rank.weight", 0.1)}
                    }
                },
                "supervised": {
                    "epochs": config.get("training.stages.supervised.epochs", 40),
                    "batch_size": config.get("training.stages.supervised.batch_size", 4),
                    "accumulate_grad_batches": 1,
                    "optimizer": {"lr": 5e-4, "weight_decay": 1e-4, "betas": [0.9, 0.98]},
                    "scheduler": {"name": "OneCycleLR", "max_lr": 1e-3, "pct_start": 0.1, "div_factor": 5, "final_div_factor": 100},
                    "loss": { # Stage-specific supervised loss weights
                        "contrastive": {"weight": 0.0},
                        "presence": {"weight": 1.0},
                        "abundance": {"weight": 1.0},
                        "flux": {"weight": 1.0},
                        "rank": {"weight": 0.2}
                    }
                },
                "finetune": {
                    "epochs": config.get("training.stages.finetune.epochs", 40),
                    "batch_size": config.get("training.stages.finetune.batch_size", 1),
                    "accumulate_grad_batches": 1,
                    "optimizer": {"lr": 1e-4, "weight_decay": 1e-4, "betas": [0.9, 0.98]},
                    "scheduler": {"name": "ConstantLR", "factor": 1.0, "total_iters": 1},
                    "loss": { # Stage-specific finetune loss weights
                        "contrastive": {"weight": 0.0},
                        "presence": {"weight": 1.0},
                        "abundance": {"weight": 1.0},
                        "flux": {"weight": 0.0},
                        "rank": {"weight": rank_loss_weight_finetune} # From sweep config
                    }
                }
            }
        },
        "general": {
            "seed": 42,
            "num_gpus": 1,
            "precision": config.get("general.precision", "bf16-mixed"),
            "compile": False,
        },
        "checkpointing": { # Base dir, will be appended with run_name/stage
            "dirpath": f"/home/aac/Mohammad/GNN/MetaBiome/checkpoints_sweep_resumed", 
            "save_top_k": 1,
            "save_last": True,
        },
        "early_stopping": { # Default early stopping, monitor/mode might be stage-specific
            "patience": config.get('early_stopping.patience', 15),
            "mode": "max", # Typically 'max' for R2, 'min' for loss
            "min_delta": 0.01,
        }
    }
    
    conf = OmegaConf.create(hydra_config)
    pl.seed_everything(conf.general.seed)

    # Create a temporary data module to get node features
    temp_data_module = HeteroGraphDataModule(
        data_dir=conf.data.data_dir, batch_size=1, num_workers=1, stage="ssl", # Stage doesn't matter for global features
        sample_fraction=conf.data.sample_fraction, similarity_threshold=conf.data.similarity_threshold
    )
    temp_data_module.setup()
    node_features = temp_data_module.get_node_features()
    
    # Create model
    model = HeteroGNN(
        node_features=node_features,
        d_model=conf.model.encoder.d_model,
        num_layers=conf.model.encoder.num_layers,
        num_heads=conf.model.encoder.num_heads, # Already adjusted based on d_model
        dropout=conf.model.encoder.dropout,
        edge_dropout=conf.model.edge_drop,
        feature_mask=conf.model.feature_mask
    )

    # Load weights from checkpoint
    model = load_model_weights_from_checkpoint(args_checkpoint_path, model)
    
    wandb_logger = WandbLogger(experiment=wandb_run, log_model=False) # Reuse current run
    
    training_stages_config = {
        "ssl": {
            "epochs": conf.training.stages.ssl.epochs,
            "callback_monitor": "ssl_val_contrastive_loss", # Changed from emb_norm
            "callback_mode": "min", # Loss is minimized
            "early_stopping": False # Typically no early stopping for SSL pretraining
        },
        "supervised": {
            "epochs": conf.training.stages.supervised.epochs,
            "callback_monitor": "supervised_val_abundance_r2_all",
            "callback_mode": "max",
            "early_stopping": False # Typically no early stopping for general supervised
        },
        "finetune": {
            "epochs": conf.training.stages.finetune.epochs,
            "callback_monitor": "finetune_val_abundance_r2_all",
            "callback_mode": "max",
            "early_stopping": True # Apply early stopping here
        }
    }

    stage_order = ["ssl", "supervised", "finetune"]
    start_index = stage_order.index(args_starting_stage)
    
    final_metrics_all_stages = {}

    for i in range(start_index, len(stage_order)):
        current_stage_name = stage_order[i]
        stage_details = training_stages_config[current_stage_name]
        
        if stage_details["epochs"] == 0:
            print(f"Skipping {current_stage_name} stage as epochs are set to 0.")
            continue
        
        print(f"Starting {current_stage_name.upper()} Stage")
        
        data_module = HeteroGraphDataModule(
            data_dir=conf.data.data_dir,
            batch_size=conf.training.stages[current_stage_name].batch_size,
            num_workers=conf.data.num_workers,
            stage=current_stage_name,
            edge_drop=conf.model.edge_drop, # Pass for potential data aug
            feature_mask=conf.model.feature_mask, # Pass for potential data aug
            sample_fraction=conf.data.sample_fraction,
            similarity_threshold=conf.data.similarity_threshold
        )
        data_module.setup()
        
        lightning_module = HeteroGNNTrainer(
            model=model, # Model persists across stages
            config=conf, # Pass the full OmegaConf
            stage=current_stage_name,
            edge_drop=conf.model.edge_drop,
            feature_mask=conf.model.feature_mask,
            log_every_n_steps=5
        )
        
        # Checkpointing
        checkpoint_dir_stage = os.path.join(conf.checkpointing.dirpath, wandb_run.name, current_stage_name)
        os.makedirs(checkpoint_dir_stage, exist_ok=True)
        
        checkpoint_filename = f"{wandb_run.name}-{current_stage_name}-Sweep{wandb_run.sweep_id or 'local'}-{{epoch}}-{{{stage_details['callback_monitor']}:.4f}}"
        
        stage_checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir_stage,
            filename=checkpoint_filename,
            monitor=stage_details['callback_monitor'],
            mode=stage_details['callback_mode'],
            save_top_k=conf.checkpointing.save_top_k,
            save_last=conf.checkpointing.save_last
        )
        
        current_callbacks = [stage_checkpoint_callback]
        
        if stage_details["early_stopping"] and conf.early_stopping.patience > 0:
            early_stopping_callback = EarlyStopping(
                monitor=stage_details['callback_monitor'], # Use stage-specific monitor
                patience=conf.early_stopping.patience,
                mode=stage_details['callback_mode'], # Use stage-specific mode
                min_delta=conf.early_stopping.min_delta,
                verbose=True
            )
            current_callbacks.append(early_stopping_callback)

        trainer = pl.Trainer(
            max_epochs=stage_details["epochs"],
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=conf.general.num_gpus,
            precision=conf.general.precision,
            logger=wandb_logger, # Single logger for the whole run
            callbacks=current_callbacks,
            gradient_clip_val=conf.training.gradient_clip_val,
            accumulate_grad_batches=conf.training.stages[current_stage_name].accumulate_grad_batches,
            gradient_clip_algorithm=conf.training.gradient_clip_algorithm,
            deterministic=True,
            enable_progress_bar=True
        )
        
        trainer.fit(lightning_module, datamodule=data_module)
        
        # Store metrics from this stage
        for k, v in trainer.callback_metrics.items():
            metric_key = f"{current_stage_name}_{k}" # Prefix with stage name
            if isinstance(v, torch.Tensor):
                final_metrics_all_stages[metric_key] = v.item()
            else:
                final_metrics_all_stages[metric_key] = v
        
        # Optional: Test after each stage if needed
        # trainer.test(lightning_module, datamodule=data_module)

    # Log all collected metrics at the end
    wandb.log(final_metrics_all_stages)
    wandb_run.finish()

def main():
    parser = argparse.ArgumentParser(description="Train MetaBiomeX model with WandB sweep, resuming from checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the .ckpt file to load model weights from.")
    parser.add_argument("--starting_stage", type=str, choices=["ssl", "supervised", "finetune"], default="ssl", help="Which stage to start training from (ssl, supervised, finetune).")
    
    # Allow wandb to pass its own arguments
    args, unknown_args = parser.parse_known_args()

    if os.environ.get("WANDB_SWEEP_ID"):
        # This script is being run by a wandb agent
        print(f"Running as WandB agent for sweep {os.environ.get('WANDB_SWEEP_ID')}")
        print(f"Checkpoint: {args.checkpoint}, Starting Stage: {args.starting_stage}")
        train_model_with_wandb_from_checkpoint(args.checkpoint, args.starting_stage)
    else:
        # This script is being run by the user to initialize the sweep
        print("Initializing WandB sweep...")
        sweep_config_file = 'wandb_sweep_config.yaml' # Ensure this file exists and is configured
        if not os.path.exists(sweep_config_file):
            print(f"ERROR: Sweep configuration file '{sweep_config_file}' not found.")
            print("Please create it and configure the 'command' section to run this script, e.g.:")
            print("command:")
            print("  - ${env}")
            print("  - python")
            print(f"  - {os.path.basename(__file__)}") # This script
            print("  - --checkpoint")
            print(f"  - {args.checkpoint}") # Pass checkpoint from initial call
            print("  - --starting_stage")
            print(f"  - {args.starting_stage}") # Pass stage from initial call
            print("  - ${args}") # Wandb sweep args
            return

        with open(sweep_config_file, 'r') as f:
            sweep_yaml_config = yaml.safe_load(f)

        # IMPORTANT: The sweep_yaml_config's 'command' section should be set up to call *this* script
        # with the --checkpoint and --starting_stage arguments that were passed to this initial call.
        # Example of how `command` in YAML should look (or be programmatically updated if needed):
        # command:
        #   - ${env}
        #   - python
        #   - train_wandb_sweep_from_checkpoint.py
        #   - "--checkpoint"
        #   - "YOUR_INITIAL_CHECKPOINT_PATH_HERE" # This part needs to be dynamic or set by user in YAML
        #   - "--starting_stage"
        #   - "YOUR_INITIAL_STARTING_STAGE_HERE" # Same here
        #   - ${args}
        # For simplicity, we assume the user has set this up in their YAML or the arguments are passed correctly.
        # A more robust way is to modify the sweep_yaml_config here if possible, or use a wrapper.

        # Update program in sweep config to be this script
        sweep_yaml_config['program'] = os.path.basename(__file__)
        
        # If parameters section is not present, initialize it
        if 'parameters' not in sweep_yaml_config:
            sweep_yaml_config['parameters'] = {}

        # Add checkpoint and starting_stage as fixed parameters to the sweep config command
        # This ensures wandb agent calls the script with these fixed args + sweep hyperparams
        if 'command' not in sweep_yaml_config:
             sweep_yaml_config['command'] = ['${env}', 'python', '${program}', '${args}'] # default command

        # Inject our fixed args. This is a common pattern.
        base_command = ['${env}', 'python', os.path.basename(__file__)]
        fixed_args_command = [
            '--checkpoint', args.checkpoint,
            '--starting_stage', args.starting_stage
        ]
        # Ensure ${args} is at the end for wandb's hyperparameter injection
        sweep_yaml_config['command'] = base_command + fixed_args_command + ['${args}']


        # Use a different project for resumed sweeps if desired
        sweep_id = wandb.sweep(sweep_yaml_config, project="MetaBiomeX_Resumed_Sweep", entity="mypersonalteam")
        
        print(f"Sweep initialized with ID: {sweep_id}")
        print(f"To run agents, use the following command in your terminal(s):")
        print(f"wandb agent mypersonalteam/MetaBiomeX_Resumed_Sweep/{sweep_id}")
        # Note: Using hardcoded values since we haven't initialized a run yet

if __name__ == "__main__":
    main() 