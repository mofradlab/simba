#!/usr/bin/env python
import os
import wandb
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import torch
import yaml
from omegaconf import OmegaConf, DictConfig
import hydra
import subprocess

from models.hetero_gnn.simba_gnn import HeteroGNN
from models.hetero_gnn.lightning_module import HeteroGNNTrainer
from models.hetero_gnn.data_module import HeteroGraphDataModule

def train_model_with_wandb():
    # Initialize a wandb run first
    wandb_run = wandb.init(project="MetaBiomeX", entity="mypersonalteam")
    
    # Get hyperparameters managed by wandb
    config = wandb.config
    
    # Create a descriptive name for the run based on model configuration
    d_model_val = config['model.encoder.d_model']
    num_heads_val = 8 if d_model_val <= 512 else 16
    edge_drop_val = config['model.edge_drop']
    feature_mask_val = config['model.feature_mask']
    similarity_threshold_val = config['data.similarity_threshold']

    run_name = f"MetaBiomeX-{d_model_val}D-{num_heads_val}H-{edge_drop_val}ED-{feature_mask_val}FM-{similarity_threshold_val}ST"
    
    # Update the run name
    wandb_run.name = run_name
    wandb_run.save()
    
    # Create a config dict similar to Hydra's format
    hydra_config = {
        "model": {
            "encoder": {
                "d_model": config["model.encoder.d_model"],
                "num_layers": 3,  # Fixed value
                "num_heads": 2,  # Will be overridden later based on d_model
                "dropout": 0.2,  # Fixed value
            },
            "edge_drop": config["model.edge_drop"],
            "feature_mask": config["model.feature_mask"],
        },
        "data": {
            "data_dir": "/home/aac/Mohammad/GNN/MetaBiome/data",
            "num_workers": 1,  # Temporarily set to 0 for debugging pickling errors
            "train_ratio": 0.8,
            "val_ratio": 0.1,
            "test_ratio": 0.1,
            "shuffle": True,
            "use_test_data": True,  # Enable use of test data for validation and testing
            "sample_fraction": config.get("data.sample_fraction", 1.0), # Use get for safety, default to 1.0
            "similarity_threshold": config["data.similarity_threshold"] # Added similarity_threshold
        },
        "training": {
            "gradient_clip_val": 1.0,
            "gradient_clip_algorithm": "norm",
            "loss": {
                "presence": {
                    "name": "BCEWithLogitsLoss",
                },
                "abundance": {
                    "name": "HuberLoss",
                    "delta": 0.5,
                },
                "rank": {
                    "name": "MarginRankingLoss",
                    "margin": 0.1,
                },
                "flux": {
                    "name": "MSELoss"
                },
            },
            "stages": {
                "ssl": {
                    "epochs": config["training.stages.ssl.epochs"],
                    "batch_size": config["training.stages.ssl.batch_size"],
                    "accumulate_grad_batches": 1,
                    "optimizer": {
                        "lr": 1.0e-3,
                        "weight_decay": 1e-4,
                        "betas": [0.9, 0.98],
                    },
                    "scheduler": {
                        "name": "OneCycleLR",
                        "max_lr": 2e-3,
                        "pct_start": 0.1,
                        "div_factor": 5,
                        "final_div_factor": 100,
                    },
                    "loss": {
                        "contrastive": {
                            "weight": 1.0,
                        },
                        "presence": {
                            "weight": 1.0,
                        },
                        "abundance": {
                            "weight": 1.0,
                        },
                        "flux": {
                            "weight": 0.0,
                        },
                        "rank": {
                            "weight": 0.1,
                        },
                    }
                },
                "supervised": {
                    "epochs": config["training.stages.supervised.epochs"],
                    "batch_size": config["training.stages.supervised.batch_size"],
                    "accumulate_grad_batches": 1,
                    "optimizer": {
                        "lr": 5e-4,
                        "weight_decay": 1e-4,
                        "betas": [0.9, 0.98],
                    },
                    "scheduler": {
                        "name": "OneCycleLR",
                        "max_lr": 1e-3,
                        "pct_start": 0.1,
                        "div_factor": 5,
                        "final_div_factor": 100,
                    },
                    "loss": {
                        "contrastive": {
                            "weight": 0.0,
                        },
                        "presence": {
                            "weight": 1.0,
                        },
                        "abundance": {
                            "weight": 1.0,
                        },
                        "flux": {
                            "weight": 1.0,
                        },
                        "rank": {
                            "weight": 0.2,
                        },
                    },
                },
                "finetune": {
                    "epochs": config["training.stages.finetune.epochs"],
                    "batch_size": config["training.stages.finetune.batch_size"],
                    "accumulate_grad_batches": 1,
                    "optimizer": {
                        "lr": 1e-4,
                        "weight_decay": 1e-4,
                        "betas": [0.9, 0.98],
                    },
                    "scheduler": {
                        "name": "ConstantLR",
                        "factor": 1.0,
                        "total_iters": 1
                    },
                    "loss": {
                        "contrastive": {
                            "weight": 0.0,
                        },
                        "presence": {
                            "weight": 1.0,
                        },
                        "abundance": {
                            "weight": 1.0,
                        },
                        "flux": {
                            "weight": 0.0,
                        },
                        "rank": {
                            "weight": config["training.stages.finetune.loss.rank.weight"],
                        },
                    },
                },
            },
        },
        "general": {
            "seed": 42,
            "num_gpus": 1,
            "precision": config["general.precision"],
            "compile": False,  # Disable compilation to avoid CUDA graph errors
        },
        "checkpointing": {
            "dirpath": f"checkpoints/{wandb_run.name}",
            "filename": f"{wandb_run.name}-{{epoch}}-{{val_abundance_r2:.2f}}",
            "monitor": "val_abundance_r2",
            "mode": "max",
            "save_top_k": 1,
            "save_last": True,
        },
        "early_stopping": {
            "monitor": "val_abundance_r2",
            "patience": 5,
            "mode": "max",
            "min_delta": 0.01,
        },
    }
    
    # Convert to OmegaConf format similar to Hydra
    conf = OmegaConf.create(hydra_config)
    
    # Set seeds for reproducibility
    pl.seed_everything(conf.general.seed)
    
    # Create a temporary data module just to get node features
    temp_data_module = HeteroGraphDataModule(
        data_dir=conf.data.data_dir,
        batch_size=1, # Small batch for temp module
        num_workers=1, # Minimal workers
        stage="ssl",  # Stage doesn't strictly matter for feature extraction if done globally
        sample_fraction=conf.data.sample_fraction,
        similarity_threshold=conf.data.similarity_threshold # Pass to temp module
    )
    temp_data_module.setup()
    
    # Get node features from data module
    node_features = temp_data_module.get_node_features()
    
    # Determine number of heads based on d_model (as specified in blueprint)
    # 8 heads for 512, 12 heads for 768/1024
    if conf.model.encoder.d_model <= 512:
        num_heads = 8
    else:
        num_heads = 12
    
    print(f"Using {num_heads} attention heads for d_model={conf.model.encoder.d_model}")
    
    # Create model
    model = HeteroGNN(
        node_features=node_features,
        d_model=conf.model.encoder.d_model,
        num_layers=conf.model.encoder.num_layers,
        num_heads=num_heads,  # Automatically determined based on d_model
        dropout=conf.model.encoder.dropout,
        edge_dropout=conf.model.edge_drop,
        feature_mask=conf.model.feature_mask
    )
    
    # Create WandB logger - reuse the current run
    wandb_logger = WandbLogger(
        experiment=wandb_run,
        log_model=False
    )
    
    # Create stage-specific callbacks
    # 1. SSL stage - checkpoint on ssl_val_emb_norm
    ssl_checkpoint = ModelCheckpoint(
        dirpath=os.path.join(conf.checkpointing.dirpath, "ssl"),
        filename=f"{wandb_run.name}-ssl-{{epoch}}-{{ssl_val_emb_norm:.4f}}",
        monitor="ssl_val_emb_norm",
        mode="max",
        save_top_k=1,
        save_last=True
    )
    
    # 2. Supervised stage - checkpoint on supervised_val_abundance_r2
    supervised_checkpoint = ModelCheckpoint(
        dirpath=os.path.join(conf.checkpointing.dirpath, "supervised"),
        filename=f"{wandb_run.name}-supervised-{{epoch}}-{{supervised_val_abundance_r2:.2f}}",
        monitor="supervised_val_abundance_r2",
        mode=conf.checkpointing.mode,
        save_top_k=conf.checkpointing.save_top_k,
        save_last=conf.checkpointing.save_last
    )
    
    # 3. Fine-tuning stage - checkpoint on finetune_val_abundance_r2
    finetune_checkpoint = ModelCheckpoint(
        dirpath=os.path.join(conf.checkpointing.dirpath, "finetune"),
        filename=f"{wandb_run.name}-finetune-{{epoch}}-{{finetune_val_abundance_r2:.2f}}",
        monitor="finetune_val_abundance_r2",
        mode=conf.checkpointing.mode,
        save_top_k=conf.checkpointing.save_top_k,
        save_last=conf.checkpointing.save_last
    )
    
    # Create early stopping callback - typically for finetuning
    # Ensure this monitors the correct stage-specific metric if active only in one stage
    # If early stopping can apply to multiple stages, this needs to be dynamic or have separate instances.
    # Assuming it's primarily for finetune for now.
    early_stopping_monitor_metric = f"finetune_val_abundance_r2" 
    early_stopping = EarlyStopping(
        monitor=early_stopping_monitor_metric,
        patience=conf.early_stopping.get('patience', 5),
        mode=conf.early_stopping.get('mode', 'max'),
        min_delta=conf.early_stopping.get('min_delta', 0.001)
    )
    
    # Training loop
    final_metrics = {}
    
    # 1. Self-supervised learning stage
    if conf.training.stages.ssl.epochs > 0:
        print(f"Starting SSL Stage")
        data_module = HeteroGraphDataModule(
            data_dir=conf.data.data_dir,
            batch_size=conf.training.stages.ssl.batch_size,
            num_workers=conf.data.num_workers,
            stage="ssl",
            edge_drop=conf.model.edge_drop, # These are model hparams, but DataModule might use them if it does aug
            feature_mask=conf.model.feature_mask,
            sample_fraction=conf.data.sample_fraction,
            similarity_threshold=conf.data.similarity_threshold # Pass to SSL data_module
        )
        data_module.setup()
        
        lightning_module = HeteroGNNTrainer(
            model=model,
            config=conf,
            stage="ssl",
            edge_drop=conf.model.edge_drop,
            feature_mask=conf.model.feature_mask,
            log_every_n_steps=5  # Log every 5 steps
        )
        
        # Create trainer for SSL stage - no early stopping
        ssl_trainer = pl.Trainer(
            max_epochs=conf.training.stages.ssl.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=conf.general.num_gpus,
            precision=conf.general.precision,
            logger=wandb_logger,
            callbacks=[ssl_checkpoint],  # SSL-specific checkpoint, NO early stopping
            gradient_clip_val=conf.training.gradient_clip_val,
            accumulate_grad_batches=conf.training.stages.ssl.accumulate_grad_batches,
            gradient_clip_algorithm=conf.training.gradient_clip_algorithm,
            deterministic=True
        )
        ssl_trainer.fit(lightning_module, datamodule=data_module)
        
        # Store SSL metrics
        for k, v in ssl_trainer.callback_metrics.items():
            if isinstance(v, torch.Tensor):
                final_metrics[k] = v.item()
            else:
                final_metrics[k] = v
    
    # 2. Supervised learning stage
    if conf.training.stages.supervised.epochs > 0:
        print(f"Starting Supervised Stage")
        data_module = HeteroGraphDataModule(
            data_dir=conf.data.data_dir,
            batch_size=conf.training.stages.supervised.batch_size,
            num_workers=conf.data.num_workers,
            stage="supervised",
            edge_drop=conf.model.edge_drop,
            feature_mask=conf.model.feature_mask,
            sample_fraction=conf.data.sample_fraction,
            similarity_threshold=conf.data.similarity_threshold # Pass to supervised data_module
        )
        data_module.setup()
        
        lightning_module = HeteroGNNTrainer(
            model=model,
            config=conf,
            stage="supervised",
            edge_drop=conf.model.edge_drop,
            feature_mask=conf.model.feature_mask,
            log_every_n_steps=5  # Log every 5 steps
        )
        
        # Create trainer for supervised stage - no early stopping
        supervised_trainer = pl.Trainer(
            max_epochs=conf.training.stages.supervised.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=conf.general.num_gpus,
            precision=conf.general.precision,
            logger=wandb_logger,
            callbacks=[supervised_checkpoint],  # No early stopping in supervised stage
            gradient_clip_val=conf.training.gradient_clip_val,
            accumulate_grad_batches=conf.training.stages.supervised.accumulate_grad_batches,
            gradient_clip_algorithm=conf.training.gradient_clip_algorithm,
            deterministic=True
        )
        supervised_trainer.fit(lightning_module, datamodule=data_module)
        
        # Store supervised metrics
        for k, v in supervised_trainer.callback_metrics.items():
            if isinstance(v, torch.Tensor):
                final_metrics[k] = v.item()
            else:
                final_metrics[k] = v
    
    # 3. Fine-tuning stage
    if conf.training.stages.finetune.epochs > 0:
        print(f"Starting Fine-tuning Stage")
        data_module = HeteroGraphDataModule(
            data_dir=conf.data.data_dir,
            batch_size=conf.training.stages.finetune.batch_size,
            num_workers=conf.data.num_workers,
            stage="finetune",
            edge_drop=conf.model.edge_drop, 
            feature_mask=conf.model.feature_mask,
            sample_fraction=conf.data.sample_fraction,
            similarity_threshold=conf.data.similarity_threshold # Pass to finetune data_module
        )
        data_module.setup()
        
        lightning_module = HeteroGNNTrainer(
            model=model,
            config=conf,
            stage="finetune",
            edge_drop=conf.model.edge_drop,
            feature_mask=conf.model.feature_mask,
            log_every_n_steps=5  # Log every 5 steps
        )
        
        # Create trainer for fine-tuning stage - apply early stopping only here
        finetune_trainer = pl.Trainer(
            max_epochs=conf.training.stages.finetune.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=conf.general.num_gpus,
            precision=conf.general.precision,
            logger=wandb_logger,
            callbacks=[finetune_checkpoint, early_stopping],  # Apply early stopping during fine-tuning
            gradient_clip_val=conf.training.gradient_clip_val,
            accumulate_grad_batches=conf.training.stages.finetune.accumulate_grad_batches,
            gradient_clip_algorithm=conf.training.gradient_clip_algorithm,
            deterministic=True
        )
        finetune_trainer.fit(lightning_module, datamodule=data_module)
        
        # Store fine-tuning metrics
        for k, v in finetune_trainer.callback_metrics.items():
            if isinstance(v, torch.Tensor):
                final_metrics[k] = v.item()
            else:
                final_metrics[k] = v
    
    # Log final metrics to WandB
    wandb.log(final_metrics)

if __name__ == "__main__":
    # Check if running as sweep agent
    if os.environ.get('WANDB_SWEEP_ID'):
        # Running as sweep agent - just train the model
        train_model_with_wandb()
    else:
        # Initialize the sweep
        with open('wandb_sweep_config.yaml', 'r') as f:
            sweep_config = yaml.safe_load(f)
        
        # Initialize the sweep
        sweep_id = wandb.sweep(sweep_config, project="MetaBiomeX")
        
        # Get number of parallel jobs from config or default to 8
        n_parallel = sweep_config.get('parallel_jobs', 8)
        
        # Start sweep agents in parallel using different GPUs
        processes = []
        for i in range(n_parallel):
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(i)  # Assign specific GPU to each agent
            
            # Start a new process for each agent
            cmd = f"wandb agent {sweep_id}"
            p = subprocess.Popen(cmd.split(), env=env)
            processes.append(p)
        
        # Wait for all processes to complete
        for p in processes:
            p.wait() 