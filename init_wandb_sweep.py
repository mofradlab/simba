#!/usr/bin/env python
import wandb
import yaml
import argparse

def main():
    parser = argparse.ArgumentParser(description='Initialize a WandB sweep')
    parser.add_argument('--config', type=str, default='wandb_sweep_config.yaml', 
                        help='Path to the sweep configuration file')
    parser.add_argument('--project', type=str, default='MetaBiomeX',
                        help='WandB project name')
    parser.add_argument('--entity', type=str, default='mypersonalteam',
                        help='WandB entity/username')
    args = parser.parse_args()
    
    # Load sweep configuration
    with open(args.config, 'r') as f:
        sweep_config = yaml.safe_load(f)
    
    # Initialize the sweep
    sweep_id = wandb.sweep(sweep_config, project=args.project, entity=args.entity)
    
    print(f"Sweep initialized with ID: {sweep_id}")
    print(f"To run sweep agents, use: python run_wandb_agents.py --sweep_id {sweep_id} --entity {args.entity}")
    
    return sweep_id

if __name__ == "__main__":
    main() 