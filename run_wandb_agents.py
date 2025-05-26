#!/usr/bin/env python
import argparse
import subprocess
import os
import torch
import time
import signal
import sys

def get_gpu_count():
    """Get number of available GPUs"""
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 0

def run_agent(sweep_id, project, entity, gpu_id, count=1):
    """Run a WandB agent on a specific GPU"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    cmd = ["wandb", "agent", "--count", str(count), f"{entity}/{project}/{sweep_id}"]
    
    # Print the command being run
    print(f"Starting agent on GPU {gpu_id}: {' '.join(cmd)}")
    
    # Start the process
    return subprocess.Popen(cmd, env=env)

def main():
    parser = argparse.ArgumentParser(description='Run WandB sweep agents')
    parser.add_argument('--sweep_id', type=str, required=True,
                        help='WandB sweep ID')
    parser.add_argument('--project', type=str, default='MetaBiomeX',
                        help='WandB project name')
    parser.add_argument('--entity', type=str, default='mypersonalteam',
                        help='WandB entity/username')
    parser.add_argument('--count', type=int, default=1,
                        help='Number of runs per agent')
    parser.add_argument('--gpus', type=str, default=None,
                        help='Comma-separated list of GPU IDs to use (default: all available)')
    args = parser.parse_args()
    
    # Get GPU IDs
    if args.gpus:
        gpu_ids = [int(x) for x in args.gpus.split(',')]
    else:
        num_gpus = get_gpu_count()
        if num_gpus == 0:
            print("No GPUs available. Running on CPU.")
            gpu_ids = [-1]  # -1 means CPU
        else:
            gpu_ids = list(range(num_gpus))
    
    print(f"Starting {len(gpu_ids)} WandB agents for sweep {args.sweep_id} on GPUs {gpu_ids}")
    
    # Start agents
    processes = []
    for gpu_id in gpu_ids:
        agent_process = run_agent(args.sweep_id, args.project, args.entity, gpu_id, args.count)
        processes.append(agent_process)
    
    # Handle termination signals
    def signal_handler(sig, frame):
        print("Terminating all agents...")
        for p in processes:
            p.terminate()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Wait for all processes to complete
    try:
        for p in processes:
            p.wait()
    except KeyboardInterrupt:
        print("Received keyboard interrupt. Terminating agents...")
        for p in processes:
            p.terminate()
        sys.exit(1)

if __name__ == "__main__":
    main() 