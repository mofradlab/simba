#!/bin/bash

# Set environment variable for better error reporting
export HYDRA_FULL_ERROR=1

# Default values
CHECKPOINT_PATH=""
STARTING_STAGE=""
ENTITY="mypersonalteam" # Default WandB entity

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        --checkpoint)
        CHECKPOINT_PATH="$2"
        shift # past argument
        shift # past value
        ;;
        --starting_stage)
        STARTING_STAGE="$2"
        shift # past argument
        shift # past value
        ;;
        --entity)
        ENTITY="$2"
        shift # past argument
        shift # past value
        ;;
        *)    # unknown option
        echo "Unknown option: $1"
        exit 1
        ;;
    esac
done

# Make core scripts executable
chmod +x run_wandb_agents.py

SWEEP_INIT_OUTPUT=""
PROJECT_NAME="" # Will be set based on the path taken

if [ -n "$CHECKPOINT_PATH" ] && [ -n "$STARTING_STAGE" ]; then
    echo "Running sweep from checkpoint: $CHECKPOINT_PATH, starting at stage: $STARTING_STAGE"
    chmod +x train_wandb_sweep_from_checkpoint.py
    SWEEP_INIT_OUTPUT=$(python train_wandb_sweep_from_checkpoint.py --checkpoint "$CHECKPOINT_PATH" --starting_stage "$STARTING_STAGE")
    PROJECT_NAME="MetaBiomeX_Resumed_Sweep" # As defined in train_wandb_sweep_from_checkpoint.py
else
    echo "Running default sweep initialization (no checkpoint specified or missing starting_stage)"
    if [ ! -f init_wandb_sweep.py ]; then
        echo "Error: init_wandb_sweep.py not found for default sweep."
        exit 1
    fi
    chmod +x init_wandb_sweep.py
    chmod +x train_wandb_sweep.py # Original training script for default sweep
    SWEEP_INIT_OUTPUT=$(python init_wandb_sweep.py --entity "$ENTITY")
    PROJECT_NAME="MetaBiomeX" # Default project for the original sweep
fi

# Extract just the sweep ID from the output
# This assumes the Python script prints "Sweep initialized with ID: <sweep_id>"
SWEEP_ID=$(echo "$SWEEP_INIT_OUTPUT" | grep -o "Sweep initialized with ID: [a-zA-Z0-9]*" | awk '{print $NF}')

if [ -z "$SWEEP_ID" ]; then
    echo "Failed to get sweep ID. Check the output of the sweep initialization script:"
    echo "--- Start of initialization script output ---"
    echo "$SWEEP_INIT_OUTPUT"
    echo "--- End of initialization script output ---"
    exit 1
fi

echo "Sweep initialized with ID: $SWEEP_ID for project $PROJECT_NAME"

# Run the sweep agents
echo "Starting sweep agents..."
python run_wandb_agents.py --sweep_id "$SWEEP_ID" --entity "$ENTITY" --project "$PROJECT_NAME"

echo "Sweep completed!" 