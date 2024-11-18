#!/bin/bash

# SBATCH parameters must come first!
#SBATCH --mail-user=jonas.hendl@t-online.de
#SBATCH --mail-type=ALL
#SBATCH --time=06-01:00:00
#SBATCH --partition=alpha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=%j_%x.log
#SBATCH --error=%j_%x.err
#SBATCH --signal=USR2@90
#SBATCH --cpus-per-task=4

# Enable error handling and debugging
set -e  # Exit on error
set -x  # Print commands as they're executed


export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Check if an argument was provided
if [ $# -eq 0 ]; then
    echo "Error: No YAML file specified" >&2
    echo "Usage: sbatch training.slurm /path/to/your.yaml" >&2
    exit 1
fi

# Store the first argument
YAML_FILE="$1"
echo "Processing YAML file: $YAML_FILE"

# Check if the file exists and is readable
if [ ! -r "$YAML_FILE" ]; then
    echo "Error: Cannot read file $YAML_FILE" >&2
    exit 1
fi

# Check if it's a YAML file
if [[ ! "$YAML_FILE" =~ \.(yaml|yml)$ ]]; then
    echo "Error: File $YAML_FILE is not a YAML file" >&2
    exit 1
fi

YAML_DIR=$(dirname "$YAML_FILE")
EXPERIMENT_NAME=$(basename "${YAML_FILE%.*}")  # Remove path and extension
echo "Experiment name: $EXPERIMENT_NAME"

# Let SLURM know the job name
export SLURM_JOB_NAME="$EXPERIMENT_NAME"

# Make a temporary copy of the YAML file in the current directory instead
cp "$YAML_FILE" "./${EXPERIMENT_NAME}_tmp.yaml" || { echo "Failed to create temporary YAML file" >&2; exit 1; }

# Replace the experiment_name in the YAML file
sed -i "s/^experiment_name:.*$/experiment_name: \"${EXPERIMENT_NAME}\"/" "./${EXPERIMENT_NAME}_tmp.yaml" || { echo "Failed to modify YAML file" >&2; exit 1; }

# Load necessary modules
echo "Loading modules..."
module --force purge
module load release/24.04 GCCcore/13.2.0
module load poetry
module load cuDNN/8.9.2.26-CUDA-12.1.1

# Activate your Poetry environment
echo "Activating Poetry environment..."
source "$(poetry env info --path)/bin/activate" || { echo "Failed to activate Poetry environment" >&2; exit 1; }

# Run your script with the modified YAML file
echo "Running preprocessing..."
python run_preprocessing.py "./${EXPERIMENT_NAME}_tmp.yaml"
echo "Running experiment..."
python run_experiment.py "./${EXPERIMENT_NAME}_tmp.yaml"

# Clean up the temporary file
rm "./${EXPERIMENT_NAME}_tmp.yaml"

echo "Job completed successfully"