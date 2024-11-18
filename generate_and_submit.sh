#!/bin/bash

# Function to generate a YAML file name based on parameters
generate_yaml_name() {
    local model=$1
    local agg_fn=$2
    local dataset=$3
    
    # Convert to lowercase and remove spaces
    model=$(echo "$model" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
    agg_fn=$(echo "$agg_fn" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
    dataset=$(echo "$dataset" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
    
    echo "${model}_${agg_fn}_${dataset}.yaml"
}

# Function to generate a single YAML file with specific parameters
generate_yaml() {
    local template=$1
    local output_file=$2
    local model=$3
    local agg_fn=$4
    local dataset=$5
    
    # Create new YAML with selected parameters
    cp "$template" "$output_file"
    
    # Update the parameters
    sed -i "s/^model:.*$/model: \"$model\"/" "$output_file"
    sed -i "s/^aggregation_fn:.*$/aggregation_fn: \"$agg_fn\"/" "$output_file"
    sed -i "s/^data_set_name:.*$/data_set_name: \"$dataset\"/" "$output_file"
    
    # Set experiment name to match file name without extension
    experiment_name=$(basename "$output_file" .yaml)
    sed -i "s/^experiment_name:.*$/experiment_name: \"$experiment_name\"/" "$output_file"
}

# SLURM submission function
submit_slurm_job() {
    local yaml_file=$1
    
    cat << EOF > "submit_${yaml_file%.yaml}.slurm"
#!/bin/bash
#SBATCH --mail-user=velocity825@gmail.com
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

set -e
set -x

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export XLA_PYTHON_CLIENT_PREALLOCATE=false

YAML_FILE="$yaml_file"
EXPERIMENT_NAME=\$(basename "\${YAML_FILE%.*}")
export SLURM_JOB_NAME="\$EXPERIMENT_NAME"

# Load modules
module --force purge
module load release/24.04 GCCcore/13.2.0
module load poetry
module load cuDNN/8.9.2.26-CUDA-12.1.1

# Activate Poetry environment
source "\$(poetry env info --path)/bin/activate"

# Run preprocessing and experiment
python run_preprocessing.py "\$YAML_FILE"
python run_experiment.py "\$YAML_FILE"

echo "Job completed successfully"
EOF

    sbatch "submit_${yaml_file%.yaml}.slurm"
}

# Main execution
main() {
    local meta_yaml="meta.yaml"
    
    # Define the combinations you want to test
    models=("quantum" "neural_baseline")
    agg_functions=("predicate_entity_attention" "additive_quantum" "scaled_additive_quantum" "stacking_quantum" "predicate_entity_attention_without_residual")
    datasets=("fb15k237" "wn18rr")
    
    # Generate YAML files and submit jobs for each combination
    for model in "${models[@]}"; do
        for agg_fn in "${agg_functions[@]}"; do
            for dataset in "${datasets[@]}"; do
                # Generate YAML filename
                yaml_file=$(generate_yaml_name "$model" "$agg_fn" "$dataset")
                
                # Generate YAML file
                generate_yaml "$meta_yaml" "$yaml_file" "$model" "$agg_fn" "$dataset"
                
                echo "Generated $yaml_file"
                
                # Submit SLURM job
                submit_slurm_job "$yaml_file"
                
                echo "Submitted SLURM job for $yaml_file"
                
                # Optional: Add delay between submissions to prevent overwhelming the scheduler
                sleep 2
            done
        done
    done
}

# Run the script
main
