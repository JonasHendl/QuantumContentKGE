#!/bin/bash

generate_yaml_name() {
    local model=$1
    local agg_fn=$2
    local dataset=$3
    local nld_type=$4
    model=$(echo "$model" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
    agg_fn=$(echo "$agg_fn" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
    dataset=$(echo "$dataset" | tr '[:upper:]' '[:lower:]' | tr -d ' ')
    echo "${model}_${agg_fn}_${dataset}_${nld_type}.yaml"
}

generate_yaml() {
    local template=$1
    local output_file=$2
    local model=$3
    local agg_fn=$4
    local dataset=$5
    local nld_type=$6
    
    cp "$template" "$output_file"
    
    local circuit_type=$(grep "^circuit_type:" "$template" | awk -F'"' '{print $2}')
    local num_qubits=$(grep "^number_qubits_high:" "$template" | awk '{print $2}')
    
    sed -i "s/^model:.*$/model: \"$model\"/" "$output_file"
    sed -i "s/^aggregation_fn:.*$/aggregation_fn: \"$agg_fn\"/" "$output_file"
    sed -i "s/^data_set_name:.*$/data_set_name: \"$dataset\"/" "$output_file"
    
    if [ "$nld_type" == "label_only" ]; then
        sed -i '/^nld_keys:/,/^[^ ]/c\nld_keys:\n  - "label"' "$output_file"
    else
        sed -i '/^nld_keys:/,/^[^ ]/c\nld_keys:\n  - "label"\n  - "description"' "$output_file"
    fi
    
    experiment_name="${circuit_type}_${num_qubits}q_${model}_${agg_fn}_${dataset}_${nld_type}"
    sed -i "s/^experiment_name:.*$/experiment_name: \"$experiment_name\"/" "$output_file"
}

submit_slurm_job() {
    local yaml_file=$1
    local timestamp=$2
    local job_name=$(basename "$yaml_file" .yaml)
    local circuit_type=$(grep "^circuit_type:" "$yaml_file" | awk -F'"' '{print $2}')
    local num_qubits=$(grep "^number_qubits_high:" "$yaml_file" | awk '{print $2}')
    local output_dir="outputs/${circuit_type}_${num_qubits}q_${job_name}"

    
    mkdir -p "$output_dir"
    
    cat << EOF > "submit_${yaml_file%.yaml}.slurm"
#!/bin/bash
#SBATCH --mail-user=jonas.hendl@t-online.de
#SBATCH --mail-type=ALL
#SBATCH --time=06-23:00:00
#SBATCH --partition=alpha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=$output_dir/%j_%x_${timestamp}.out
#SBATCH --error=$output_dir/%j_%x_${timestamp}.err
#SBATCH --cpus-per-task=4

set -e
set -x

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export XLA_PYTHON_CLIENT_PREALLOCATE=false

YAML_FILE="$yaml_file"
EXPERIMENT_NAME=\$(basename "\${YAML_FILE%.*}")
export SLURM_JOB_NAME="\$EXPERIMENT_NAME"

# Redirect all stdout and stderr to log file
exec 1> >(tee -a "$output_dir/\${SLURM_JOB_ID}_\${SLURM_JOB_NAME}_${timestamp}.log") 2>&1

echo "Starting job at \$(date)"
echo "Job ID: \${SLURM_JOB_ID}"
echo "Job Name: \${SLURM_JOB_NAME}"

module --force purge
module load release/24.04 GCCcore/13.2.0
module load poetry
module load cuDNN/8.9.2.26-CUDA-12.1.1

source "\$(poetry env info --path)/bin/activate"

python run_experiment.py "\$YAML_FILE"

echo "Job completed successfully at \$(date)"
EOF

    sbatch "submit_${yaml_file%.yaml}.slurm"
}
#"neural_baseline" 
# "entity_predicate_attention" "additive_quantum" "scaled_additive_quantum" "stacking_quantum"
# "wn18rr"
#"label_only"
#"label_desc"
main() {
    local meta_yaml="strongly_meta.yaml"
    local timestamp=$(date +"%d-%H-%M")
    
    models=("quantum" "neural_baseline") # "neural_baseline"
    agg_functions=("predicate_entity_attention" "stacking_quantum" "entity_predicate_attention" "additive_quantum" "scaled_additive_quantum"
) # "entity_predicate_attention" "additive_quantum" "scaled_additive_quantum" "stacking_quantum"
    datasets=("fb15k237" "wn18rr")
    nld_types=("label_only" "label_desc")
    
    for model in "${models[@]}"; do
        for agg_fn in "${agg_functions[@]}"; do
            for dataset in "${datasets[@]}"; do
                for nld_type in "${nld_types[@]}"; do
                    yaml_file=$(generate_yaml_name "$model" "$agg_fn" "$dataset" "$nld_type")
                    generate_yaml "$meta_yaml" "$yaml_file" "$model" "$agg_fn" "$dataset" "$nld_type"
                    echo "Generated $yaml_file"
                    submit_slurm_job "$yaml_file" "$timestamp"
                    echo "Submitted SLURM job for $yaml_file"
                    sleep 0.5
                done
            done
        done
    done
}

main