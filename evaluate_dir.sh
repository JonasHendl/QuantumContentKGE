#!/bin/bash

# Function to submit evaluation job
submit_eval_job() {
    local study_dir=$1
    
    cat << EOF > "evaluate_${study_dir##*/}.slurm"
#!/bin/bash
#SBATCH --mail-user=velocity825@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --time=24:00:00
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

# Load modules
module --force purge
module load release/24.04 GCCcore/13.2.0
module load poetry
module load cuDNN/8.9.2.26-CUDA-12.1.1

# Activate Poetry environment
source "\$(poetry env info --path)/bin/activate"

# Run evaluation
python evaluate_runs_on_test_set.py --directory "$study_dir" --output "evaluation_results" --batch_size 5000 --n-evaluation-entities 100 --n-triples 100

echo "Evaluation completed successfully"
EOF

    sbatch "evaluate_${study_dir##*/}.slurm"
}

# Main execution
main() {
    local base_dir="$1"
    
    if [ -z "$base_dir" ]; then
        echo "Please provide a base directory path"
        exit 1
    fi
    
    # Find all subdirectories
    for study_dir in "$base_dir"/*/; do
        if [ -d "$study_dir" ]; then
            # Check if directory contains .db files
            if ls "$study_dir"/*.db 1> /dev/null 2>&1; then
                echo "Submitting evaluation job for ${study_dir}"
                submit_eval_job "$study_dir"
                sleep 2
            fi
        fi
    done
}

# Run script with provided directory
main "$1"
