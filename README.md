# Quantum Models for Knowledge Graph Embeddings

This project implements quantum circuit models for knowledge graph embeddings, with a focus on different quantum aggregation strategies. A neural baseline is included for comparison purposes.

## Core Features

### Quantum Implementations
- Quantum circuit models for knowledge graph representation
- Multiple quantum aggregation strategies:
  - Stacking quantum
  - Additive quantum 
  - Scaled additive quantum
  - Predicate-entity attention
- Identity and default quantum weight initialization
- Quantum circuit training with JAX optimization

### Supporting Features
- Hyperparameter optimization using Optuna with time-aware pruning
- Comprehensive GPU monitoring and memory profiling
- Support for multiple datasets (FB15k-237, WN18RR, Kinship, GDELT)
- Standard evaluation metrics (Mean Rank, Hits@3, Hits@10)
- Neural baseline for comparative evaluation

## Project Structure

```
.
├── src/
│   ├── aggregation_functions.py    # Quantum aggregation implementations
│   ├── custom_pruners.py           # Time-aware rank pruners
│   ├── dataclasses.py             # Data structures and configurations
│   ├── gpu_monitoring.py          # GPU resource monitoring
│   ├── hpo_objective.py           # Hyperparameter optimization
│   ├── init_quantum_weights.py    # Quantum weight initialization
│   ├── loss_functions.py          # Loss functions
│   ├── model_utils.py             # Model utilities
│   ├── neural_baseline.py         # Baseline implementation
│   ├── preprocessing.py           # Data preprocessing
│   ├── quantum_circuit.py         # Core quantum implementations
│   ├── quantum_training.py        # Quantum model training
│   ├── rank_based_evaluator.py    # Evaluation metrics
│   └── utils.py                   # General utilities
├── look_up_files/                 # Lookup files directory
├── outputs/                       # Results directory
├── poetry.lock                    # Poetry lock file
├── pyproject.toml                 # Poetry project configuration
└── README.md
```

## Installation

This project uses Poetry for dependency management.

1. Install Poetry:
```bash
curl -sSL https://install.python-poetry.org | python3 -
```

2. Clone the repository:
```bash
git clone [your-repository-url]
cd quantum-kg-embeddings
```

3. Install dependencies:
```bash
poetry install
```

## Usage

1. Prepare dataset:
```python
from src.preprocessing import CreateEmbeddingLookupTable
config = load_search_space("config.yaml")
lookup_creator = CreateEmbeddingLookupTable(config)
lookup_creator.run()
```

2. Train quantum model:
```python
from src.quantum_training import QuantumTraining
trainer = QuantumTraining(config)
trainer.train_epoch(epoch)
```

3. Evaluate performance:
```python
metrics = rank_eval_pipeline(
    trainer.model,
    trainer.kg,
    validation=True,
    n_triples=200,
    n_evaluation_entities=200
)
```

## Configuration

Example quantum model configuration:
```yaml
model: "stacking_quantum"  # Options: "additive_quantum", "scaled_additive_quantum"
experiment_name: "quantum_fb15k237"
aggregation_fn: "stacking_quantum"
init_weights_equally: [true]
init_strategy: ["identity"]
init_distribution: ["uniform"]
strongly_entangling_layers_low: 4
strongly_entangling_layers_high: 4
dropout_low: 0.0
dropout_high: 0.2
target_dim_digital_low: 6
target_dim_digital_high: 6
epochs: 100
batch_size_low: 6
batch_size_high: 8
learning_rate_low: 0.0001
learning_rate_high: 0.01
loss_fn: ["mean_squared_error"]
```

## Development

To set up development environment:

1. Create Poetry environment:
```bash
poetry shell
```

2. Run tests:
```bash
poetry run pytest
```

3. Format code:
```bash
poetry run black .
poetry run isort .
```

## GPU Monitoring

Built-in monitoring capabilities:
- Memory usage tracking
- Utilization monitoring
- Power usage monitoring
- Multiple monitoring methods (PyTorch, NVML, nvidia-smi)
- Automatic logging and visualization

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Your chosen license]
