# Quantum Models for Knowledge Graph Embeddings

This project implements quantum circuit models for knowledge graph embeddings, with a focus on different quantum aggregation strategies. A neural baseline is included for comparison purposes.

## Core Features

### Quantum Implementations
- Quantum circuit models for knowledge graph representation
- Pure JAX statevector simulation (no PennyLane runtime overhead)
- Quantum circuit training with JAX optimization (jit, vmap, value_and_grad)
- Identity and default quantum weight initialization
- Optional gradient accumulation via micro-batching

### Supporting Features
- Hyperparameter optimization using Optuna with time-aware pruning
- Comprehensive GPU monitoring and memory profiling
- Support for multiple datasets (FB15k-237, WN18RR, Kinship, GDELT)
- Standard evaluation metrics (Mean Rank, Hits@3, Hits@10)
- Neural baseline for comparative evaluation

## Circuit Types

All circuits use a swap-test structure: an ancilla qubit in superposition controls which embeddings are loaded, and the final measurement probability encodes similarity.

| Circuit | Blocks | Weights | Description |
|---------|--------|---------|-------------|
| `strongly_entangling` | 2 (head, tail) | Shared | AmplitudeEmbedding + StronglyEntanglingLayers per block |
| `efficient` | 2 (head, tail) | Shared | AngleEmbedding + SimplifiedTwoDesign per block |
| `three_step` | 3 (head, relation, tail) | Per-entity/relation | Head and tail use AmplitudeEmbedding + SEL; relation uses SEL only |
| `fqce` | 3 (head, relation, tail) | Per-entity/relation | All three blocks use StronglyEntanglingLayers only (no embedding) |

**Shared weights** means one weight array is used for all entities. **Per-entity/relation weights** means each entity and relation has its own weight array, selected at runtime by ID.

## Aggregation Functions

Aggregation functions combine the three input embeddings (subject, predicate, object) before they enter the circuit.

| Aggregation | Output | Description |
|-------------|--------|-------------|
| `nlm_join_quantum` (no_aggregation) | (subject, object) | Passes subject and object directly; predicate info is encoded in per-entity weights |
| `entire_triple` | (subject, predicate, object) | Passes all three embeddings unchanged |
| `additive_quantum` | (subject + predicate, object) | Adds subject and predicate embeddings |
| `scaled_additive_quantum` | (a*subject + (1-a)*predicate, object) | Weighted sum with configurable `percentage_subject_predicate` |
| `stacking_quantum` | (predicate\|\|subject, predicate\|\|object) | Concatenates predicate with subject and object (doubles embedding dimension) |
| `distmult` | (subject * predicate, object) | Element-wise multiplication |
| `true_entity_predicate_attention` | (attn(s,p)*p, attn(o,p)*p) | Softmax attention between entity and predicate |

### Valid Combinations

| Circuit type | Compatible aggregations |
|-------------|------------------------|
| `strongly_entangling`, `efficient` | `entire_triple`, `additive_quantum`, `scaled_additive_quantum`, `stacking_quantum`, `distmult`, `true_entity_predicate_attention` |
| `three_step`, `fqce` | `nlm_join_quantum` only (requires per-entity weight lookup) |

Using `three_step` or `fqce` with any aggregation other than `nlm_join_quantum` will cause a shape mismatch error because per-entity weight arrays are passed directly to the circuit without ID-based indexing.

## Project Structure

```
.
├── src/
│   ├── jax_quantum/               # Pure JAX quantum simulation
│   │   ├── gates.py               # Statevector gate primitives (H, RX, RY, RZ, CNOT, CZ)
│   │   ├── layers.py              # Layer templates (StronglyEntanglingLayers, SimplifiedTwoDesign)
│   │   ├── circuits.py            # Circuit implementations (the 4 circuit types)
│   │   └── utils.py               # Dropout, normalization utilities
│   ├── aggregation_functions.py   # Aggregation strategies
│   ├── dataclasses.py             # Data structures and configurations
│   ├── hpo_objective.py           # Hyperparameter optimization
│   ├── init_quantum_weights.py    # Quantum weight initialization
│   ├── loss_functions.py          # Loss functions
│   ├── quantum_models.py          # Circuit registry (imports from jax_quantum)
│   ├── quantum_simulation.py      # QuantumSimulation model (forward pass, vmap batching)
│   ├── quantum_training.py        # Training loop (gradient accumulation support)
│   ├── rank_based_evaluator.py    # Evaluation metrics (MR, Hits@k)
│   └── utils.py                   # General utilities
├── tests/
│   └── test_circuit_parity.py     # Regression tests for circuit correctness
├── search_space.yaml              # HPO search space configuration
├── pyproject.toml                 # Project configuration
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

Example `search_space.yaml` for a shared-weight circuit:
```yaml
model: "quantum"
circuit_type: "strongly_entangling"   # or "efficient"
aggregation_fn: "entire_triple"       # any aggregation works with shared-weight circuits
layer_type: "strongly_entangling"
number_qubits_low: 3
number_qubits_high: 6
strongly_entangling_layers_low: 1
strongly_entangling_layers_high: 3
batch_size_low: 5                     # actual batch_size = 2^value
batch_size_high: 7
learning_rate_low: 0.001
learning_rate_high: 0.03
dropout_low: 0
dropout_high: 20                      # divided by 100 -> 0.0 to 0.2
epochs: 20
loss_fn: ["mean_squared_error"]
```

Example for a per-entity-weight circuit:
```yaml
circuit_type: "three_step"            # or "fqce"
aggregation_fn: "nlm_join_quantum"    # MUST use nlm_join_quantum with three_step/fqce
```

Note: `batch_size` in the config is an exponent — the actual batch size is `2^batch_size`.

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
