# tests/test_quantum_models.py
import jax.numpy as jnp
import pytest

from src.dataclasses import AggregationConfig, TrainingConfig
from src.quantum_circuit import QuantumSimulation, circuit


def test_quantum_simulation_initialization():
    """Test basic initialization of QuantumSimulation class"""
    config = TrainingConfig(
        model="stacking_quantum",
        aggregation_fn="stacking_quantum",
        init_weights_equally=True,
        init_strategy="identity",
        init_distribution="uniform",
        strongly_entangling_layers=2,
        dropout=0.1,
        target_dim_digital=64,
        epochs=10,
        batch_size=32,
        learning_rate=0.001,
        loss_fn="mean_squared_error",
        neg_per_pos_sample=1,
        negative_sampler="basic",
        look_up_file={
            "entity": "tests/fixtures/entity_embeddings.json",
            "relation": "tests/fixtures/relation_embeddings.json",
        },
        data_set_name="Kinship",
    )

    model = QuantumSimulation(config)
    assert model is not None
    assert model.max_wire == 6  # For 64 dim
    assert model.weights is not None


import jax.numpy as jnp
# tests/test_init_weights.py
import pytest

from src.init_quantum_weights import (identity_initialize_weights,
                                      initialize_weights)


def test_initialize_weights():
    """Test weight initialization"""
    config = TrainingConfig(
        model="stacking_quantum",
        aggregation_fn="stacking_quantum",
        init_weights_equally=True,
        init_strategy="identity",
        init_distribution="uniform",
        strongly_entangling_layers=2,
        dropout=0.1,
        target_dim_digital=64,
        epochs=10,
        batch_size=32,
        learning_rate=0.001,
        loss_fn="mean_squared_error",
        neg_per_pos_sample=1,
        negative_sampler="basic",
        look_up_file={},
        data_set_name="Kinship",
    )

    weights = initialize_weights(config, max_wire=6)
    assert weights is not None
    assert isinstance(weights, jnp.ndarray)
    assert len(weights.shape) == 3  # Check dimensions


import jax.numpy as jnp
# tests/test_aggregation.py
import pytest

from src.aggregation_functions import (additive_aggregation,
                                       scaled_additive_aggregation,
                                       stacking_aggregation)


def test_additive_aggregation():
    """Test additive aggregation function"""
    batch_size = 2
    embedding_dim = 4
    inputs = jnp.ones((batch_size, 3, embedding_dim))

    subject_predicate, object_ = additive_aggregation(inputs)

    assert subject_predicate.shape == (batch_size, embedding_dim)
    assert object_.shape == (batch_size, embedding_dim)


import json
import os

# tests/conftest.py
import pytest


@pytest.fixture
def sample_config():
    """Fixture providing sample training configuration"""
    return TrainingConfig(
        model="stacking_quantum",
        aggregation_fn="stacking_quantum",
        init_weights_equally=True,
        init_strategy="identity",
        init_distribution="uniform",
        strongly_entangling_layers=2,
        dropout=0.1,
        target_dim_digital=64,
        epochs=10,
        batch_size=32,
        learning_rate=0.001,
        loss_fn="mean_squared_error",
        neg_per_pos_sample=1,
        negative_sampler="basic",
        look_up_file={},
        data_set_name="Kinship",
    )


@pytest.fixture
def setup_test_files(tmp_path):
    """Fixture to create temporary test files"""
    # Create entity embeddings
    entity_data = {"0": [0.1] * 64, "1": [0.2] * 64}
    entity_file = tmp_path / "entity_embeddings.json"
    with open(entity_file, "w") as f:
        json.dump(entity_data, f)

    # Create relation embeddings
    relation_data = {"0": [0.3] * 64, "1": [0.4] * 64}
    relation_file = tmp_path / "relation_embeddings.json"
    with open(relation_file, "w") as f:
        json.dump(relation_data, f)

    return {"entity": str(entity_file), "relation": str(relation_file)}


# run with pytest tests/


import jax.numpy as jnp
# tests/test_quantum_models_parametrized.py
import pytest

from src.dataclasses import TrainingConfig
from src.neural_baseline import NeuralBaseline
from src.quantum_circuit import QuantumSimulation

MODEL_CONFIGS = [
    pytest.param(
        {
            "model": "stacking_quantum",
            "target_dim_digital": 64,
            "strongly_entangling_layers": 2,
        },
        id="stacking-quantum-64d",
    ),
    pytest.param(
        {
            "model": "stacking_quantum",
            "target_dim_digital": 32,
            "strongly_entangling_layers": 4,
        },
        id="stacking-quantum-32d",
    ),
    pytest.param(
        {
            "model": "neural_baseline",
            "target_dim_digital": 64,
            "strongly_entangling_layers": 2,
        },
        id="neural-baseline-64d",
    ),
]

AGGREGATION_METHODS = [
    pytest.param("stacking_quantum", id="stacking"),
    pytest.param("additive_quantum", id="additive"),
    pytest.param("scaled_additive_quantum", id="scaled-additive"),
    pytest.param("predicate_entity_attention", id="attention"),
]

INITIALIZATION_STRATEGIES = [
    pytest.param(
        {"init_strategy": "identity", "init_distribution": "uniform"},
        id="identity-uniform",
    ),
    pytest.param(
        {"init_strategy": "identity", "init_distribution": "normal"},
        id="identity-normal",
    ),
    pytest.param(
        {"init_strategy": "default", "init_distribution": "uniform"},
        id="default-uniform",
    ),
]


@pytest.mark.parametrize("model_config", MODEL_CONFIGS)
def test_model_initialization(model_config, sample_config):
    """Test initialization of different model configurations"""
    config_dict = sample_config.model_dump()
    config_dict.update(model_config)
    config = TrainingConfig(**config_dict)

    if config.model == "neural_baseline":
        model = NeuralBaseline(config)
    else:
        model = QuantumSimulation(config)

    assert model is not None
    assert model.weights is not None
    if hasattr(model, "max_wire"):
        expected_wires = int(jnp.log2(config.target_dim_digital))
        assert model.max_wire == expected_wires


@pytest.mark.parametrize("aggregation_fn", AGGREGATION_METHODS)
def test_aggregation_methods(aggregation_fn, sample_config):
    """Test different aggregation methods"""
    config_dict = sample_config.model_dump()
    config_dict["aggregation_fn"] = aggregation_fn
    config = TrainingConfig(**config_dict)

    model = QuantumSimulation(config)

    # Test forward pass with dummy data
    batch_size = 2
    dummy_inputs = jnp.ones((batch_size, 3), dtype=jnp.int32)
    output = model.forward(dummy_inputs, model.weights, dropout=0.0, is_training=False)

    assert output is not None
    assert output.shape == (batch_size,)


@pytest.mark.parametrize("init_params", INITIALIZATION_STRATEGIES)
def test_weight_initialization_strategies(init_params, sample_config):
    """Test different weight initialization strategies"""
    config_dict = sample_config.model_dump()
    config_dict.update(init_params)
    config = TrainingConfig(**config_dict)

    model = QuantumSimulation(config)

    assert model.weights is not None
    # Check weights are within expected range
    if init_params["init_distribution"] == "uniform":
        assert jnp.all(model.weights >= -jnp.pi)
        assert jnp.all(model.weights <= jnp.pi)


# Test data configurations
DATASET_CONFIGS = [
    pytest.param(
        {"batch_size": 32, "neg_per_pos_sample": 1, "data_set_name": "Kinship"},
        id="kinship-small-batch",
    ),
    pytest.param(
        {"batch_size": 64, "neg_per_pos_sample": 2, "data_set_name": "Kinship"},
        id="kinship-medium-batch",
    ),
    pytest.param(
        {"batch_size": 128, "neg_per_pos_sample": 4, "data_set_name": "FB15k-237"},
        id="fb15k-large-batch",
    ),
]


@pytest.mark.parametrize("data_config", DATASET_CONFIGS)
def test_data_processing(data_config, setup_test_files):
    """Test data processing with different configurations"""
    config_dict = {
        "model": "stacking_quantum",
        "aggregation_fn": "stacking_quantum",
        "init_weights_equally": True,
        "init_strategy": "identity",
        "init_distribution": "uniform",
        "strongly_entangling_layers": 2,
        "dropout": 0.1,
        "target_dim_digital": 64,
        "epochs": 10,
        "learning_rate": 0.001,
        "loss_fn": "mean_squared_error",
        "look_up_file": setup_test_files,
        **data_config,
    }
    config = TrainingConfig(**config_dict)

    # Test data loading and batch creation
    from src.quantum_training import QuantumTraining

    trainer = QuantumTraining(config)

    # Verify batch size
    assert trainer.config.batch_size == data_config["batch_size"]

    # Check if training data is properly loaded
    assert trainer.train_data is not None
    assert len(trainer.train_data) > 0


# Test different loss functions and training configurations
TRAINING_CONFIGS = [
    pytest.param(
        {"loss_fn": "mean_squared_error", "learning_rate": 0.001, "dropout": 0.1},
        id="mse-small-lr",
    ),
    pytest.param(
        {"loss_fn": "binary_cross_entropy_loss", "learning_rate": 0.01, "dropout": 0.2},
        id="bce-medium-lr",
    ),
    pytest.param(
        {"loss_fn": "mean_squared_error", "learning_rate": 0.1, "dropout": 0.0},
        id="mse-large-lr",
    ),
]


@pytest.mark.parametrize("train_config", TRAINING_CONFIGS)
def test_training_configurations(train_config, sample_config, setup_test_files):
    """Test different training configurations"""
    config_dict = sample_config.model_dump()
    config_dict.update(train_config)
    config_dict["look_up_file"] = setup_test_files
    config = TrainingConfig(**config_dict)

    from src.quantum_training import QuantumTraining

    trainer = QuantumTraining(config)

    # Test single training step
    trainer.train_epoch(epoch=0, is_dry_run=True)

    # Basic assertions to ensure training didn't crash
    assert trainer.model is not None
    assert trainer.opt_state is not None


# Performance tests with different model sizes
PERFORMANCE_CONFIGS = [
    pytest.param(
        {"target_dim_digital": 16, "strongly_entangling_layers": 2, "batch_size": 32},
        id="small-model",
    ),
    pytest.param(
        {"target_dim_digital": 64, "strongly_entangling_layers": 4, "batch_size": 64},
        id="medium-model",
    ),
    pytest.param(
        {"target_dim_digital": 128, "strongly_entangling_layers": 6, "batch_size": 128},
        id="large-model",
    ),
]


@pytest.mark.parametrize("perf_config", PERFORMANCE_CONFIGS)
def test_model_performance(perf_config, sample_config, benchmark):
    """Benchmark different model configurations"""
    config_dict = sample_config.model_dump()
    config_dict.update(perf_config)
    config = TrainingConfig(**config_dict)

    def run_forward_pass():
        model = QuantumSimulation(config)
        batch_size = perf_config["batch_size"]
        dummy_inputs = jnp.ones((batch_size, 3), dtype=jnp.int32)
        _ = model.forward(dummy_inputs, model.weights, dropout=0.0, is_training=False)

    # Run benchmark
    benchmark(run_forward_pass)
