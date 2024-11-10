import logging
from functools import partial

import jax
import jax.numpy as jnp
import pennylane as qml
from jax import vmap
from jaxlib.xla_extension import ArrayImpl
from pennylane import AmplitudeEmbedding, MottonenStatePreparation
from pennylane.measurements import ProbabilityMP

from src.dataclasses import AggregationConfig
from src.utils import read_json
from typing import Tuple, Optional
import math


def additive_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.add(inputs[:, 0, :], inputs[:, 1, :])
    object_ = inputs[:, -1, :]
    return subject_predicate, object_


def no_aggregation(inputs, config: AggregationConfig = None):
    return inputs[:, 0, :], inputs[:, 2, :]


def stacking_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 0, :]), axis=1)
    object_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 2, :]), axis=1)
    return subject_predicate, object_predicate


def scaled_additive_aggregation(inputs, config: AggregationConfig):
    scaled_input_0 = config.percentage_subject_predicate * inputs[:, 0, :]
    scaled_input_1 = (1 - config.percentage_subject_predicate) * inputs[:, 1, :]
    subject_predicate = jnp.add(scaled_input_0, scaled_input_1)
    object_ = inputs[:, -1, :]
    return subject_predicate, object_


def initialize_weights(config, max_wire: int, key: int = 0) -> ArrayImpl:
    """
    Initialize weights for quantum circuit layers.

    Args:
        config: Configuration object containing weights_path and strongly_entangling_layers
        max_wire: Maximum number of quantum wires
        key: Random number generator key

    Returns:
        ArrayImpl: Initialized weights array
    """
    if config.weights_path is not None:
        return jnp.load(config.weights_path)

    n_layers = config.strongly_entangling_layers
    shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=max_wire)
    return jax.random.normal(jax.random.PRNGKey(key), shape)


def identity_initialize_weights(config, max_wire: int, key: int = 0):
    """
    Initialize weights using identity blocks.

    Args:
        config: Configuration object containing weights_path and strongly_entangling_layers
        max_wire: Maximum number of quantum wires
        key: Random number generator key (default: 0)

    Returns:
        ArrayImpl: Initialized weights array using identity blocks
    """
    if config.weights_path is not None:
        return jnp.load(config.weights_path)

    weights = initialize_identity_blocks(
        total_layers=config.strongly_entangling_layers,
        n_wires=max_wire,
        prng_key=jax.random.PRNGKey(key),
        weights_path=config.weights_path,
    )

    return weights


initialization_fns = {
    "identity": identity_initialize_weights,
    "random": initialize_weights,
}

aggregation_fns = {
    "stacking_quantum": stacking_aggregation,
    "additive_quantum": additive_aggregation,
    "nlm_join_quantum": no_aggregation,
    "scaled_additive_quantum": scaled_additive_aggregation,
}


def calc_prob_spo(probs):
    return 2 * probs[:, 0] - 1


def strongly_entangling_block(features, weights, max_wire):
    features = (features - jnp.mean(features)) / jnp.std(features)
    AmplitudeEmbedding(features, wires=range(1, max_wire + 1))
    qml.StronglyEntanglingLayers(weights, wires=range(1, max_wire + 1))


def control(block, features, weights, max_wire, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, max_wire),
        control=ancilla_qubit,
        control_values=condition,
    )()


dev = qml.device("default.qubit", wires=[*range(0, 11)])


def _dropout(weights, rate, rng_key):
    bernoulli_mean = 1.0 - rate
    mask = jax.random.bernoulli(rng_key, p=bernoulli_mean, shape=weights.shape)
    return weights * mask / bernoulli_mean


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def circuit(inputs, weights, max_wire, rng_key, dropout=0.0) -> ProbabilityMP:

    weights = _dropout(weights, dropout, rng_key)

    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

    control(strongly_entangling_block, inputs[0], weights[0:1, ...], max_wire)
    control(
        strongly_entangling_block,
        inputs[1],
        weights[1:2, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


def _get_embeddings_rel(inputs, map_fn):
    vmap_over_batch = jax.vmap(map_fn, in_axes=0)
    return vmap_over_batch(inputs)


def _get_embeddings_ent(inputs, map_fn):
    vmap_over_n = jax.vmap(map_fn, in_axes=0)
    vmap_over_batch = jax.vmap(vmap_over_n, in_axes=0)
    return vmap_over_batch(inputs)


def _map_id_to_embedding(input_id, sorted_ids, sorted_embeddings):
    idx = jnp.searchsorted(sorted_ids, input_id, side="left")
    idx = jnp.where(idx < len(sorted_ids), idx, len(sorted_ids) - 1)
    matched_id = sorted_ids[idx]
    embedding = jnp.where(
        matched_id == input_id,
        sorted_embeddings[idx],
        jnp.zeros_like(sorted_embeddings[0]),
    )
    return embedding


def _sort_embeddings(id_to_embedding):
    ids = jnp.array([int(k) for k in id_to_embedding.keys()])
    embeddings = jnp.array(list(id_to_embedding.values()))
    sorted_indices = jnp.argsort(ids)
    return ids[sorted_indices], embeddings[sorted_indices]


@jax.jit
def batched_dot_product(subject_pred, object_):
    # Element-wise multiplication and sum over the 'values' axis
    return jnp.sum(subject_pred * object_, axis=1)


def ids_to_embeddings(inputs, map_entity_id_to_embedding, map_relation_id_to_embedding):
    inputs_embeddings = _get_embeddings_ent(
        inputs[:, [0, 2]], map_entity_id_to_embedding
    )
    relation_embeddings = _get_embeddings_rel(
        inputs[:, 1], map_relation_id_to_embedding
    )

    inputs_embeddings = jnp.concatenate(
        (
            inputs_embeddings[:, :1, :],
            relation_embeddings[:, None, :],
            inputs_embeddings[:, 1:, :],
        ),
        axis=1,
    )
    return inputs_embeddings


def determine_block_structure(total_layers: int, n_wires: int) -> Tuple[int, int, int]:
    """
    Determine the optimal number of blocks and layers per block, handling odd numbers of layers.

    Args:
        total_layers: Total number of layers in the circuit
        n_wires: Number of qubits

    Returns:
        Tuple of (n_blocks, layers_per_block, remaining_layers)
    """
    # Minimum layers needed per half block for entanglement
    min_layers_per_half_block = max(2, n_wires // 4)

    # Maximum layers per half block to avoid approaching 2-designs
    max_layers_per_half_block = max(3, int(2 * math.log2(n_wires)))

    # Target layers per half block
    target_layers = (min_layers_per_half_block + max_layers_per_half_block) // 2

    # Calculate number of complete blocks possible
    n_blocks = total_layers // (2 * target_layers)
    n_blocks = max(1, n_blocks)

    # Calculate layers per block and remaining layers
    if n_blocks == 1:
        # Special case: if we only have one block, divide layers almost equally
        layers_per_block = total_layers // 2
        remaining_layers = total_layers % 2
    else:
        # Multiple blocks case
        layers_per_block = (total_layers - 1) // (2 * n_blocks)
        total_block_layers = 2 * n_blocks * layers_per_block
        remaining_layers = total_layers - total_block_layers

    return n_blocks, layers_per_block, remaining_layers


def initialize_identity_blocks(
    total_layers: int,
    n_wires: int,
    prng_key: jax.random.PRNGKey,
    weights_path: Optional[str] = None,
) -> jnp.ndarray:
    """
    Initialize weights for StronglyEntanglingLayers using the identity block strategy.
    Handles odd numbers of layers by adding a randomly initialized layer at the end.

    Args:
        total_layers: Total number of layers in the circuit
        n_wires: Number of qubits
        prng_key: JAX PRNG key for random initialization
        weights_path: Optional path to load pre-saved weights

    Returns:
        Array of initialized weights
    """
    logging.info(
        f"Initializing weights using identity blocks with {total_layers} layers"
    )
    if weights_path is not None:
        return jnp.load(weights_path)

    # Determine block structure
    n_blocks, layers_per_block, remaining_layers = determine_block_structure(
        total_layers, n_wires
    )

    # Split PRNG key for different random operations
    key1, key2, key3 = jax.random.split(prng_key, 3)

    # Get shapes
    block_shape = qml.StronglyEntanglingLayers.shape(
        n_layers=layers_per_block, n_wires=n_wires
    )

    def initialize_single_block(key: jax.random.PRNGKey) -> jnp.ndarray:
        # Initialize first half of the block randomly
        key1, key2 = jax.random.split(key)
        first_half = jax.random.uniform(
            key1, shape=block_shape, minval=-jnp.pi, maxval=jnp.pi
        )

        # Initialize second half to be the inverse of the first half
        second_half = -first_half

        # Combine both halves
        return jnp.concatenate([first_half, second_half])

    # Initialize all blocks
    blocks = []
    for i in range(n_blocks):
        key1, key2 = jax.random.split(key1)
        block = initialize_single_block(key2)
        blocks.append(block)

    # Handle remaining layers (if any)
    if remaining_layers > 0:
        remaining_shape = qml.StronglyEntanglingLayers.shape(
            n_layers=remaining_layers, n_wires=n_wires
        )
        remaining_weights = jax.random.uniform(
            key3,
            shape=remaining_shape,
            minval=-jnp.pi / 4,  # Using smaller range for remaining layer
            maxval=jnp.pi / 4,
        )
        blocks.append(remaining_weights)

    return jnp.concatenate(blocks)


class QuantumSimulation:
    def __init__(self, config) -> None:
        self.config = config
        self.model = config.model
        self.id_to_entity = read_json(config.look_up_file["entity"])
        self.id_to_relation = read_json(config.look_up_file["relation"])
        self.id_baseline = config.base_line == "id_baseline"
        self.cosine_base_line = config.base_line == "cosine_base_line"

        self.aggregation_fn = aggregation_fns.get(self.model, no_aggregation)
        self.aggregation_config = AggregationConfig(
            percentage_subject_predicate=config.percentage_subject_predicate
        )
        self.max_wire = int(
            jnp.round(jnp.log2(config.target_dim_digital)).astype(jnp.int32)
        )
        initialization_fn = initialization_fns.get(
            config.init_weights_equally, identity_initialize_weights
        )
        self.weights = self.initialize_head_tail_weights(initialization_fn)

        self.sorted_ids, self.sorted_embeddings = _sort_embeddings(self.id_to_entity)
        self.sorted_relation_ids, self.sorted_relation_embeddings = _sort_embeddings(
            self.id_to_relation
        )

        self.map_entity_id_to_embedding = partial(
            _map_id_to_embedding,
            sorted_ids=self.sorted_ids,
            sorted_embeddings=self.sorted_embeddings,
        )
        self.map_relation_id_to_embedding = partial(
            _map_id_to_embedding,
            sorted_ids=self.sorted_relation_ids,
            sorted_embeddings=self.sorted_relation_embeddings,
        )
        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {config.target_dim_digital}"
        )

    def initialize_head_tail_weights(self, init_func) -> ArrayImpl:
        weights = init_func(self.config, self.max_wire, key=0)
        if self.config.init_weights_equally:
            tail_weights = head_weights = weights
        else:
            head_weights = weights
            tail_weights = init_func(self.config, self.max_wire, key=1)
        return jnp.concatenate((head_weights, tail_weights))

    def forward(
        self, inputs: ArrayImpl, weights, dropout=0.0, rng_keys=jax.random.PRNGKey(0)
    ) -> ArrayImpl:
        """Inputs shape batch_size, 3"""

        inputs = ids_to_embeddings(
            inputs, self.map_entity_id_to_embedding, self.map_relation_id_to_embedding
        )

        subject_predicate, object_ = self.aggregation_fn(
            inputs, config=self.aggregation_config
        )

        aggregated_inputs = jnp.stack((subject_predicate, object_), axis=1)
        # aggregated_inputs shape batch_size, 2, target_dim_digital
        if self.cosine_base_line:
            return batched_dot_product(
                aggregated_inputs[:, 0, :], aggregated_inputs[:, 1, :]
            )

        dropout_keys = jax.random.split(rng_keys, inputs.shape[0])
        expanded_circuit = vmap(circuit, in_axes=(0, None, None, 0, None))
        probs = expanded_circuit(
            aggregated_inputs, weights, self.max_wire, dropout_keys, dropout
        )  # if some dim suddenly is not right check here: in_axes=(0, None, None, 0, None))
        return calc_prob_spo(probs)

    """def draw_circuit(self) -> None:
            jax.config.update("jax_enable_x64", True)
            expanded_circuit = vmap(circuit, in_axes=(1, None))
            inputs = (jax.random.uniform(jax.random.PRNGKey(2), (1, self.N**2)),) * 3
            fig, ax = qml.drawer.draw_mpl(
                expanded_circuit,
                style="pennylane",
                expansion_strategy="device",
                show_matrices=True,
            )(inputs, self.get_weights(), self.max_wire)
            fig.savefig("circuit.svg", dpi=600)"""
