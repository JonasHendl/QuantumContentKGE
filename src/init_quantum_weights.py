import logging
import math
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import pennylane as qml
from jaxlib.xla_extension import ArrayImpl

# Dictionary mapping initialization types to their corresponding functions
init_parameter_weights_twos = {
    "uniform": lambda key, shapes: [
        jax.random.uniform(
            jax.random.fold_in(key, i),
            shape=(s if isinstance(s, tuple) else (s,)),
            minval=-4 * jnp.pi,
            maxval=4 * jnp.pi,
        )
        for i, s in enumerate(shapes)
    ],
    "normal": lambda key, shapes, number_qubits: [
        jax.random.normal(
            jax.random.fold_in(key, i), shape=(s if isinstance(s, tuple) else (s,))
        ) * 1/number_qubits
        for i, s in enumerate(shapes)
    ],
}
init_parameter_weights_strongly = {
    "uniform": lambda key, shape: jax.random.uniform(
        key, shape=shape, minval=-4*jnp.pi, maxval=4*jnp.pi
    ),
    "normal": lambda key, shape, number_qubits: jax.random.normal(key, shape=shape) * 1/number_qubits,
}

def make_negative(weights):
    if isinstance(weights[0], list):
        return [[-x for x in sublist] for sublist in weights]
    else:
        return [-x for x in weights]


def initialize_weights(
    config,
    max_wire: int,
    key: int = 0,
    init_type: Literal["uniform", "normal"] = "uniform",
) -> ArrayImpl:
    """
    Initialize weights for quantum circuit layers.

    Args:
        config: Configuration object containing weights_path and strongly_entangling_layers
        max_wire: Maximum number of quantum wires
        key: Random number generator key
        init_type: Type of initialization ("uniform" or "normal")

    Returns:
        ArrayImpl: Initialized weights array
    """
    if config.weights_path is not None:
        return jnp.load(config.weights_path)

    n_layers = config.strongly_entangling_layers
    if config.layer_type == "strongly_entangling":
        shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=max_wire)
        return init_parameter_weights_strongly[init_type](jax.random.PRNGKey(key), shape, config.number_qubits)

    elif config.layer_type == "simplified_two_design":
        shape = qml.SimplifiedTwoDesign.shape(n_layers=n_layers, n_wires=max_wire)
        return init_parameter_weights_twos[init_type](jax.random.PRNGKey(key), shape, config.number_qubits)
    else:
        raise ValueError(f"Unsupported layer type: {config.layer_type}")



def identity_initialize_weights(
    config,
    max_wire: int,
    key: int = 0,
    init_type: Literal["uniform", "normal"] = "uniform",
):
    """
    Initialize weights using identity blocks.

    Args:
        config: Configuration object containing weights_path and strongly_entangling_layers
        max_wire: Maximum number of quantum wires
        key: Random number generator key (default: 0)
        init_type: Type of initialization ("uniform" or "normal")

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
        init_type=init_type,
        layer_type=config.layer_type,
    )

    return weights


def initialize_identity_blocks(
    total_layers: int,
    n_wires: int,
    prng_key: jax.random.PRNGKey,
    weights_path: Optional[str] = None,
    init_type: Literal["uniform", "normal"] = "uniform",
    layer_type: str = "strongly_entangling",
) -> jnp.ndarray:
    """
    Initialize weights for StronglyEntanglingLayers using the identity block strategy.
    Handles odd numbers of layers by adding a randomly initialized layer at the end.

    Args:
        total_layers: Total number of layers in the circuit
        n_wires: Number of qubits
        prng_key: JAX PRNG key for random initialization
        weights_path: Optional path to load pre-saved weights
        init_type: Type of initialization ("uniform" or "normal")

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

    # Get shapes and weight init fn based on layer type
    if layer_type == "strongly_entangling":
        block_shape = qml.StronglyEntanglingLayers.shape(n_layers=layers_per_block, n_wires=n_wires)
        init_weights = init_parameter_weights_strongly
        remaining_shape_fn = lambda n: qml.StronglyEntanglingLayers.shape(n_layers=n, n_wires=n_wires)
    elif layer_type == "simplified_two_design":
        block_shape = qml.SimplifiedTwoDesign.shape(n_layers=layers_per_block, n_wires=n_wires)
        init_weights = init_parameter_weights_twos
        remaining_shape_fn = lambda n: qml.SimplifiedTwoDesign.shape(n_layers=n, n_wires=n_wires)
    else:
        raise ValueError(f"Unsupported layer type: {layer_type}")

    def initialize_single_block(key: jax.random.PRNGKey) -> list:
        # Initialize first half of the block using specified distribution
        key1, key2 = jax.random.split(key)
        first_half = init_weights[init_type](key1, block_shape)

        # Initialize second half to be the inverse of the first half
        second_half = make_negative(first_half)

        return [first_half, second_half]

    # Initialize all blocks
    blocks = []
    for i in range(n_blocks):
        key1, key2 = jax.random.split(key1)
        block = initialize_single_block(key2)
        blocks.append(block)

    # Handle remaining layers (if any)
    if remaining_layers > 0:
        remaining_shape = remaining_shape_fn(remaining_layers)
        # Use smaller range for remaining layer
        if init_type == "uniform":
            remaining_weights = jax.random.uniform(
                key3,
                shape=remaining_shape,
                minval=-jnp.pi / 4,
                maxval=jnp.pi / 4,
            )
        else:  # normal
            remaining_weights = jax.random.normal(key3, shape=remaining_shape)
        blocks.append(remaining_weights)

    return jnp.concatenate(blocks)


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


initialization_fns = {
    "identity": identity_initialize_weights,
    "default": initialize_weights,
}
