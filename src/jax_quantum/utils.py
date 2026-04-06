"""Shared utility functions used by quantum circuits (both PennyLane and pure JAX)."""
from typing import Any

import jax
import jax.numpy as jnp


def _make_dropout_mask(
    rng_key: jnp.ndarray, shape: tuple, dropout_rate: float
) -> jnp.ndarray:
    """Generate dropout mask using bernoulli distribution."""
    return jax.random.bernoulli(rng_key, p=1.0 - dropout_rate, shape=shape)


def quantum_circuit_dropout(
    weights: Any, dropout_rate: float, rng_key: jnp.ndarray
) -> Any:
    leaves, treedef = jax.tree_util.tree_flatten(weights)
    num_leaves = len(leaves)
    keys = jax.random.split(rng_key, num_leaves)

    def apply_mask(w, k):
        mask = _make_dropout_mask(k, w.shape, dropout_rate)
        return w * mask

    new_leaves = [apply_mask(w, k) for w, k in zip(leaves, keys)]
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


def normalize_n_sigma_to_2pi(sigmas, x):
    # determined by preruns, If you add a dataset or change something major a better solution would be needed
    mean = 6
    standard_deviation = 3.5
    x_centered = x - mean

    # We want n standard deviations to equal 2π
    # So 1 standard deviation should equal 2π/sigma
    target_scale = (2 * jnp.pi) / sigmas
    x_normalized = x_centered * (target_scale / standard_deviation)
    return x_normalized
