"""
Pure JAX implementations of the 4 quantum circuits,
matching the PennyLane versions in src/quantum_models.py.

All circuits follow this pattern:
1. Initialize |0...0> state (max_wire+1 qubits: 1 ancilla + max_wire data)
2. Hadamard on ancilla (wire 0)
3. Controlled blocks: apply operations only when ancilla is |0> or |1>
4. Hadamard on ancilla
5. Measure probabilities on ancilla (wire 0)
"""
from functools import partial

import jax
import jax.numpy as jnp

from src.jax_quantum.gates import (
    hadamard,
    zero_state,
    amplitude_embedding,
    angle_embedding,
    measure_probs,
)
from src.jax_quantum.layers import strongly_entangling_layers, simplified_two_design
from src.jax_quantum.utils import quantum_circuit_dropout, normalize_n_sigma_to_2pi


# ---- Controlled block application ----

def _apply_controlled_block(state, block_fn, control_value, n_qubits):
    """Apply a block of operations controlled on the ancilla qubit (wire 0).

    When control_value=True (1): apply block to the |1> subspace of ancilla.
    When control_value=False (0): apply block to the |0> subspace of ancilla.

    The statevector is split into two halves:
    - First half (indices 0..2^(n-1)-1): ancilla = |0>
    - Second half (indices 2^(n-1)..2^n-1): ancilla = |1>

    We extract the relevant half, apply the block as if it were an (n-1)-qubit
    operation, then put it back.
    """
    half = 2 ** (n_qubits - 1)

    if control_value:
        # Apply to |1> subspace (second half)
        sub = state[half:]
        sub = block_fn(sub)
        state = state.at[half:].set(sub)
    else:
        # Apply to |0> subspace (first half)
        sub = state[:half]
        sub = block_fn(sub)
        state = state.at[:half].set(sub)

    return state


# ---- Block functions (operate on data qubits only, no ancilla) ----

def _strongly_entangling_block(sub_state, features, weights, max_wire):
    """AmplitudeEmbedding + StronglyEntanglingLayers on data qubits.

    Matches strongly_entangling_block() in quantum_models.py:
    - z-score normalize features
    - AmplitudeEmbedding into data qubits (with unit-norm normalization)
    - StronglyEntanglingLayers with given weights

    AmplitudeEmbedding inside a controlled block normalizes features to unit norm
    and preserves the subspace norm. This is equivalent to:
    sub_state = (features / ||features||) * ||sub_state||
    """
    n_data = max_wire
    features = (features - jnp.mean(features)) / jnp.std(features)

    # Amplitude embedding: normalize features and preserve sub-state norm
    sub_norm = jnp.linalg.norm(sub_state)
    features_c = features.astype(jnp.complex64)
    features_norm = jnp.linalg.norm(features_c)
    sub_state = features_c / features_norm * sub_norm

    # StronglyEntanglingLayers on data qubits (wires 0..n_data-1 in the sub-system)
    data_wires = list(range(n_data))
    sub_state = strongly_entangling_layers(sub_state, weights, data_wires, n_data)
    return sub_state


def _strongly_entangling_layers_only(sub_state, features, weights, max_wire):
    """StronglyEntanglingLayers only (no embedding).

    Matches strongly_entangling_layers() in quantum_models.py.
    The `features` argument is unused (kept for uniform function signature).
    """
    n_data = max_wire
    data_wires = list(range(n_data))
    sub_state = strongly_entangling_layers(sub_state, weights, data_wires, n_data)
    return sub_state


def _efficient_block(sub_state, features, weights, max_wire):
    """AngleEmbedding + SimplifiedTwoDesign on data qubits.

    Matches efficient_block() in quantum_models.py:
    - normalize features to 2pi range
    - AngleEmbedding (RX rotations)
    - SimplifiedTwoDesign
    """
    n_data = max_wire
    features = normalize_n_sigma_to_2pi(6, features)
    data_wires = list(range(n_data))
    sub_state = angle_embedding(sub_state, features, data_wires, n_data)
    sub_state = simplified_two_design(sub_state, weights[0], weights[1], data_wires, n_data)
    return sub_state


# ---- Circuit implementations ----

def _three_step_circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    """Three-step circuit: head (block), relation (layers only), tail (block, control=False).

    Matches three_step_circuit in quantum_models.py.
    """
    n_qubits = max_wire + 1  # +1 for ancilla
    weights = jnp.concatenate([weights[0], weights[1], weights[2]], axis=0)
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)

    state = zero_state(n_qubits)
    state = hadamard(state, 0, n_qubits)

    # Control=True (|1> subspace): strongly_entangling_block with inputs[0], weights[0:1]
    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_block(s, inputs[0], weights[0:1, ...], max_wire),
        control_value=True,
        n_qubits=n_qubits,
    )
    # Control=True: strongly_entangling_layers with inputs[0], weights[1:2]
    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_layers_only(s, inputs[0], weights[1:2, ...], max_wire),
        control_value=True,
        n_qubits=n_qubits,
    )
    # Control=False (|0> subspace): strongly_entangling_block with inputs[-1], weights[2:3]
    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_block(s, inputs[-1], weights[2:3, ...], max_wire),
        control_value=False,
        n_qubits=n_qubits,
    )

    state = hadamard(state, 0, n_qubits)
    return measure_probs(state, 0, n_qubits)


def _fqce_circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    """FQCE circuit: 3 blocks all using strongly_entangling_layers (no embedding).

    Matches fqce_circuit in quantum_models.py.
    """
    n_qubits = max_wire + 1
    weights = jnp.concatenate([weights[0], weights[1], weights[2]], axis=0)
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)

    state = zero_state(n_qubits)
    state = hadamard(state, 0, n_qubits)

    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_layers_only(s, inputs[0], weights[0:1, ...], max_wire),
        control_value=True,
        n_qubits=n_qubits,
    )
    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_layers_only(s, inputs[0], weights[1:2, ...], max_wire),
        control_value=True,
        n_qubits=n_qubits,
    )
    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_layers_only(s, inputs[-1], weights[2:3, ...], max_wire),
        control_value=False,
        n_qubits=n_qubits,
    )

    state = hadamard(state, 0, n_qubits)
    return measure_probs(state, 0, n_qubits)


def _circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    """Standard circuit: 2 blocks using strongly_entangling_block.

    Matches circuit in quantum_models.py.
    """
    n_qubits = max_wire + 1
    weights = jnp.concatenate([weights[0], weights[1]], axis=0)
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)

    state = zero_state(n_qubits)
    state = hadamard(state, 0, n_qubits)

    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_block(s, inputs[0], weights[0:1, ...], max_wire),
        control_value=True,
        n_qubits=n_qubits,
    )
    state = _apply_controlled_block(
        state,
        lambda s: _strongly_entangling_block(s, inputs[-1], weights[1:2, ...], max_wire),
        control_value=False,
        n_qubits=n_qubits,
    )

    state = hadamard(state, 0, n_qubits)
    return measure_probs(state, 0, n_qubits)


def _efficient_circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    """Efficient circuit: 2 blocks using efficient_block (AngleEmbedding + SimplifiedTwoDesign).

    Matches efficient_circuit in quantum_models.py.
    """
    n_qubits = max_wire + 1
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)

    state = zero_state(n_qubits)
    state = hadamard(state, 0, n_qubits)

    state = _apply_controlled_block(
        state,
        lambda s: _efficient_block(s, inputs[0], weights[0], max_wire),
        control_value=True,
        n_qubits=n_qubits,
    )
    state = _apply_controlled_block(
        state,
        lambda s: _efficient_block(s, inputs[-1], weights[1], max_wire),
        control_value=False,
        n_qubits=n_qubits,
    )

    state = hadamard(state, 0, n_qubits)
    return measure_probs(state, 0, n_qubits)


# ---- JIT-wrapped public API ----

@partial(jax.jit, static_argnames=["max_wire"])
def three_step_circuit(inputs, weights, max_wire, rng_keys, dropout=0.0):
    return _three_step_circuit_impl(inputs, weights, max_wire, rng_keys, dropout)


@partial(jax.jit, static_argnames=["max_wire"])
def fqce_circuit(inputs, weights, max_wire, rng_keys, dropout=0.0):
    return _fqce_circuit_impl(inputs, weights, max_wire, rng_keys, dropout)


@partial(jax.jit, static_argnames=["max_wire"])
def circuit(inputs, weights, max_wire, rng_keys, dropout=0.0):
    return _circuit_impl(inputs, weights, max_wire, rng_keys, dropout)


@partial(jax.jit, static_argnames=["max_wire"])
def efficient_circuit(inputs, weights, max_wire, rng_keys, dropout=0.0):
    return _efficient_circuit_impl(inputs, weights, max_wire, rng_keys, dropout)


circuit_fns = {
    "strongly_entangling": circuit,
    "efficient": efficient_circuit,
    "three_step": three_step_circuit,
    "fqce": fqce_circuit,
}
