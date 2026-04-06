"""
Pure JAX implementations of PennyLane layer templates.

Matches PennyLane 0.39.0 behavior for:
- StronglyEntanglingLayers (Rot gates + CNOT chain with shifting ranges)
- SimplifiedTwoDesign (RY gates + CZ entanglers in alternating pairs)
"""
import jax.numpy as jnp

from src.jax_quantum.gates import rot, ry, apply_cnot, apply_cz


def _compute_ranges(n_layers, n_wires):
    """Compute the CNOT range pattern for StronglyEntanglingLayers.

    PennyLane uses ranges = (1, 2, 3, ..., n_wires-1, 1, 2, ...) cycling.
    For layer i, the range is (i % (n_wires - 1)) + 1.
    """
    if n_wires <= 1:
        return tuple(0 for _ in range(n_layers))
    return tuple((i % (n_wires - 1)) + 1 for i in range(n_layers))


def strongly_entangling_layers(state, weights, wires, n_qubits):
    """Apply StronglyEntanglingLayers matching PennyLane's decomposition.

    Args:
        state: (2^n_qubits,) statevector
        weights: (n_layers, n_wires, 3) array of rotation angles
        wires: list of wire indices to act on
        n_qubits: total number of qubits in the system

    Decomposition per layer:
        1. Rot(phi, theta, omega) on each wire (= RZ @ RY @ RZ)
        2. CNOT chain: CNOT(wire[i], wire[(i + range) % n_wires]) for each i

    The range shifts per layer: range = (layer_idx % (n_wires - 1)) + 1
    """
    n_layers = weights.shape[0]
    n_wires = len(wires)
    ranges = _compute_ranges(n_layers, n_wires)

    for layer_idx in range(n_layers):
        # Rot gates on each wire
        for i, wire in enumerate(wires):
            phi = weights[layer_idx, i, 0]
            theta = weights[layer_idx, i, 1]
            omega = weights[layer_idx, i, 2]
            state = rot(state, phi, theta, omega, wire, n_qubits)

        # CNOT chain with range
        r = ranges[layer_idx]
        for i in range(n_wires):
            control_wire = wires[i]
            target_wire = wires[(i + r) % n_wires]
            state = apply_cnot(state, control_wire, target_wire, n_qubits)

    return state


def simplified_two_design(state, initial_layer_weights, weights, wires, n_qubits):
    """Apply SimplifiedTwoDesign matching PennyLane's decomposition.

    Args:
        state: (2^n_qubits,) statevector
        initial_layer_weights: (n_wires,) array of RY angles for initial layer
        weights: (n_layers, n_wires-1, 2) array of RY angles for entangling layers
        wires: list of wire indices
        n_qubits: total number of qubits

    Decomposition:
        1. Initial layer: RY(initial_layer_weights[i]) on each wire
        2. For each layer:
            a. CZ + RY on even pairs: (wire[0],wire[1]), (wire[2],wire[3]), ...
            b. CZ + RY on odd pairs: (wire[1],wire[2]), (wire[3],wire[4]), ...
    """
    n_wires = len(wires)
    n_layers = weights.shape[0]

    # Initial RY layer
    for i, wire in enumerate(wires):
        state = ry(state, initial_layer_weights[i], wire, n_qubits)

    for layer_idx in range(n_layers):
        pair_idx = 0
        # Even pairs: (0,1), (2,3), ...
        for i in range(0, n_wires - 1, 2):
            state = apply_cz(state, wires[i], wires[i + 1], n_qubits)
            state = ry(state, weights[layer_idx, pair_idx, 0], wires[i], n_qubits)
            state = ry(state, weights[layer_idx, pair_idx, 1], wires[i + 1], n_qubits)
            pair_idx += 1

        # Odd pairs: (1,2), (3,4), ...
        for i in range(1, n_wires - 1, 2):
            state = apply_cz(state, wires[i], wires[i + 1], n_qubits)
            state = ry(state, weights[layer_idx, pair_idx, 0], wires[i], n_qubits)
            state = ry(state, weights[layer_idx, pair_idx, 1], wires[i + 1], n_qubits)
            pair_idx += 1

    return state
