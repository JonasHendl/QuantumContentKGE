"""
Pure JAX statevector quantum gate primitives.

All gates operate on a statevector of shape (2^n,) where n is the number of qubits.
Single-qubit gates use the tensor reshape trick for efficient application to arbitrary wires.
"""
import jax
import jax.numpy as jnp


# ---- Gate matrices ----

def hadamard_matrix():
    """2x2 Hadamard gate matrix."""
    return jnp.array([[1, 1], [1, -1]], dtype=jnp.complex64) / jnp.sqrt(2.0)


def rx_matrix(theta):
    """2x2 RX rotation matrix."""
    c = jnp.cos(theta / 2).astype(jnp.complex64)
    ms = -1j * jnp.sin(theta / 2).astype(jnp.complex64)
    return jnp.array([[c, ms], [ms, c]], dtype=jnp.complex64)


def ry_matrix(theta):
    """2x2 RY rotation matrix."""
    c = jnp.cos(theta / 2).astype(jnp.complex64)
    s = jnp.sin(theta / 2).astype(jnp.complex64)
    return jnp.array([[c, -s], [s, c]], dtype=jnp.complex64)


def rz_matrix(theta):
    """2x2 RZ rotation matrix."""
    e_neg = jnp.exp(-1j * theta / 2)
    e_pos = jnp.exp(1j * theta / 2)
    zero = jnp.zeros_like(e_neg)
    return jnp.array(
        [[e_neg, zero], [zero, e_pos]],
        dtype=jnp.complex64,
    )


# ---- Single-qubit gate application ----

def apply_single_qubit_gate(state, gate, wire, n_qubits):
    """Apply a 2x2 gate to a specific wire of an n-qubit statevector.

    Uses the tensor reshape trick: reshape (2^n,) -> (2,2,...,2),
    contract the gate along the target wire axis, reshape back.
    """
    # Reshape to (2, 2, ..., 2) with n_qubits axes
    state = state.reshape((2,) * n_qubits)
    # Contract: sum over the wire-th axis with the gate
    # einsum approach: move target axis to front, apply gate, move back
    state = jnp.moveaxis(state, wire, 0)
    shape = state.shape
    state = state.reshape(2, -1)
    state = gate @ state
    state = state.reshape(shape)
    state = jnp.moveaxis(state, 0, wire)
    return state.reshape(-1)


# ---- Convenience single-qubit gate functions ----

def hadamard(state, wire, n_qubits):
    return apply_single_qubit_gate(state, hadamard_matrix(), wire, n_qubits)


def rx(state, theta, wire, n_qubits):
    return apply_single_qubit_gate(state, rx_matrix(theta), wire, n_qubits)


def ry(state, theta, wire, n_qubits):
    return apply_single_qubit_gate(state, ry_matrix(theta), wire, n_qubits)


def rz(state, theta, wire, n_qubits):
    return apply_single_qubit_gate(state, rz_matrix(theta), wire, n_qubits)


def rot(state, phi, theta, omega, wire, n_qubits):
    """Apply Rot(phi, theta, omega) = RZ(omega) @ RY(theta) @ RZ(phi).

    PennyLane convention: applies RZ(phi) first, then RY(theta), then RZ(omega).
    """
    state = rz(state, phi, wire, n_qubits)
    state = ry(state, theta, wire, n_qubits)
    state = rz(state, omega, wire, n_qubits)
    return state


# ---- Two-qubit gate application ----

def apply_cnot(state, control, target, n_qubits):
    """Apply CNOT gate: flip target qubit when control qubit is |1>.

    Uses the tensor reshape trick with conditional flipping.
    """
    state = state.reshape((2,) * n_qubits)
    # Extract the two subspaces based on control qubit
    # When control=|0>, state is unchanged; when control=|1>, apply X to target
    idx_0 = [slice(None)] * n_qubits
    idx_1 = [slice(None)] * n_qubits
    idx_0[control] = 0
    idx_1[control] = 1

    # For the |1> subspace of control, swap target qubit amplitudes
    sub1 = state[tuple(idx_1)]
    # Flip target axis in sub1
    sub1 = jnp.flip(sub1, axis=target if target < control else target - 1)

    state = state.at[tuple(idx_1)].set(sub1)
    return state.reshape(-1)


def apply_cz(state, control, target, n_qubits):
    """Apply CZ gate: phase flip when both qubits are |1>.

    CZ = diag(1, 1, 1, -1) in the {control, target} subspace.
    """
    state = state.reshape((2,) * n_qubits)
    # When both control and target are |1>, multiply by -1
    idx = [slice(None)] * n_qubits
    idx[control] = 1
    idx[target] = 1
    state = state.at[tuple(idx)].multiply(-1)
    return state.reshape(-1)


# ---- State preparation ----

def zero_state(n_qubits):
    """Create |0...0> state."""
    state = jnp.zeros(2**n_qubits, dtype=jnp.complex64)
    state = state.at[0].set(1.0)
    return state


def amplitude_embedding(state, features, wires, n_qubits):
    """Set amplitudes of specified wires to feature values.

    In PennyLane's jax-jit mode, AmplitudeEmbedding sets amplitudes directly
    without normalization validation. The ancilla (wire 0) remains in |0>.

    This sets the state such that the subsystem on `wires` has amplitudes
    proportional to `features`, while the ancilla is in |0>.

    For a system where wire 0 is ancilla and wires 1..max_wire are data qubits,
    the state |0>_ancilla x |features>_data is achieved by placing the features
    in the first half of the statevector (ancilla=0 subspace).
    """
    n_data = len(wires)
    dim_data = 2**n_data
    features = features.astype(jnp.complex64)

    # Full statevector: ancilla is wire 0.
    # Indices where ancilla=0 are the first 2^(n-1) entries.
    # Within that subspace, the data qubits map directly to the index.
    new_state = jnp.zeros(2**n_qubits, dtype=jnp.complex64)
    new_state = new_state.at[:dim_data].set(features)
    return new_state


def angle_embedding(state, features, wires, n_qubits):
    """Apply RX rotation with each feature value on the corresponding wire.

    Matches PennyLane's AngleEmbedding (default rotation='X').
    """
    for i, wire in enumerate(wires):
        state = rx(state, features[i], wire, n_qubits)
    return state


# ---- Measurement ----

def measure_probs(state, wire, n_qubits):
    """Measure probability of |0> and |1> on a single wire.

    Returns array of shape (2,): [P(|0>), P(|1>)].
    """
    probs_all = jnp.abs(state) ** 2
    probs_all = probs_all.reshape((2,) * n_qubits)
    # Sum over all axes except the target wire
    axes_to_sum = tuple(i for i in range(n_qubits) if i != wire)
    probs_wire = probs_all.sum(axis=axes_to_sum)
    return probs_wire.real
