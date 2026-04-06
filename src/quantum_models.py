import logging
from functools import partial
import jax
import jax.numpy as jnp
from pennylane import AmplitudeEmbedding, AngleEmbedding
from pennylane.measurements import ProbabilityMP
import pennylane as qml


from src.jax_quantum.utils import quantum_circuit_dropout, normalize_n_sigma_to_2pi  # noqa: E402, F811


def strongly_entangling_block(features, weights, max_wire):
    features = (features - jnp.mean(features)) / jnp.std(features)
    AmplitudeEmbedding(features, wires=range(1, max_wire + 1))
    qml.StronglyEntanglingLayers(weights, wires=range(1, max_wire + 1))

def strongly_entangling_layers(features, weights, max_wire):
    qml.StronglyEntanglingLayers(weights, wires=range(1, max_wire + 1))

def efficient_block(features, weights, max_wire):
    features = normalize_n_sigma_to_2pi(6, features)
    AngleEmbedding(features, wires=range(1, max_wire + 1))
    qml.SimplifiedTwoDesign(weights[0], weights[1], wires=range(1, max_wire + 1))


def control(block, features, weights, max_wire, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, max_wire),
        control=ancilla_qubit,
        control_values=condition,
    )()


_device_cache = {}

def _get_device(n_wires):
    """Get or create a cached PennyLane device with the given number of wires."""
    if n_wires not in _device_cache:
        _device_cache[n_wires] = qml.device("default.qubit", wires=list(range(n_wires)))
    return _device_cache[n_wires]


def _dropout(weights, dropout_rate, rng_keys):
    bernoulli_mean = 1.0 - dropout_rate
    dropout_layers = []
    for layer in weights:
        dropout_sublayer = []
        for sublayer in layer:
            rng_keys, rng_keys = jax.random.split(rng_keys)
            mask = jax.random.bernoulli(
                rng_keys, p=bernoulli_mean, shape=sublayer.shape
            )
            sublayer_weights = sublayer * mask
            dropout_sublayer.append(sublayer_weights)
        dropout_layers.append(dropout_sublayer)
    return dropout_layers


# --- Circuit implementations (pure quantum operations) ---

def _three_step_circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    weights = jnp.concatenate([weights[0], weights[1], weights[2]], axis=0)
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    control(strongly_entangling_block, inputs[0], weights[0:1, ...], max_wire)
    control(strongly_entangling_layers, inputs[0], weights[1:2, ...], max_wire)
    control(
        strongly_entangling_block,
        inputs[-1],
        weights[2:3, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])

def _fqce_circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    weights = jnp.concatenate([weights[0], weights[1], weights[2]], axis=0)
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    control(strongly_entangling_layers, inputs[0], weights[0:1, ...], max_wire)
    control(strongly_entangling_layers, inputs[0], weights[1:2, ...], max_wire)
    control(
        strongly_entangling_layers,
        inputs[-1],
        weights[2:3, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])

def _circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    weights = jnp.concatenate([weights[0], weights[1]], axis=0)
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    control(strongly_entangling_block, inputs[0], weights[0:1, ...], max_wire)
    control(
        strongly_entangling_block,
        inputs[-1],
        weights[1:2, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])

def _efficient_circuit_impl(inputs, weights, max_wire, rng_keys, dropout=0.0):
    weights = quantum_circuit_dropout(weights, dropout, rng_keys)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    control(efficient_block, inputs[0], weights[0], max_wire)
    control(
        efficient_block,
        inputs[-1],
        weights[1],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


# --- Cached QNode builders (dynamic device + checkpoint + jit) ---

_qnode_cache = {}

def _build_qnode(impl_fn, max_wire, cache_key):
    """Build a JIT-compiled, checkpointed QNode for the given wire count."""
    if cache_key not in _qnode_cache:
        n_wires = max_wire + 1  # +1 for ancilla qubit
        dev = _get_device(n_wires)
        qnode = qml.qnode(dev, interface="jax-jit", diff_method="backprop")(impl_fn)
        # static_argnums=2 -> max_wire (index 2) must be concrete during checkpoint tracing
        _qnode_cache[cache_key] = jax.jit(
            jax.checkpoint(qnode, static_argnums=(2,)),
            static_argnames=["max_wire"],
        )
    return _qnode_cache[cache_key]

def three_step_circuit(inputs, weights, max_wire, rng_keys, dropout=0.0) -> ProbabilityMP:
    fn = _build_qnode(_three_step_circuit_impl, max_wire, ("three_step", max_wire))
    return fn(inputs, weights, max_wire, rng_keys, dropout)

def fqce_circuit(inputs, weights, max_wire, rng_keys, dropout=0.0) -> ProbabilityMP:
    fn = _build_qnode(_fqce_circuit_impl, max_wire, ("fqce", max_wire))
    return fn(inputs, weights, max_wire, rng_keys, dropout)

def circuit(inputs, weights, max_wire, rng_keys, dropout=0.0) -> ProbabilityMP:
    fn = _build_qnode(_circuit_impl, max_wire, ("circuit", max_wire))
    return fn(inputs, weights, max_wire, rng_keys, dropout)

def efficient_circuit(inputs, weights, max_wire, rng_keys, dropout=0.0) -> ProbabilityMP:
    fn = _build_qnode(_efficient_circuit_impl, max_wire, ("efficient", max_wire))
    return fn(inputs, weights, max_wire, rng_keys, dropout)


from src.jax_quantum.circuits import circuit_fns  # noqa: E402


def linear(x):
    return x


def exponential(x):
    return 2**x


digital_dim_for_qubit = {
    "strongly_entangling": exponential,
    "efficient": linear,
}
