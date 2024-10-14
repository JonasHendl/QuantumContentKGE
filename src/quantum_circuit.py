import logging
from functools import partial

import jax
import jax.numpy as jnp
import pennylane as qml
from jax import vmap
from pennylane import (  # Depending on which you use the plot looks different
    AmplitudeEmbedding,
    MottonenStatePreparation,
)
from pennylane.measurements import ProbabilityMP



def calc_prob_spo(probs):
    probabilities_zero_state = probs[:, 0]
    return 2 * probabilities_zero_state - jnp.ones(probabilities_zero_state.shape)


def strongly_entangling_block(features, weights, max_wire):
    features = jax.nn.standardize(features)
    MottonenStatePreparation(features, wires=range(1, max_wire + 1))
    qml.StronglyEntanglingLayers(weights, wires=range(1, max_wire + 1))


def control(block, features, weights, max_wire, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, max_wire),
        control=ancilla_qubit,
        control_values=condition,
    )()


dev = qml.device("default.qubit", wires=[*range(0, 7 + 1)])


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def additive_circuit(inputs, weights, max_wire, dropout=0.0 ) -> ProbabilityMP:
    #weights = _dropout(weights, rate=dropout)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    # TODO check if I have to switch to false, true according to paper. What would the difference be???
    subject_predicate = jnp.add(inputs[0], inputs[1])
    control(strongly_entangling_block, subject_predicate, weights[0], max_wire)
    control(
        strongly_entangling_block,
        inputs[-1],
        weights[-1],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])

@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def parallel_circuit(inputs, weights, max_wire, dropout=0.0 ) -> ProbabilityMP:
    weights = _dropout(weights, rate=dropout)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    subject_predicate = jnp.concat((inputs[1], inputs[0]))
    object_predicate = jnp.concat((inputs[1], inputs[2]))
    control(strongly_entangling_block, subject_predicate, weights[0], max_wire)
    control(
        strongly_entangling_block,
        object_predicate,
        weights[-1],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])

def _dropout(weights, rate=0.1):
    bernoulli_mean = 1 - rate
    mask = jax.random.bernoulli(jax.random.PRNGKey(0), p=bernoulli_mean, shape=weights[0].shape)
    return weights[0] * mask, weights[1] * mask

def forward(features, weights, max_wire, dropout):
    expanded_circuit = vmap(parallel_circuit, in_axes=(1, None, None, None))
    probs = expanded_circuit(features, weights, max_wire, dropout)
    prob_spo = calc_prob_spo(probs)
    return prob_spo


class QuantumSimulation:
    def __init__(self, target_dim_digital: int, n_layers: int = 6) -> None:
        parallel_circuit = True
        if parallel_circuit:
            target_dim_digital *= 2
        self.max_wire = int(jnp.round(jnp.log2(target_dim_digital)).astype(jnp.int32))


        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {target_dim_digital}"
        )

        shape = qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=self.max_wire
        )
        self.head_weights = jax.random.normal(jax.random.PRNGKey(0), shape)
        self.tail_weights = jax.random.normal(jax.random.PRNGKey(1), shape)

    def predict(self, inputs):
        return forward(inputs, self.get_weights(), self.max_wire, dropout=0.0)

    def get_weights(self):
        return self.head_weights, self.tail_weights

    def set_weights(self, weights):
        self.head_weights, self.tail_weights = weights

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
