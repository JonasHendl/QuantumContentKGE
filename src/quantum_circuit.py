from functools import partial
import logging
import jax
import jax.numpy as jnp
import pennylane as qml
from pennylane.measurements import ProbabilityMP
from pennylane import AmplitudeEmbedding, MottonenStatePreparation
from jax import vmap


def calc_prob_spo(probs):
    probabilities_zero_state = probs[:, 0]
    return 2 * probabilities_zero_state - jnp.ones(probabilities_zero_state.shape)


def strongly_entangling_block(features, weights, weights_wire_range):
    features = jax.nn.standardize(features)
    MottonenStatePreparation(features, wires=weights_wire_range)
    qml.StronglyEntanglingLayers(weights, wires=weights_wire_range)


def control(block, features, weights, wire_range, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, wire_range),
        control=ancilla_qubit,
        control_values=condition,
    )()


dev = qml.device("default.qubit", wires=[*range(0, 5 + 1)])


@qml.qnode(dev, interface="jax")
def circuit(inputs, weights, wire_range) -> ProbabilityMP:
    head, _, tail = inputs
    head_weights, tail_weights = weights
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    wire_range = wire_range

    qml.ctrl(
        partial(strongly_entangling_block, head, head_weights, wire_range),
        control=ancilla_qubit,
        control_values=True,
    )()
    # TODO check if I have to switch to false, true according to paper. What would the difference be???

    qml.ctrl(
        partial(strongly_entangling_block, tail, tail_weights, wire_range),
        control=ancilla_qubit,
        control_values=False,
    )()

    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


class QuantumSimulation:
    def __init__(self, target_dim_digital: int, n_layers: int = 2) -> None:
        self.N = int(jnp.log2(target_dim_digital))
        logging.info(f"number of qubits w/o qubit: {self.N}")
        self.weights_wire_range = [*range(1, self.N + 1)]

        shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=self.N)
        self.head_weights = jax.random.uniform(jax.random.PRNGKey(0), shape)
        self.tail_weights = jax.random.uniform(jax.random.PRNGKey(1), shape)

    def forward(self, features, weights):
        expanded_circuit = vmap(circuit, in_axes=(0, None, None))
        probs = expanded_circuit(features, weights, self.weights_wire_range)

        plot = False
        if plot:
            qml.draw(expanded_circuit)(features, weights)
            print(probs)
            print(weights[0])
            print("__________________________")

        prob_spo = calc_prob_spo(probs)
        return prob_spo

    def draw_circuit(self) -> None:
        jax.config.update("jax_enable_x64", True)
        expanded_circuit = vmap(circuit, in_axes=(0, None, None))
        inputs = (jax.random.uniform(jax.random.PRNGKey(2), (1, self.N ** 2)),) * 3
        fig, ax = qml.drawer.draw_mpl(
            expanded_circuit, style="pennylane", expansion_strategy="device", show_matrices=False
        )(inputs, self.get_weights(), self.weights_wire_range)
        fig.savefig("circuit.svg", dpi=600)

    def prediction(self, inputs, weights):
        return self.forward(inputs, weights)

    def get_weights(self):
        return self.head_weights, self.tail_weights

    def set_weights(self, weights):
        self.head_weights, self.tail_weights = weights
