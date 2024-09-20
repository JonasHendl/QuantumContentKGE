from functools import partial
import logging
import jax
import jax.numpy as jnp
import pennylane as qml
from pennylane.measurements import ProbabilityMP
from pennylane import AmplitudeEmbedding, MottonenStatePreparation #Depending on which you use the plot looks different
from jax import vmap


def calc_prob_spo(probs):
    probabilities_zero_state = probs[:, 0]
    return 2 * probabilities_zero_state - jnp.ones(probabilities_zero_state.shape)


def strongly_entangling_block(features, weights, wire_range):
    features = jax.nn.standardize(features)
    MottonenStatePreparation(features, wires=range(1, wire_range+1))
    qml.StronglyEntanglingLayers(weights, wires=range(1, wire_range+1))


def control(block, features, weights, wire_range, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, wire_range),
        control=ancilla_qubit,
        control_values=condition,
    )()


dev = qml.device("default.qubit", wires=[*range(0, 7 + 1)])


@partial(jax.jit, static_argnames=['max_wire'])
@qml.qnode(dev, interface="jax-jit")
def circuit(inputs, weights, max_wire) -> ProbabilityMP:
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

    # TODO check if I have to switch to false, true according to paper. What would the difference be???
    control(strongly_entangling_block, inputs[0], weights[0], max_wire)
    control(
        strongly_entangling_block,
        inputs[-1],
        weights[-1],
        condition=False,
        wire_range=max_wire,
    )

    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


def forward(features, weights, wire_range):
    expanded_circuit = vmap(circuit, in_axes=(1, None, None))
    probs = expanded_circuit(features, weights, wire_range)
    prob_spo = calc_prob_spo(probs)
    return prob_spo


class QuantumSimulation:
    def __init__(self, target_dim_digital: int, n_layers: int = 6) -> None:
        self.max_wire = int(jnp.round(jnp.log2(target_dim_digital)).astype(jnp.int32))
        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {target_dim_digital}"
        )

        shape = qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=self.max_wire
        )
        self.head_weights = jax.random.uniform(jax.random.PRNGKey(0), shape)
        self.tail_weights = jax.random.uniform(jax.random.PRNGKey(1), shape)
        self.wire_range =  jnp.arange(1, self.max_wire + 1)
        logging.info(f"max wire: {self.max_wire}")
        logging.info(f"wire range: {self.wire_range}")

    def prediction(self, inputs, weights):
        return forward(inputs, weights, self.wire_range)

    def get_weights(self):
        return self.head_weights, self.tail_weights

    def set_weights(self, weights):
        self.head_weights, self.tail_weights = weights

    '''def draw_circuit(self) -> None:
            jax.config.update("jax_enable_x64", True)
            expanded_circuit = vmap(circuit, in_axes=(1, None))
            inputs = (jax.random.uniform(jax.random.PRNGKey(2), (1, self.N**2)),) * 3
            fig, ax = qml.drawer.draw_mpl(
                expanded_circuit,
                style="pennylane",
                expansion_strategy="device",
                show_matrices=True,
            )(inputs, self.get_weights(), self.max_wire)
            fig.savefig("circuit.svg", dpi=600)'''