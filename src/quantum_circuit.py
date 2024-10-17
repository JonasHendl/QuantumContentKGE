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
from src.dataclasses import AggregationConfig


def additive_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.add(inputs[0], inputs[1])
    object_ = inputs[-1]
    return subject_predicate, object_


def no_aggregation(inputs, config: AggregationConfig = None):
    return inputs[0], inputs[2]


def stacking_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.concatenate((inputs[1], inputs[0]))
    object_predicate = jnp.concatenate((inputs[1], inputs[2]))
    return subject_predicate, object_predicate


def scaled_additive_aggregation(inputs, config: AggregationConfig):
    scaled_input_0 = config.percentage_subject_predicate * inputs[0]
    scaled_input_1 = (1 - config.percentage_subject_predicate) * inputs[1]
    subject_predicate = jnp.add(scaled_input_0, scaled_input_1)
    object_ = inputs[-1]
    return subject_predicate, object_


aggregation_fns = {
    "stacking_quantum": stacking_aggregation,
    "additive_quantum": additive_aggregation,
    "nlm_join_quantum": no_aggregation,
    "scaled_additive_quantum": scaled_additive_aggregation,
}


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


dev = qml.device("default.qubit", wires=[*range(0, 8 + 1)])


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def circuit(inputs, weights, max_wire, dropout=0.0) -> ProbabilityMP:
    weights = _dropout(weights, rate=dropout)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    # TODO check if I have to switch to false, true according to paper. What would the difference be???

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


def _dropout(weights, rate=0.1):
    bernoulli_mean = 1 - rate
    mask = jax.random.bernoulli(
        jax.random.PRNGKey(0), p=bernoulli_mean, shape=weights.shape
    )
    return weights * mask


class QuantumSimulation:
    def __init__(self, config, target_dim_digital: int) -> None:
        self.model = config.model

        self.aggregation_fn = aggregation_fns[self.model]
        self.aggregation_config = AggregationConfig(
            percentage_subject_predicate=config.percentage_subject_predicate
        )
        self.max_wire = int(jnp.round(jnp.log2(target_dim_digital)).astype(jnp.int32))

        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {target_dim_digital}"
        )
        if config.weights_path is not None:
            self.weights = jnp.load(config.weights_path)
        else:
            n_layers = config.strongly_entangling_layers
            shape = qml.StronglyEntanglingLayers.shape(
                n_layers=n_layers, n_wires=self.max_wire
            )
            head_weights = jax.random.normal(jax.random.PRNGKey(0), shape)
            if config.init_weights_equally:
                tail_weights = head_weights
            else:
                tail_weights = jax.random.normal(jax.random.PRNGKey(1), shape)
            self.weights = jnp.concatenate((head_weights, tail_weights))

    def forward(self, inputs, weights, dropout=0.0):
        aggregated_inputs = self.aggregation_fn(inputs, config=self.aggregation_config)
        expanded_circuit = vmap(circuit, in_axes=(0, None, None, None))
        probs = expanded_circuit(aggregated_inputs, weights, self.max_wire, dropout)
        prob_spo = calc_prob_spo(probs)
        return prob_spo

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
