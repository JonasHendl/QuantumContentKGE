import logging
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
from jax import vmap
from jaxlib.xla_extension import ArrayImpl
from pennylane import AmplitudeEmbedding, MottonenStatePreparation, AmplitudeEmbedding
from pennylane.measurements import ProbabilityMP

from src.dataclasses import AggregationConfig
from src.utils import read_json


def additive_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.add(inputs[:, 0, :], inputs[:, 1, :])
    object_ = inputs[:, -1, :]
    return subject_predicate, object_


def no_aggregation(inputs, config: AggregationConfig = None):
    return inputs[:, 0, :], inputs[:, 2, :]


def stacking_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 0, :]), axis=1)
    object_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 2, :]), axis=1)
    return subject_predicate, object_predicate


def scaled_additive_aggregation(inputs, config: AggregationConfig):
    scaled_input_0 = config.percentage_subject_predicate * inputs[:, 0, :]
    scaled_input_1 = (1 - config.percentage_subject_predicate) * inputs[:, 1, :]
    subject_predicate = jnp.add(scaled_input_0, scaled_input_1)
    object_ = inputs[:, -1, :]
    return subject_predicate, object_


aggregation_fns = {
    "stacking_quantum": stacking_aggregation,
    "additive_quantum": additive_aggregation,
    "nlm_join_quantum": no_aggregation,
    "scaled_additive_quantum": scaled_additive_aggregation,
}


def calc_prob_spo(probs):
    return 2 * probs[:, 0] - 1


def strongly_entangling_block(features, weights, max_wire):
    features = (features - jnp.mean(features)) / jnp.std(features)
    AmplitudeEmbedding(features, wires=range(1, max_wire + 1))
    qml.StronglyEntanglingLayers(weights, wires=range(1, max_wire + 1))


def control(block, features, weights, max_wire, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, max_wire),
        control=ancilla_qubit,
        control_values=condition,
    )()


dev = qml.device("default.qubit.jax", wires=[*range(0, 9)])


def _dropout(weights, rate, rng_key):
    bernoulli_mean = 1.0 - rate
    mask = jax.random.bernoulli(rng_key, p=bernoulli_mean, shape=weights.shape)
    return weights * mask / bernoulli_mean


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def circuit(inputs, weights, max_wire, rng_key, dropout=0.0) -> ProbabilityMP:

    weights = _dropout(weights, dropout, rng_key)

    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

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


def _get_embeddings_rel(inputs, map_fn):
    vmap_over_batch = jax.vmap(map_fn, in_axes=0)
    return vmap_over_batch(inputs)


def _get_embeddings_ent(inputs, map_fn):
    vmap_over_n = jax.vmap(map_fn, in_axes=0)
    vmap_over_batch = jax.vmap(vmap_over_n, in_axes=0)
    return vmap_over_batch(inputs)


def _map_id_to_embedding(input_id, sorted_ids, sorted_embeddings):
    idx = jnp.searchsorted(sorted_ids, input_id, side="left")
    idx = jnp.where(idx < len(sorted_ids), idx, len(sorted_ids) - 1)
    matched_id = sorted_ids[idx]
    embedding = jnp.where(
        matched_id == input_id,
        sorted_embeddings[idx],
        jnp.zeros_like(sorted_embeddings[0]),
    )
    return embedding


def _sort_embeddings(id_to_embedding):
    ids = jnp.array([int(k) for k in id_to_embedding.keys()])
    embeddings = jnp.array(list(id_to_embedding.values()))
    sorted_indices = jnp.argsort(ids)
    return ids[sorted_indices], embeddings[sorted_indices]


def batched_dot_product(subject_pred, object_):
    # Element-wise multiplication and sum over the 'values' axis
    return jnp.sum(subject_pred * object_, axis=1)


class QuantumSimulation:

    def __init__(
        self, config, target_dim_digital: int, look_up_file: dict[str, str]
    ) -> None:
        self.model = config.model
        self.id_to_entity = read_json(look_up_file["entity"])
        self.id_to_relation = read_json(look_up_file["relation"])
        self.id_baseline = config.base_line == "id_baseline"
        self.cosine_base_line = config.base_line == "cosine_base_line"

        self.aggregation_fn = aggregation_fns.get(self.model, no_aggregation)
        self.aggregation_config = AggregationConfig(
            percentage_subject_predicate=config.percentage_subject_predicate
        )
        self.max_wire = int(jnp.round(jnp.log2(target_dim_digital)).astype(jnp.int32))

        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {target_dim_digital}"
        )
        self.weights = self._initialize_weights(config)

        self.sorted_ids, self.sorted_embeddings = _sort_embeddings(self.id_to_entity)
        self.sorted_relation_ids, self.sorted_relation_embeddings = _sort_embeddings(
            self.id_to_relation
        )

        self.map_entity_id_to_embedding = partial(
            _map_id_to_embedding,
            sorted_ids=self.sorted_ids,
            sorted_embeddings=self.sorted_embeddings,
        )
        self.map_relation_id_to_embedding = partial(
            _map_id_to_embedding,
            sorted_ids=self.sorted_relation_ids,
            sorted_embeddings=self.sorted_relation_embeddings,
        )

    def _initialize_weights(self, config):
        if config.weights_path is not None:
            return jnp.load(config.weights_path)
        n_layers = config.strongly_entangling_layers
        shape = qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=self.max_wire
        )
        head_weights = jax.random.normal(jax.random.PRNGKey(0), shape)
        if config.init_weights_equally:
            tail_weights = head_weights
        else:
            tail_weights = jax.random.normal(jax.random.PRNGKey(1), shape)
        return jnp.concatenate((head_weights, tail_weights))

    def ids_to_embeddings(self, inputs):
        inputs_embeddings = _get_embeddings_ent(
            inputs[:, [0, 2]], self.map_entity_id_to_embedding
        )
        relation_embeddings = _get_embeddings_rel(
            inputs[:, 1], self.map_relation_id_to_embedding
        )

        inputs_embeddings = jnp.concatenate(
            (
                inputs_embeddings[:, :1, :],
                relation_embeddings[:, None, :],
                inputs_embeddings[:, 1:, :],
            ),
            axis=1,
        )
        return inputs_embeddings

    def ids_to_expaned_ids(self, inputs):
        vector_length = self.max_wire
        """ does not make sense with MottonenStatePreparation because it expects a real valued vector.
        With just an ID we only have a single natural number, not a vector.
        """

    def forward(
        self, inputs: ArrayImpl, weights, dropout=0.0, rng_keys=jax.random.PRNGKey(0)
    ) -> ArrayImpl:
        """Inputs shape batch_size, 3"""
        if self.id_baseline:
            inputs = self.ids_to_expaned_ids(inputs)

        else:
            inputs = self.ids_to_embeddings(inputs)

        subject_predicate, object_ = self.aggregation_fn(
            inputs, config=self.aggregation_config
        )

        aggregated_inputs = jnp.stack((subject_predicate, object_), axis=1)
        # aggregated_inputs shape batch_size, 2, target_dim_digital
        if self.cosine_base_line:
            return batched_dot_product(
                aggregated_inputs[:, 0, :], aggregated_inputs[:, 1, :]
            )

        dropout_keys = jax.random.split(rng_keys, inputs.shape[0])
        expanded_circuit = vmap(circuit, in_axes=(0, None, None, 0, None))
        probs = expanded_circuit(
            aggregated_inputs, weights, self.max_wire, dropout_keys, dropout
        )  # if some dim suddenly is not right check here: in_axes=(0, None, None, 0, None))
        return calc_prob_spo(probs)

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
