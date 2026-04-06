import logging
from functools import partial

import jax
import jax.numpy as jnp
from jax import vmap
from jax import Array as ArrayImpl
from src.aggregation_functions import aggregation_fns, no_aggregation
from src.dataclasses import TrainingConfig, create_aggregation_config
from src.init_quantum_weights import identity_initialize_weights, initialization_fns
from src.model_utils import _map_id_to_embedding, _sort_embeddings, ids_to_embeddings
from src.utils import read_json
from src.quantum_models import circuit_fns

def determine_weights(input_ids: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
    """
    input_ids: jnp.array of shape (batch_size,) with integer IDs
    weights: jnp.array of shape (num_ids, D) containing weight vectors
    returns: jnp.array of shape (batch_size, D)
    """
    return weights[input_ids.astype(jnp.int32)]

def determine_inputs_to_weights(
    inputs: jnp.ndarray,
    all_weights: list[jnp.ndarray, jnp.ndarray, jnp.ndarray]
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    inputs: shape (3, batch_size)
    all_weights: list of 3 weight arrays [head_weights, relation_weights, tail_weights]
    returns: tuple of three arrays (head_weights, relation_weights, tail_weights)
    """
    inputs_head = inputs[:, 0]
    inputs_relation = inputs[:, 1]
    inputs_tail = inputs[:, 2]
    head_weights = determine_weights(inputs_head, all_weights[0])
    relation_weights = determine_weights(inputs_relation, all_weights[1])
    tail_weights = determine_weights(inputs_tail, all_weights[2])

    return head_weights, relation_weights, tail_weights

def dict_to_array(weight_dict):
    """
    Convert a dictionary of weights to a single array, handling missing indices.
    Assumes indices start at 0 and go up to max_id.
    """
    max_id = max(weight_dict.keys())
    vector_shape = weight_dict.get(0).shape # Get size of weight vectors
    #jax.debug.print("max_id {id}, vector_size {size}", id=max_id, size=vector_shape)
    # Initialize weights array with zeros
    weights = jnp.zeros((max_id + 1,) + vector_shape)
   # jax.debug.print("weights {w}", w=weights)

    # Fill in the known weights
    for idx, weight in weight_dict.items():
        weights = weights.at[idx].set(jnp.array(weight))

    return weights


def calc_prob_spo(probs):
    return 2 * probs[:, 0] - 1


@jax.jit
def batched_dot_product(subject_pred, object_):
    # Element-wise multiplication and sum over the 'values' axis
    return jnp.sum(subject_pred * object_, axis=1)


class QuantumSimulation:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.id_to_entity = jax.device_put(read_json(config.look_up_file["entity"]))
        self.id_to_relation = jax.device_put(read_json(config.look_up_file["relation"]))
        # self.id_baseline = config.base_line == "id_baseline"
        self.cosine_base_line = config.base_line == "cosine_base_line"

        self.aggregation_fn = aggregation_fns.get(config.aggregation_fn, no_aggregation)
        self.aggregation_config = create_aggregation_config(config)
        self.circuit = circuit_fns.get(config.circuit_type)
        self.max_wire = config.number_qubits
        initialization_fn = initialization_fns.get(
            config.init_strategy, identity_initialize_weights
        )
        if config.circuit_type in ["three_step", "fqce"] :
            logging.info("three step circuit weights initialization")
            head_weights = {}
            for id in self.id_to_entity.keys():
                id = int(id)
                head_weights[id] = initialization_fn(
                    config, self.max_wire, key=id, init_type=config.init_distribution
                )
            relation_weights = {}
            for id in self.id_to_relation.keys():
                id = int(id)
                relation_weights[id] = initialization_fn(
                    config, self.max_wire, key=int(id), init_type=config.init_distribution
                )
            tail_weights = {}
            for id in self.id_to_entity.keys():
                id = int(id)
                tail_weights[id] = initialization_fn(
                    config, self.max_wire, key=int(id), init_type=config.init_distribution
                )
            # logging.info(f"shape of head_weights: {head_weights[0].shape}")
            head_weights = dict_to_array(head_weights)
            relation_weights = dict_to_array(relation_weights)
            tail_weights = dict_to_array(tail_weights)

            self.weights = [head_weights, relation_weights, tail_weights]
        else:
            self.weights = self.initialize_head_tail_weights(
                lambda *args, **kwargs: initialization_fn(
                    *args, **kwargs, init_type=config.init_distribution
                )
            )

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
        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {config.number_qubits}"
        )
        self.aggregated_inputs = None

    @property
    def serialized_weights(self):
        return [[array.tolist() for array in pair] for pair in self.weights]

    def initialize_head_tail_weights(self, init_func) -> ArrayImpl:
        weights = init_func(self.config, self.max_wire, key=0)
        if self.config.init_weights_equally:
            tail_weights = head_weights = weights
        else:
            head_weights = weights
            tail_weights = init_func(self.config, self.max_wire, key=1)
        return [head_weights, tail_weights]

    def forward(
        self,
        inputs: ArrayImpl,
        weights,
        dropout=0.0,
        rng_keys=None,
    ) -> ArrayImpl:
        """Inputs shape batch_size, 3"""
        if rng_keys is None:
            rng_keys = jax.random.PRNGKey(0)
        # logging.info(f"inputs shape: {inputs.shape}")
        if self.aggregation_fn == no_aggregation:
            # print("No aggregation")
            weights = determine_inputs_to_weights(inputs, weights)
            # jax.debug.print("weights shape {w}", w=weights[0].shape)
            # inputs shape
            # jax.debug.print("inputs shape {i}", i=inputs.shape)
        inputs = ids_to_embeddings(
            inputs, self.map_entity_id_to_embedding, self.map_relation_id_to_embedding
        )
        aggregated_inputs = self.aggregation_fn(
            inputs, config=self.aggregation_config
        )
        # logging.info(subject_predicate)

        # aggregated_inputs shape batch_size, 2, number_qubits
        '''if self.aggregated_inputs is None:
            self.aggregated_inputs = aggregated_inputs
        else:
            self.aggregated_inputs = jnp.concatenate(
                (self.aggregated_inputs, aggregated_inputs), axis=0
            )'''
        if self.cosine_base_line:
            return batched_dot_product(
                aggregated_inputs[:, 0, :], aggregated_inputs[:, 1, :]
            )
        dropout_keys = jax.random.split(rng_keys, inputs.shape[0])
        if self.aggregation_fn == no_aggregation:
            expanded_circuit = vmap(self.circuit, in_axes=(0, 0, None, 0, None))
        else:
            expanded_circuit = vmap(self.circuit, in_axes=(0, None, None, 0, None))
        probs = expanded_circuit(
            aggregated_inputs, weights, self.max_wire, dropout_keys, dropout #change the index from 1 to -1 in the functions
        )  # if some dim suddenly is not right check here: in_axes=(0, None, None, 0, None))
        probs = jnp.squeeze(probs)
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
