from functools import partial
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
from sympy.physics.vector.printing import params

from src.aggregation_functions import aggregation_fns, no_aggregation
from src.dataclasses import create_aggregation_config
from src.model_utils import _map_id_to_embedding, _sort_embeddings, ids_to_embeddings
from src.utils import read_json, determine_target_dim


class BatchNormParams(NamedTuple):
    """Parameters for batch normalization layer."""

    scale: jnp.ndarray
    bias: jnp.ndarray
    mean: jnp.ndarray
    var: jnp.ndarray


class LayerParams(NamedTuple):
    """Parameters for a layer including weights, biases, and batch norm."""

    weights: jnp.ndarray
    bias: jnp.ndarray
    batch_norm: BatchNormParams


def create_mlp(layer_sizes: Sequence[int], activation=jax.nn.relu):
    """Creates an MLP model with batch normalization and dropout."""

    def init_layer(key, input_dim, output_dim):
        k1, k2 = jax.random.split(key, 2)
        weight_scale = 1.0 / jnp.sqrt(input_dim)

        weights = jax.random.normal(k1, (input_dim, output_dim)) * weight_scale
        biases = jax.random.normal(k2, (output_dim,)) * weight_scale

        bn_scale = jnp.ones(output_dim)
        bn_bias = jnp.zeros(output_dim)
        bn_mean = jnp.zeros(output_dim)
        bn_var = jnp.ones(output_dim)

        batch_norm = BatchNormParams(
            scale=bn_scale, bias=bn_bias, mean=bn_mean, var=bn_var
        )

        return LayerParams(weights=weights, bias=biases, batch_norm=batch_norm)

    def init_params(key, input_dim):
        keys = jax.random.split(key, len(layer_sizes))
        dims = [input_dim] + layer_sizes
        return [init_layer(k, d1, d2) for k, d1, d2 in zip(keys, dims[:-1], dims[1:])]

    def batch_norm(x, params: BatchNormParams, is_training: bool):
        def training_branch(_):
            batch_mean = jnp.mean(x, axis=0)
            batch_var = jnp.var(x, axis=0)
            momentum = 0.9
            new_mean = momentum * params.mean + (1 - momentum) * batch_mean
            new_var = momentum * params.var + (1 - momentum) * batch_var
            return (
                batch_mean,
                batch_var,
                BatchNormParams(
                    scale=params.scale, bias=params.bias, mean=new_mean, var=new_var
                ),
            )

        def inference_branch(_):
            return params.mean, params.var, params

        mean, var, updated_params = jax.lax.cond(
            is_training, training_branch, inference_branch, operand=None
        )

        x_normalized = (x - mean) / jnp.sqrt(var + 1e-5)
        return params.scale * x_normalized + params.bias, updated_params

    def apply_dropout(x, dropout_rate, rng_key, is_active):
        def do_dropout(_):
            keep_rate = 1.0 - dropout_rate
            mask = jax.random.bernoulli(rng_key, p=keep_rate, shape=x.shape)
            return jnp.where(mask, x / keep_rate, 0.0)

        def skip_dropout(_):
            return x

        return jax.lax.cond(is_active, do_dropout, skip_dropout, operand=None)

    @partial(jax.jit, static_argnums=(2, 3))
    def forward(
        params, x, is_training: bool = True, dropout_rate: float = 0.0, rng_keys=None
    ):
        updated_params = []

        if rng_keys is None:
            rng_keys = [None] * len(params)

        for idx, (layer_params, layer_rng_key) in enumerate(zip(params, rng_keys)):
            is_last = idx == len(params) - 1

            x = x @ layer_params.weights + layer_params.bias

            if not is_last:
                x, updated_bn_params = batch_norm(
                    x, layer_params.batch_norm, is_training
                )
                x = activation(x)

                dropout_active = jnp.logical_and(is_training, dropout_rate > 0.0)
                if layer_rng_key is not None:
                    x = apply_dropout(x, dropout_rate, layer_rng_key, dropout_active)
            else:
                x = jnp.tanh(x)
                updated_bn_params = layer_params.batch_norm

            updated_params.append(
                LayerParams(
                    weights=layer_params.weights,
                    bias=layer_params.bias,
                    batch_norm=updated_bn_params,
                )
            )

        return x, updated_params

    return init_params, forward


def neural_baseline_forward(
    inputs,
    weights,
    map_entity_id_to_embedding,
    map_relation_id_to_embedding,
    aggregation_fn,
    aggregation_config,
    forward_fn,
    is_training: bool = True,
    dropout_rate: float = 0.0,
    rng_keys=None,
):
    """
    JIT-compatible forward pass for the NeuralBaseline model.
    """
    inputs_embeddings = ids_to_embeddings(
        inputs, map_entity_id_to_embedding, map_relation_id_to_embedding
    )

    subject_predicate, object_ = aggregation_fn(
        inputs_embeddings, config=aggregation_config
    )

    nn_inputs = jnp.concatenate([subject_predicate, object_], axis=1)

    outputs, _ = forward_fn(
        weights,
        nn_inputs,
        is_training=is_training,
        dropout_rate=dropout_rate,
        rng_keys=rng_keys,
    )

    return outputs.squeeze(-1)

def new_neural_baseline_forward(
    inputs,
    weights,
    map_entity_id_to_embedding,
    map_relation_id_to_embedding,
    aggregation_fn,
    aggregation_config,
    forward_fn,
    is_training: bool = True,
    dropout_rate: float = 0.0,
    rng_keys=None,
):
    """
    JIT-compatible forward pass for the NeuralBaseline model.
    """
    inputs_embeddings = ids_to_embeddings(
        inputs, map_entity_id_to_embedding, map_relation_id_to_embedding
    )

    subject, predicate, object_ = aggregation_fn(
        inputs_embeddings, config=aggregation_config
    )

    nn_inputs = jnp.concatenate([subject, predicate, object_], axis=1)

    outputs, _ = forward_fn(
        weights,
        nn_inputs,
        is_training=is_training,
        dropout_rate=dropout_rate,
        rng_keys=rng_keys,
    )

    return outputs.squeeze(-1)

_compiled_neural_baseline_forward = jax.jit(
    neural_baseline_forward, static_argnums=(2, 3, 4, 5, 6, 7, 8)
)

_compiled_new_neural_baseline_forward = jax.jit(
    new_neural_baseline_forward, static_argnums=(2, 3, 4, 5, 6, 7, 8)
)

class NeuralBaseline:
    def __init__(self, config) -> None:
        self.config = config
        self._aggregation_fn = config.aggregation_fn
        self.id_to_entity = jax.device_put(read_json(config.look_up_file["entity"]))
        self.id_to_relation = jax.device_put(read_json(config.look_up_file["relation"]))

        self.aggregation_fn = aggregation_fns.get(self._aggregation_fn, no_aggregation)
        self.aggregation_config = create_aggregation_config(config)

        single_input_vector = determine_target_dim(config, config.number_qubits)
        if self._aggregation_fn == "stacking_quantum":
            single_neural_input = single_input_vector * 2
        else:
            single_neural_input = single_input_vector
        self.input_dim = single_neural_input * 2 # *2 because we concatenate the two inputs
        self.hidden_sizes = [64, 32, 16, 1]
        self.init_params, self.forward_fn = create_mlp(self.hidden_sizes)

        key = jax.random.PRNGKey(0)
        self._params = self.init_params(key, self.input_dim)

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

        self._compiled_forward_fn = jax.jit(
            neural_baseline_forward, static_argnums=(2, 3, 4, 5, 6, 7)
        )

    @property
    def weights(self):
        """Expose parameters as weights for compatibility with training code."""
        return self._params

    @property
    def serialized_weights(self):
        """Serialize weights for storage."""
        return jax.tree_map(lambda x: x.tolist(), self._params)

    @weights.setter
    def weights(self, new_weights):
        """Update parameters when weights are set."""
        self._params = new_weights

    def set_serialized_weights(self, serialized_weights):
        restored_weights = []
        for layer in serialized_weights:
            batch_norm = BatchNormParams(
                scale=jnp.array(layer[2][0]),
                bias=jnp.array(layer[2][1]),
                mean=jnp.array(layer[2][2]),
                var=jnp.array(layer[2][3]),
            )
            layer_object = LayerParams(
                weights=jnp.array(layer[0]),
                bias=jnp.array(layer[1]),
                batch_norm=batch_norm,
            )
            restored_weights.append(layer_object)
        #    new_mean = momentum * params.mean + (1 - momentum) * batch_mean
        # TypeError: can't multiply sequence by non-int of type 'float'
        self._params = restored_weights

    def forward(
        self,
        inputs,
        weights,
        dropout: float = 0.0,
        is_training: bool = True,
        rng_keys=None,
    ) -> jnp.ndarray:
        """
        Forward pass with both dropout and training flags for compatibility.
        """
        if rng_keys is not None and (dropout > 0.0 and is_training):
            dropout_keys = jax.random.split(rng_keys, len(self.hidden_sizes))
        else:
            dropout_keys = [None] * len(self.hidden_sizes)

        return self._compiled_forward_fn(
            inputs,
            weights,
            self.map_entity_id_to_embedding,
            self.map_relation_id_to_embedding,
            self.aggregation_fn,
            self.aggregation_config,
            self.forward_fn,
            is_training,
            dropout_rate=dropout,
            rng_keys=dropout_keys,
        )

class NewNeuralBaseline:
    def __init__(self, config) -> None:
        self.config = config
        self._aggregation_fn = config.aggregation_fn
        self.id_to_entity = jax.device_put(read_json(config.look_up_file["entity"]))
        self.id_to_relation = jax.device_put(read_json(config.look_up_file["relation"]))

        self.aggregation_fn = aggregation_fns.get(self._aggregation_fn, no_aggregation)
        self.aggregation_config = create_aggregation_config(config)

        single_input_vector = determine_target_dim(config, config.number_qubits)
        if self._aggregation_fn == "stacking_quantum":
            single_neural_input = single_input_vector * 2
        else:
            single_neural_input = single_input_vector
        self.input_dim = single_neural_input * 3 # *we take al three inputs
        self.hidden_sizes = [256, 126, 64, 32, 16, 1]
        self.init_params, self.forward_fn = create_mlp(self.hidden_sizes)

        key = jax.random.PRNGKey(0)
        self._params = self.init_params(key, self.input_dim)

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

        self._compiled_forward_fn = jax.jit(
            new_neural_baseline_forward, static_argnums=(2, 3, 4, 5, 6, 7)
        )

    @property
    def weights(self):
        """Expose parameters as weights for compatibility with training code."""
        return self._params

    @property
    def serialized_weights(self):
        """Serialize weights for storage."""
        return jax.tree_map(lambda x: x.tolist(), self._params)

    @weights.setter
    def weights(self, new_weights):
        """Update parameters when weights are set."""
        self._params = new_weights

    def set_serialized_weights(self, serialized_weights):
        restored_weights = []
        for layer in serialized_weights:
            batch_norm = BatchNormParams(
                scale=jnp.array(layer[2][0]),
                bias=jnp.array(layer[2][1]),
                mean=jnp.array(layer[2][2]),
                var=jnp.array(layer[2][3]),
            )
            layer_object = LayerParams(
                weights=jnp.array(layer[0]),
                bias=jnp.array(layer[1]),
                batch_norm=batch_norm,
            )
            restored_weights.append(layer_object)
        #    new_mean = momentum * params.mean + (1 - momentum) * batch_mean
        # TypeError: can't multiply sequence by non-int of type 'float'
        self._params = restored_weights

    def forward(
        self,
        inputs,
        weights,
        dropout: float = 0.0,
        is_training: bool = True,
        rng_keys=None,
    ) -> jnp.ndarray:
        """
        Forward pass with both dropout and training flags for compatibility.
        """
        if rng_keys is not None and (dropout > 0.0 and is_training):
            dropout_keys = jax.random.split(rng_keys, len(self.hidden_sizes))
        else:
            dropout_keys = [None] * len(self.hidden_sizes)

        return self._compiled_forward_fn(
            inputs,
            weights,
            self.map_entity_id_to_embedding,
            self.map_relation_id_to_embedding,
            self.aggregation_fn,
            self.aggregation_config,
            self.forward_fn,
            is_training,
            dropout_rate=dropout,
            rng_keys=dropout_keys,
        )