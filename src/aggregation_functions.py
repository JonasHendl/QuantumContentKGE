from functools import partial

import jax
import jax.numpy as jnp
from jaxlib.xla_extension import ArrayImpl

from src.dataclasses import AggregationConfig


@jax.jit
def additive_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.add(inputs[:, 0, :], inputs[:, 1, :])
    object_ = inputs[:, -1, :]
    return subject_predicate, object_


@jax.jit
def no_aggregation(inputs, config: AggregationConfig = None):
    return inputs[:, 0, :], inputs[:, 2, :]


@jax.jit
def stacking_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 0, :]), axis=1)
    object_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 2, :]), axis=1)
    return subject_predicate, object_predicate


@partial(jax.jit, static_argnames=["config"])
def scaled_additive_aggregation(inputs, config: AggregationConfig):
    scaled_input_0 = config.percentage_subject_predicate * inputs[:, 0, :]
    scaled_input_1 = (1 - config.percentage_subject_predicate) * inputs[:, 1, :]
    subject_predicate = jnp.add(scaled_input_0, scaled_input_1)
    object_ = inputs[:, -1, :]
    return subject_predicate, object_


@jax.jit
def predicate_entity_attention_aggregation_with_residual_connection(
    inputs, config: AggregationConfig
):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    # Compute attention scores for subject-predicate and object-predicate
    # Scale by sqrt of embedding dimension for stable gradients
    scale_factor = jnp.sqrt(predicate.shape[-1])
    subject_pred_attention = jax.nn.softmax(
        jnp.dot(subject, predicate.T) / scale_factor
    )
    object_pred_attention = jax.nn.softmax(jnp.dot(object_, predicate.T) / scale_factor)

    # Aggregate with attention and add residual connections
    subject_predicate = subject_pred_attention @ predicate + subject
    object_predicate = object_pred_attention @ predicate + object_

    return subject_predicate, object_predicate


@jax.jit
def predicate_entity_attention_aggregation(inputs, config: AggregationConfig):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    # Compute attention scores for subject-predicate and object-predicate
    # Scale by sqrt of embedding dimension for stable gradients
    scale_factor = jnp.sqrt(predicate.shape[-1])
    subject_pred_attention = jax.nn.softmax(
        jnp.dot(subject, predicate.T) / scale_factor
    )
    object_pred_attention = jax.nn.softmax(jnp.dot(object_, predicate.T) / scale_factor)

    # Aggregate with attention and add residual connections
    subject_predicate = subject_pred_attention @ subject
    object_predicate = object_pred_attention @ object_

    return subject_predicate, object_predicate


@jax.jit
def entity_predicate_attention_aggregation(inputs, config: AggregationConfig):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    # Compute attention scores for subject-predicate and object-predicate
    # Scale by sqrt of embedding dimension for stable gradients
    scale_factor = jnp.sqrt(predicate.shape[-1])
    subject_pred_attention = jax.nn.softmax(
        jnp.dot(subject, predicate.T) / scale_factor
    )
    object_pred_attention = jax.nn.softmax(jnp.dot(object_, predicate.T) / scale_factor)

    # Aggregate with attention and add residual connections
    subject_predicate = subject_pred_attention @ predicate
    object_predicate = object_pred_attention @ predicate

    return subject_predicate, object_predicate


def _multi_head_aggregation(inputs, config: AggregationConfig):
    """Multi-head attention version of the aggregation

    Args:
        inputs: Shape (batch_size, 3, embedding_dim)
        num_heads: Number of attention heads

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    batch_size = inputs.shape[0]
    embedding_dim = inputs.shape[-1]
    head_dim = embedding_dim // config.num_heads

    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    # Reshape inputs for multi-head attention
    def reshape_for_heads(x):
        # Reshape to (batch_size, num_heads, head_dim)
        return x.reshape(batch_size, config.num_heads, head_dim)

    subject_heads = reshape_for_heads(subject)
    predicate_heads = reshape_for_heads(predicate)
    object_heads = reshape_for_heads(object_)

    # Compute and apply attention for each head
    scale_factor = jnp.sqrt(head_dim)
    subject_attention = jax.nn.softmax(
        jnp.einsum("bhd,bhd->bh", subject_heads, predicate_heads) / scale_factor
    )
    object_attention = jax.nn.softmax(
        jnp.einsum("bhd,bhd->bh", object_heads, predicate_heads) / scale_factor
    )

    # Combine heads and add residual connections
    subject_predicate = (
        jnp.einsum("bh,bhd->bd", subject_attention, predicate_heads) + subject
    )
    object_predicate = (
        jnp.einsum("bh,bhd->bd", object_attention, predicate_heads) + object_
    )

    # Layer normalization
    subject_predicate = (
        subject_predicate - jnp.mean(subject_predicate, axis=-1, keepdims=True)
    ) / (jnp.std(subject_predicate, axis=-1, keepdims=True) + 1e-6)
    object_predicate = (
        object_predicate - jnp.mean(object_predicate, axis=-1, keepdims=True)
    ) / (jnp.std(object_predicate, axis=-1, keepdims=True) + 1e-6)

    return subject_predicate, object_predicate


aggregation_fns = {
    "stacking_quantum": stacking_aggregation,
    "additive_quantum": additive_aggregation,
    "nlm_join_quantum": no_aggregation,
    "scaled_additive_quantum": scaled_additive_aggregation,
    "predicate_entity_attention_with_residual": predicate_entity_attention_aggregation_with_residual_connection,
    "predicate_entity_attention": predicate_entity_attention_aggregation,
    "entity_predicate_attention": entity_predicate_attention_aggregation,
}
