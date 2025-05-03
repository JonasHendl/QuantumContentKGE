import logging
from functools import partial

import jax
import jax.numpy as jnp

from src.dataclasses import AggregationConfig


@jax.jit
def additive_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.add(inputs[:, 0, :], inputs[:, 1, :])
    object_ = inputs[:, -1, :]
    return jnp.stack((subject_predicate, object_), axis=1)


@jax.jit
def no_aggregation(inputs, config: AggregationConfig = None):
    return jnp.stack((inputs[:, 0, :], inputs[:, 2, :]), axis=1)

@jax.jit
def entire_triple(inputs, config: AggregationConfig = None):
    return jnp.stack(( inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]), axis=1)

@jax.jit
def stacking_aggregation(inputs, config: AggregationConfig = None):
    subject_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 0, :]), axis=1)
    object_predicate = jnp.concatenate((inputs[:, 1, :], inputs[:, 2, :]), axis=1)
    return  jnp.stack((subject_predicate, object_predicate), axis=1)


@partial(jax.jit, static_argnames=["config"])
def scaled_additive_aggregation(inputs, config: AggregationConfig):
    scaled_input_0 = config.percentage_subject_predicate * inputs[:, 0, :]
    scaled_input_1 = (1 - config.percentage_subject_predicate) * inputs[:, 1, :]
    subject_predicate = jnp.add(scaled_input_0, scaled_input_1)
    object_ = inputs[:, -1, :]
    return  jnp.stack((subject_predicate, object_), axis=1)



def predicate_entity_attention_aggregation(inputs, config: {}):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    scale_factor = jnp.sqrt(predicate.shape[-1])
    subject_pred_attention = jax.nn.softmax(
        jnp.dot(subject, predicate.T) / scale_factor
    )
    object_pred_attention = jax.nn.softmax(jnp.dot(object_, predicate.T) / scale_factor)

    subject_predicate = subject_pred_attention @ subject
    object_predicate = object_pred_attention @ object_

    return  jnp.stack((subject_predicate, object_predicate), axis=1)



def entity_predicate_attention_aggregation(inputs, config: {}):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    scale_factor = jnp.sqrt(predicate.shape[-1])
    subject_pred_attention = jax.nn.softmax(
        jnp.dot(subject, predicate.T).T / scale_factor
    )
    dot_prod_subject_pred = jnp.dot(subject, predicate.T)
    jax.debug.print("dot_prod_subject_pred value: {x} ", x=dot_prod_subject_pred)
    jax.debug.print("subject_pred_attention value: {x} ", x=subject_pred_attention)
    jax.debug.print("subject: {x} ", x=subject)
    jax.debug.print("object: {x} ", x=object_)
    object_pred_dot = jnp.dot(object_, predicate.T)
    object_pred_attention = jax.nn.softmax(object_pred_dot / scale_factor)
    subject_predicate = subject_pred_attention @ predicate
    object_predicate = object_pred_attention @ predicate
    logging.info(f"subject_predicate: {subject_predicate.shape}")
    logging.info(f"object_predicate: {object_predicate.shape}")
    #jax.debug.print(f"subject predicate{subject_predicate}")
    jax.debug.print("subject_predicate value: {x} ", x=subject_predicate)
    #logging.info(np.array(subject_predicate))
    return  jnp.stack((subject_predicate, object_predicate), axis=1)

@jax.jit
def true_entity_predicate_attention_aggregation(inputs, config: {} = None):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]

    subject_pred_attention = jax.nn.softmax(jnp.multiply(subject, predicate))
    object_pred_attention = jax.nn.softmax(jnp.multiply(object_, predicate))

    subject_predicate = jnp.multiply(subject_pred_attention, predicate)
    object_predicate = jnp.multiply(object_pred_attention, predicate)

    return  jnp.stack((subject_predicate, object_predicate), axis=1)

@jax.jit
def distmult_aggregation(inputs, config: {} = None):
    """Enhanced aggregation strategy with bidirectional attention mechanism

    Args:
        inputs: Shape (batch_size, 3, embedding_dim) where the three elements are
               subject, predicate, and object embeddings respectively

    Returns:
        Tuple of (subject_predicate, object_predicate) aggregated representations
    """
    subject, predicate, object_ = inputs[:, 0, :], inputs[:, 1, :], inputs[:, 2, :]
    subject_predicate = jnp.multiply(subject, predicate)

    return  jnp.stack((subject_predicate, object_), axis=1)


aggregation_fns = {
    "stacking_quantum": stacking_aggregation,
    "additive_quantum": additive_aggregation,
    "nlm_join_quantum": no_aggregation,
    "scaled_additive_quantum": scaled_additive_aggregation,
    "predicate_entity_attention": predicate_entity_attention_aggregation,
    "entity_predicate_attention": entity_predicate_attention_aggregation,
    "distmult": distmult_aggregation,
    "true_entity_predicate_attention": true_entity_predicate_attention_aggregation,
    "entire_triple": entire_triple,
}
