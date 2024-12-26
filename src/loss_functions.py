import logging

import jax.numpy as jnp


def mean_squared_error(prediction, ground_truth):
    if None in prediction or None in ground_truth:
        logging.info(f"Input is None: prediction={prediction}, ground_truth={ground_truth}")
    return jnp.mean((prediction - ground_truth) ** (2 * 1))


def scale_for_bce_loss(prediction):
    return (prediction + 1) / 2


def binary_cross_entropy_loss(prediction, targets):
    prediction = scale_for_bce_loss(prediction)
    targets = scale_for_bce_loss(targets)
    eps = jnp.ones_like(prediction)*0.000001
    bce = targets * -jnp.log(jnp.maximum(eps, prediction)) + (1 - targets) * -jnp.log(jnp.maximum(eps, 1 - prediction))
    return jnp.mean(bce)
