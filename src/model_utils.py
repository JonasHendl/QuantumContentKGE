import jax
import jax.numpy as jnp


def ids_to_embeddings(inputs, map_entity_id_to_embedding, map_relation_id_to_embedding):
    inputs_embeddings = _get_embeddings_ent(
        inputs[:, [0, 2]], map_entity_id_to_embedding
    )
    relation_embeddings = _get_embeddings_rel(
        inputs[:, 1], map_relation_id_to_embedding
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
