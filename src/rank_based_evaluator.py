import logging
from typing import List, Tuple

import numpy as np

from src.quantum_training import CustomTripleDataset, NumpyLoader


def aggregate_metrics(ranks):
    metrics = {
        "MR": mean_rank(ranks),
        "MRR": mean_reciprocal_rank(ranks),
        "Hits@1": hits_at_k(ranks, 1),
        "Hits@3": hits_at_k(ranks, 3),
        "Hits@10": hits_at_k(ranks, 10),
    }
    return metrics


def mean_rank(ranks):
    return np.mean(ranks)


def mean_reciprocal_rank(ranks):
    return np.mean(1.0 / np.array(ranks))


def hits_at_k(ranks, k):
    return np.mean(np.array(ranks) <= k)


def get_all_scores(model, triples):
    scores = []
    for triple in triples:
        scores.append(model.predict(triple))
    return scores


def filter_known_triples(triples, known_triples):
    filtered_triples = []
    for triple in triples:
        if tuple(triple) not in known_triples:
            filtered_triples.append(triple)
    return filtered_triples


def init_dataset(path):
    return CustomTripleDataset(data_path=path)


def init_dataloader(dataset, batch_size):
    return NumpyLoader(dataset, batch_size=batch_size)


def create_evaluation_triples(triple, all_entities, mode=("head", "tail")):
    # For h, r, e  or e, r, t create a triple
    evaluation_triples = []
    head, relation, tail = triple
    for entity in all_entities:
        entity = tuple(entity)
        if "head" in mode:
            evaluation_triples.append((entity, relation, tail))
        if "tail" in mode:
            evaluation_triples.append((head, relation, entity))
    return evaluation_triples


def evaluate_model(model, triples, batch_size=128):
    scores = []
    for i in range(0, len(triples), batch_size):
        batch = triples[i : i + batch_size]
        batch = np.array(batch).reshape(3, -1, len(batch[0][0]))
        batch_scores = model.forward(batch, model.weights)
        scores.extend(batch_scores)
    return scores


def get_unique_entities_and_triples(paths, embedding_length) -> Tuple[np.ndarray, set]:
    all_entities = np.empty(shape=(0, embedding_length))
    all_known_triples = set()
    for path in paths:
        dataset = init_dataset(path)
        other_entities = dataset.get_all_entities()
        all_entities = np.vstack([all_entities, other_entities])
        all_known_triples = all_known_triples.union(set(dataset.get_known_triples()))

    return all_entities, all_known_triples


def rank_eval_pipeline(model, eval_path: str, paths: List[str]):
    logging.info("Executing ranked based evaluation pipeline. Caution: This is slow.")
    adjust_for_1_indexing = 1
    eval_dataset = init_dataset(eval_path)
    paths = [eval_path] + paths

    all_unique_entities, all_known_triples = get_unique_entities_and_triples(
        paths, embedding_length=eval_dataset.embedding_length
    )

    true_triples_to_evaluate = eval_dataset.get_known_triples()

    existing_triples_percentage = 1
    true_triples_to_evaluate = set(
        list(true_triples_to_evaluate)[
            : int(len(true_triples_to_evaluate) * existing_triples_percentage)
        ]
    )
    ranks = []
    for true_triple_to_eval in true_triples_to_evaluate:

        score = model.forward(
            np.expand_dims(true_triple_to_eval, axis=1), model.weights
        )[0]
        evaluation_triples = create_evaluation_triples(
            true_triple_to_eval, all_unique_entities
        )
        evaluation_triples_percentage = 1
        evaluation_triples = evaluation_triples[
            : int(len(evaluation_triples) * evaluation_triples_percentage)
        ]
        evaluation_triples = filter_known_triples(
            evaluation_triples, all_known_triples
        )  # To calculate the filtered score
        evaluation_triples_scores = evaluate_model(model, evaluation_triples)
        pessimistic_rank = (
            np.sum(float(score) <= np.array(evaluation_triples_scores))
            + adjust_for_1_indexing
        )  # pessimistic rank
        optimistic_rank = (
            np.sum(float(score) < np.array(evaluation_triples_scores))
            + adjust_for_1_indexing
        )  # optimistic rank
        # following pykeen: https://pykeen.readthedocs.io/en/stable/tutorial/understanding_evaluation.html
        # score = 0.5; evaluation_triples_scores = [0.2, 0.5, 0.5, 0.8]
        # [0.2, 0.5, 0.5, 0.8] -> [False, True, True, True] -> [0, 1, 1, 1] -> sum = 3
        # optimistic rank -> 2, pessimistic rank -> 4
        realistic_rank = int((pessimistic_rank + optimistic_rank) / 2)
        ranks.append(realistic_rank)

    metrics = aggregate_metrics(ranks)
    return metrics
