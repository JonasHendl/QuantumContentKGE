import logging

import numpy as np
from tqdm import tqdm

class InvalidScoreError(Exception):
    """Custom exception raised when the score is None or NaN."""
    pass

def aggregate_metrics(ranks):
    metrics = {
        "MR": calc_mean_rank(ranks),
        "MRR": mean_reciprocal_rank(ranks),
        "Hits@1": hits_at_k(ranks, 1),
        "Hits@3": hits_at_k(ranks, 3),
        "Hits@10": hits_at_k(ranks, 10),
    }
    return metrics


def calc_mean_rank(ranks):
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


def create_evaluation_triples(triple, all_entities, mode=("head", "tail")):
    # For h, r, e  or e, r, t create a triple
    evaluation_triples = []
    head, relation, tail = triple
    for entity in all_entities:
        if "head" in mode:
            evaluation_triples.append((entity, relation, tail))
        if "tail" in mode:
            evaluation_triples.append((head, relation, entity))
    return evaluation_triples


def evaluate_model(model, triples, batch_size):
    scores = []
    for i in range(0, len(triples), batch_size):
        batch = triples[i : i + batch_size]
        batch = np.array(batch)
        batch_scores = model.forward(batch, model.weights)
        scores.extend(batch_scores)
    return scores


def sample_for_fast_evaluation(array, n_triples=None) -> tuple:
    if n_triples is None or array.shape[0] < n_triples:
        return array, np.array([])

    rng = np.random.default_rng(seed=2704)
    sampled_indices = rng.choice(array.shape[0], size=n_triples, replace=False)

    all_indices = np.arange(array.shape[0])
    remaining_indices = np.setdiff1d(all_indices, sampled_indices)

    return array[sampled_indices], array[remaining_indices]

def pessimistic_rank(score: float, evaluation_triples_scores: list[float], adjust_for_1_indexing = 1):
    return (
            np.sum(float(score) <= np.array(evaluation_triples_scores))
            + adjust_for_1_indexing
    )  # pessimistic rank
def optimistic_rank(score: float, evaluation_triples_scores: list[float], adjust_for_1_indexing = 1):
    return (
            np.sum(float(score) < np.array(evaluation_triples_scores))
            + adjust_for_1_indexing)

def realistic_rank(optimistic_rank, pessimistic_rank):
    # optimistic rank
    # following pykeen: https://pykeen.readthedocs.io/en/stable/tutorial/understanding_evaluation.html
    # score = 0.5; evaluation_triples_scores = [0.2, 0.5, 0.5, 0.8]
    # [0.2, 0.5, 0.5, 0.8] -> [False, True, True, True] -> [0, 1, 1, 1] -> sum = 3
    # optimistic rank -> 2, pessimistic rank -> 4
    return (optimistic_rank + pessimistic_rank) / 2

def realistic_rank_triple(model, true_triple_to_eval, all_unique_entities, all_known_triples, n_evaluation_entities, batch_size):
    adjust_for_1_indexing = 1
    '''logging.info(f"scoring true input: {np.expand_dims(true_triple_to_eval, axis=0)}")
    score = model.forward(
        np.expand_dims(true_triple_to_eval, axis=0),
        model.weights,
    )[0]
    logging.info(f"score: {score}")'''

    evaluation_entities, _ = sample_for_fast_evaluation(
        all_unique_entities, n_evaluation_entities
    )
    evaluation_triples = create_evaluation_triples(
        true_triple_to_eval, evaluation_entities
    )

    evaluation_triples = filter_known_triples(
        evaluation_triples, all_known_triples
    )  # To calculate the filtered score

    #add true triple to evaluation triples
    evaluation_triples = np.concatenate([np.expand_dims(true_triple_to_eval, axis=0), evaluation_triples])
    evaluation_triples_scores = evaluate_model(
        model, evaluation_triples, batch_size
    )
    score = evaluation_triples_scores[0]
    # print("score", score)
    # print("evaluation_triples_scores", evaluation_triples_scores)

    if score is None or np.isnan(score):
        raise InvalidScoreError("Score is None or NaN")

    #logging.info(f"score: {score}")
    evaluation_triples_scores = evaluation_triples_scores[1:]
    #logging.info(f"evaluation_triples_scores: {evaluation_triples_scores}")

    optimistic_rank_ = optimistic_rank(score, evaluation_triples_scores, adjust_for_1_indexing)
    pessimistic_rank_ = pessimistic_rank(score, evaluation_triples_scores, adjust_for_1_indexing)
    realistic_rank_ = realistic_rank(optimistic_rank_, pessimistic_rank_)
    return realistic_rank_

def rank_eval_pipeline(
    model,
    kg,
    n_triples: int = 100,
    n_evaluation_entities: int = 100,
    batch_size: int = 10000,
):
    logging.info("Executing ranked based evaluation pipeline. Caution: This is slow.")

    valid_dataset = kg.validation.mapped_triples
    known_dataset = np.concatenate(
        [kg.training.mapped_triples, kg.validation.mapped_triples]
    )

    all_unique_entities = np.unique(
        np.concatenate([known_dataset[:, 0], known_dataset[:, 2]])
    )
    all_known_triples = set([tuple(triple) for triple in known_dataset])

    true_triples_to_evaluate = np.unique(valid_dataset, axis=0)
    stop_study = False
    ranks = []
    n_triples_n_times = 0
    _mean_rank = 1
    while n_triples is not None and _mean_rank == 1 and true_triples_to_evaluate.shape[0]>=n_triples:
        sampled_true_triples_to_evaluate, true_triples_to_evaluate = sample_for_fast_evaluation(
            true_triples_to_evaluate, n_triples
        )
        for true_triple_to_eval in sampled_true_triples_to_evaluate:
            realistic_rank = realistic_rank_triple(
                model,
                true_triple_to_eval,
                all_unique_entities,
                all_known_triples,
                n_evaluation_entities,
                batch_size,
            )
            ranks.append(realistic_rank)
        _mean_rank = calc_mean_rank(ranks)
        n_triples_n_times += 1
        logging.info(f"Mean Rank: {_mean_rank} for {n_triples_n_times} sampled")
        stop_study = true_triples_to_evaluate.shape[0]<=n_triples
        logging.info(f"shape_of_true_triples_to_evaluate {true_triples_to_evaluate.shape}")
        logging.info(f"Stop study: {stop_study}, Remaining triples: {true_triples_to_evaluate.shape[0]}, N triples: {n_triples}")

    metrics = aggregate_metrics(ranks)
    return metrics, n_triples_n_times, stop_study

def rank_test_pipeline(
    model,
    kg,
    n_triples: int = 100,
    n_evaluation_entities: int|None = None,
    batch_size: int = 10000,
):
    logging.info("Executing ranked based evaluation pipeline. Caution: This is slow.")


    test_dataset = kg.testing.mapped_triples
    known_dataset = np.concatenate(
        [
            kg.training.mapped_triples,
            kg.validation.mapped_triples,
            kg.testing.mapped_triples,
        ]
    )

    all_unique_entities = np.unique(
        np.concatenate([known_dataset[:, 0], known_dataset[:, 2]])
    )
    all_known_triples = set([tuple(triple) for triple in known_dataset])

    true_triples_to_evaluate = np.unique(test_dataset, axis=0)

    true_triples_to_evaluate, _ = sample_for_fast_evaluation(
        true_triples_to_evaluate, n_triples
    )
    ranks = []
    for true_triple_to_eval in tqdm(
        true_triples_to_evaluate, desc="Evaluating triples"
    ):
            realistic_rank = realistic_rank_triple(
                model,
                true_triple_to_eval,
                all_unique_entities,
                all_known_triples,
                n_evaluation_entities,
                batch_size,
            )
            ranks.append(realistic_rank)

    metrics = aggregate_metrics(ranks)
    return metrics
