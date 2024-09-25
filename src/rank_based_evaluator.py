from typing import List

import numpy as np
from autoray import shape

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
        if triple not in known_triples:
            filtered_triples.append(triple)
    return filtered_triples


def init_dataset(path):
    return CustomTripleDataset(data_path=path)

def init_dataloader(dataset, batch_size):
    return NumpyLoader(dataset, batch_size=batch_size)

def create_evaluation_triples(triple, all_entities, mode="head"):
    # For every h, r, e create a triple
    evaluation_triples = []
    head, relation, tail = triple
    for entity in all_entities:
        if mode == "head":
            evaluation_triples.append((entity, relation, tail))
        else:
            evaluation_triples.append((head, relation, entity))
    return evaluation_triples


def evaluate_model(model, triples, batch_size=16):
    scores = []
    for i in range(0, len(triples), batch_size):
        batch = triples[i:i + batch_size]
        batch = np.array(batch).reshape(3, -1, batch[0][0].shape[-1])
        batch_scores = model.predict(batch)
        scores.extend(batch_scores)
    return scores


def rank_eval_pipeline(model, eval_path: str, paths: List[str], mode="head"):
    all_known_triples = set()

    eval_dataset = init_dataset(eval_path)
    all_entities = np.empty(shape=(0, 8))
    eval_triples = eval_dataset.get_known_triples()


    paths = [eval_path] + paths
    for path in paths:
        dataset = init_dataset(path)
        all_known_triples = all_known_triples.union(set(dataset.get_known_triples()))
        other_entities = dataset.get_all_entities()
        all_entities = np.vstack([all_entities, other_entities])

    ranks = []
    for triple in eval_triples:
        score = model.predict(np.expand_dims(triple, axis=1))[0]
        evaluation_triples = create_evaluation_triples(triple, all_entities, mode)
        # Filter out known triples or rather filter the results
        evaluation_triples_scores = evaluate_model(model, evaluation_triples)
        rank = np.sum(float(score)>= np.array(evaluation_triples_scores))
        ranks.append(rank)

    metrics = aggregate_metrics(ranks)
    return metrics
