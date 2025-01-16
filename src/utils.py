import json
import logging
import os
from typing import Any
import numpy as np
import optuna
import yaml
from optuna.samplers import TPESampler
from pykeen.datasets import get_dataset

from src.custom_pruners import TimeAwareRankPruner
from src.dataclasses import SearchSpace, negative_samplers
from src.quantum_models import digital_dim_for_qubit
import torch

def determine_target_dim(config, number_qubits):
    embedding_efficiency = (
        digital_dim_for_qubit)[config.layer_type]
    digital_dims = embedding_efficiency(number_qubits)
    if config.aggregation_fn == "stacking_quantum":
        return int(digital_dims / 2)
    return digital_dims


def read_json(file_path):
    with open(os.path.join(file_path), "r", encoding="utf-8") as j:
        return json.loads(j.read())

def cleaned_file_name(file_name):
    return file_name.replace(" ", "_").replace("/", "_").replace("\"", "")

def generate_output_path(search_space, model_name, method, target_dim, _is_relation):
    _dir = os.path.join(search_space.custom_look_up_folder)
    os.makedirs(_dir, exist_ok=True)
    if _is_relation:
        _type = "relation"
    else:
        _type = "entity"
    file_name = f"{search_space.data_set_name}_{_type}_{model_name}_reduced_embeddings_{method}_{target_dim}d_cont_{'_'.join(search_space.nld_keys)}.json"
    file_name = cleaned_file_name(file_name)
    path = os.path.join(
        str(_dir),
        file_name,
    )
    return path

def determine_best_trial(study):
    valid_trials = {}
    for trial in study.trials:
        best_trial_sampled = trial.user_attrs.get('best_times_triples_sampled')
        if best_trial_sampled is not None and best_trial_sampled < 3:
            best_value = trial.user_attrs['best_intermediate_value'][0]
            valid_trials[best_value] = trial
    best_value = min(valid_trials.keys())

    return valid_trials[best_value], best_value


def load_search_space(config_file):
    with open(config_file, "r") as f:
        return SearchSpace(**yaml.safe_load(f))


def eval_epoch(epoch, max_epoch):
    if epoch == 0:
        return False
    if epoch == max_epoch:
        return True
    return epoch % 20 == 0


def add_labels(triples, corrupt=False):
    if corrupt:
        triples = triples.reshape(-1, 3)
        return np.concatenate([triples, -np.ones((triples.shape[0], 1))], axis=1)
    return np.concatenate([triples, np.ones((triples.shape[0], 1))], axis=1)


def corrupt_triples(true_triples, config):
    # torch.manual_seed(42)
    negative_sampler = negative_samplers[config.negative_sampler](
        mapped_triples=true_triples,
        num_negs_per_pos=config.neg_per_pos_sample,
        filtered=True,

    )  # negative_samplers[config.negative_sampler]
    corrupted_triples = negative_sampler.sample(true_triples)
    corrupted_triples = np.squeeze(
        corrupted_triples[0]
    )  # select only the corrupted triples not the labels

    corrupted_triples = add_labels(
        corrupted_triples, corrupt=True
    )  # add label -1 for corrupted triples
    true_triples = add_labels(true_triples, corrupt=False)
    data = np.concatenate([true_triples, corrupted_triples])
    np.random.shuffle(data)
    return data


def create_directories(search_space) -> str:
    output_dir = os.path.join("outputs", search_space.experiment_name)
    search_space.out_put_folder = output_dir
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"Output directory: {output_dir}")

    return output_dir


def get_correct_eval_entities(search_space):
    if search_space.n_eval_entities is None:
        dataset = get_dataset(dataset=search_space.data_set_name)
        return dataset.num_entities
    return search_space.n_eval_entities


def setup_study(search_space, output_dir: str) -> tuple[optuna.Study, Any]:
    study_name = f"{search_space.experiment_name}"
    storage_name = os.path.join(output_dir, f"{study_name}.db")
    db_path = f"sqlite:///{storage_name}"
    study = optuna.create_study(
        sampler=TPESampler(n_startup_trials=25, multivariate=True),
        direction="maximize",
        pruner=TimeAwareRankPruner(),
        storage=db_path,
        study_name=study_name,
        load_if_exists=True,
    )

    study.set_user_attr("output_dir", output_dir)
    n_eval_entities = get_correct_eval_entities(search_space)
    logging.info(f"Number of evaluation entities: {n_eval_entities}")
    study.set_user_attr("n_eval_entities", n_eval_entities)
    study_summary =  optuna.get_all_study_summaries(db_path)
    return study, study_summary

def get_discrete_neg_pos_values(value):
    if value ==0:
        return 0
    if value == 1:
        return 1
    if value == 2:
        return 2
    if value == 3:
        return 5
    if value == 4:
        return 10
    if value == 5:
        return 20
    if value == 6:
        return 50
    if value == 7:
        return 100
    if value ==100:
        return 1000
    else:
        raise ValueError("Invalid value for neg_per_pos_sample. Must be between 1 and 7")

def check_for_leakage(test_data, train_data):
    train_features = train_data[:, :-1]
    train_labels = train_data[:, -1]
    train_dict = {tuple(row): label for row, label in zip(train_features, train_labels)}
    matching_labels = []
    for row in test_data:
        row_tuple = tuple(row)
        if row_tuple in train_dict:
            matching_labels.append(train_dict[row_tuple])
    logging.info(f"Overlap should be only minus 1: {matching_labels}")
    return matching_labels