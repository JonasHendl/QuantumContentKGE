import json
import logging
import os
from datetime import datetime

import numpy as np
import optuna
import yaml
from optuna.samplers import TPESampler
from pykeen.datasets import get_dataset

from src.custom_pruners import TimeAwareRankPruner
from src.dataclasses import SearchSpace, negative_samplers


def read_json(file_path):
    with open(os.path.join(file_path), "r", encoding="utf-8") as j:
        return json.loads(j.read())


def generate_output_path(search_space, model_name, method, target_dim, _is_relation):
    _dir = os.path.join(search_space.out_put_folder, search_space.custom_look_up_folder)
    os.makedirs(_dir, exist_ok=True)
    if _is_relation:
        _type = "relation"
    else:
        _type = "entity"
    path = os.path.join(
        str(_dir),
        f"{_type}_{model_name}_reduced_embeddings_{method}_{target_dim}d.json",
    )
    return path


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


def setup_logging(run_dir: str) -> str:
    log_filename = os.path.join(run_dir, "training.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_filename), logging.StreamHandler()],
    )
    return log_filename


def create_directories(search_space) -> tuple[str, str]:
    output_dir = os.path.join("outputs", search_space.experiment_name)
    search_space.out_put_folder = output_dir
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    return output_dir, run_dir


def init_n_eval_triples(study, search_space):
    if search_space["n_eval_triples"] is None:
        dataset = get_dataset(dataset=search_space.data_set_name)
        num_eval_triples = dataset.validation.mapped_triples.shape[0]
        study.set_user_attr["n_eval_triples"] = num_eval_triples


def get_correct_eval_triples(study, search_space):
    if search_space.n_eval_triples is None:
        dataset = get_dataset(dataset=search_space.data_set_name)
        search_space.n_eval_triples = dataset.validation.mapped_triples.shape[0]


def setup_study(search_space, output_dir: str) -> optuna.Study:
    study_name = f"{search_space.experiment_name}"
    storage_name = os.path.join(output_dir, f"{study_name}.db")

    study = optuna.create_study(
        sampler=TPESampler(n_startup_trials=200),
        direction="minimize",
        pruner=TimeAwareRankPruner(),
        storage=f"sqlite:///{storage_name}",
        study_name=study_name,
        load_if_exists=True,
    )

    study.set_user_attr("output_dir", output_dir)
    n_eval_triples = get_correct_eval_triples(study, search_space)
    study.set_user_attr("n_eval_triples", n_eval_triples)
    return study
