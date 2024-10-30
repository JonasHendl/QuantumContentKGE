import json
import os

import numpy as np
import yaml

from src.dataclasses import SearchSpace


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


def save_model_if_best(output_dir, study, trial):
    # Check if the current trial is the best
    if study.best_trial.number == trial.number:
        # Save the model weights
        weights = trial.user_attrs["weights"]
        training_config = trial.user_attrs["training_config"]
        # save config as yaml
        with open(os.path.join(output_dir, "best_training_config.yaml"), "w") as f:
            yaml.dump(training_config, f)
        np.save(os.path.join(output_dir, "best_weights.npy"), weights)
