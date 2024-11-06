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


def save_model_if_best(study, trial):
    """
    Optuna callback to save the model if it's the best trial so far.

    Args:
        study (optuna.study.Study): The current study object
        trial (optuna.trial.FrozenTrial): The current trial object
    """
    # Check if the current trial is the best
    if study.best_trial.number == trial.number:
        output_dir = study.user_attrs.get("output_dir")
        if output_dir is None:
            raise ValueError("output_dir not set in study user_attrs")

        # Save the model weights if they exist in trial user_attrs
        if "weights" in trial.user_attrs:
            weights = trial.user_attrs["weights"]
            np.save(os.path.join(output_dir, "best_weights.npy"), weights)

        # Save the training config if it exists
        if "training_config" in trial.user_attrs:
            training_config = trial.user_attrs["training_config"]
            with open(os.path.join(output_dir, "best_training_config.yaml"), "w") as f:
                yaml.dump(training_config, f)
