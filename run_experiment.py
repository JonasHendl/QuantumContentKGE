import logging
from functools import partial

import jax
import joblib
import numpy as np
import optuna
import yaml
import os

from src.dataclasses import SearchSpace
from src.preprocessing import CreateFB15KLookupTable
from src.quantum_training import objective


def load_search_space(config_file):
    with open(config_file, "r") as f:
        return SearchSpace(**yaml.safe_load(f))


def save_model_if_best(study, trial):
    # Check if the current trial is the best
    if study.best_trial.number == trial.number:
        # Save the model weights
        weights = trial.user_attrs["weights"]
        training_config = trial.user_attrs["training_config"]
        # save config as yaml
        with open(os.path.join(output_dir, "best_training_config.yaml"), "w") as f:
            yaml.dump(training_config, f)
        np.save(os.path.join(output_dir, "best_weights.npy"), weights)


jax.config.update("jax_enable_x64", True)
search_space_path = os.path.join("./search_space.yaml")
search_space = load_search_space(search_space_path)
study_name = search_space.experiment_name

output_dir = os.path.join("outputs", study_name)
search_space.out_put_folder = output_dir
os.makedirs(output_dir, exist_ok=True)
CreateFB15KLookupTable(search_space).run_all()

storage_name = os.path.join(output_dir, "{}.db".format(study_name))
study = optuna.create_study(
    direction="minimize",
    pruner=optuna.pruners.HyperbandPruner(),
    storage="sqlite:///{}".format(storage_name),
    study_name=study_name,
    load_if_exists=True,
)

study.optimize(
    partial(objective, search_space=search_space),
    n_trials=400,
    callbacks=[save_model_if_best],
)
joblib.dump(study, os.path.join(output_dir, "study.pkl"))
logging.info(f"Best trial: {study.best_trial.params}")
