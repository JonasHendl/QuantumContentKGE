import logging
from functools import partial

import jax
import optuna
import yaml
import joblib

from src.dataclasses import SearchSpace
from src.preprocessing import create_datasets
from src.quantum_training import objective


def load_search_space(config_file):
    with open(config_file, "r") as f:
        return SearchSpace(**yaml.safe_load(f))


jax.config.update("jax_enable_x64", True)
search_space_path = "..\\experiments\\example\\search_space.yaml"
search_space = load_search_space(search_space_path)
create_datasets(search_space)

study_name = "first_hpo_run_test"  # Unique identifier of the study.
storage_name = "sqlite:///{}.db".format(study_name)
study = optuna.create_study(
    direction="minimize",
    pruner=optuna.pruners.HyperbandPruner(),
    storage=storage_name,
    study_name=study_name,
    load_if_exists=True,
)

study.optimize(partial(objective, search_space=search_space), n_trials=400)
joblib.dump(study, "study.pkl")
logging.info(f"Best trial: {study.best_trial.params}")
