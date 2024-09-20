import logging
from src.quantum_training import (
    QuantumTraining,
    TrainingConfig,
)
from src.preprocessing import (
    PreprocessingConfig,
    SearchSpace,
)
import jax
import yaml
from src.preprocessing import preprocess_pipeline
import optuna
from functools import partial
from src.quantum_training import objective
from src.preprocessing import create_datasets
def load_search_space(config_file):
    with open(config_file, "r") as f:
        return SearchSpace(**yaml.safe_load(f))

jax.config.update("jax_enable_x64", True)
search_space_path = "..\\experiments\\example\\search_space.yaml"
search_space = load_search_space(search_space_path)
create_datasets(search_space)
study = optuna.create_study(direction="minimize")
study.optimize(partial(objective, search_space=search_space), n_trials=100)

logging.info(f"Best trial: {study.best_trial.params}")