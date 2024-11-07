import logging
import time
from datetime import datetime
from functools import partial

import jax
import joblib
import optuna
from py3nvml.py3nvml import *

from src.gpu_monitoring import GPUMonitor
from src.hpo_objective import objective, dryrun_w_max_param_config
from src.quantum_training import dry_run_trial
from src.utils import load_search_space, save_model_if_best
import argparse
# Example usage
if __name__ == "__main__":

    # Set environment variables
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Check if JAX is using the GPU
    logging.info(jax.devices())
    monitor = GPUMonitor(interval=60)  # Monitor every 60 seconds

    try:
        monitor.start()
        jax.config.update("jax_enable_x64", True)
        parser = argparse.ArgumentParser(description="Run experiment for the given search space")
        parser.add_argument("search_space_path", type=str, help="Path to the search space YAML file (default: ./search_space.yaml)", default="./search_space.yaml", nargs="?")
        args = parser.parse_args()

        search_space_path = args.search_space_path
        search_space = load_search_space(search_space_path)
        study_name = f"{search_space.experiment_name}"

        output_dir = os.path.join("outputs", study_name)
        search_space.out_put_folder = output_dir
        os.makedirs(output_dir, exist_ok=True)
        dryrun_w_max_param_config(search_space)
        storage_name = os.path.join(output_dir, f"{study_name}.db")
        study = optuna.create_study(
            direction="minimize",
            pruner=optuna.pruners.HyperbandPruner(),
            storage="sqlite:///{}".format(storage_name),
            study_name=study_name,
            load_if_exists=True,
        )
        study.set_user_attr("output_dir", output_dir)
        save_model_if_best_path = partial(save_model_if_best, output_dir)
        study.optimize(
            partial(objective, search_space=search_space),
            n_trials=search_space.n_trials,
            callbacks=[save_model_if_best],
        )
        joblib.dump(study, os.path.join(output_dir, "study.pkl"))
        logging.info(f"Best trial: {study.best_trial.params}")
        # Your training code here
        time.sleep(360)  # Run for 1 hour

    finally:
        monitor.stop()
        print(monitor.analyze_results())
