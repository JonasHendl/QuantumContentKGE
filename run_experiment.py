import argparse
import logging
import time
from datetime import datetime
from functools import partial

import jax
import joblib
import optuna
from py3nvml.py3nvml import *

from src.gpu_monitoring import GPUMonitor
from src.hpo_objective import dryrun_w_max_param_config, objective
from src.utils import load_search_space, save_model_if_best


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


def setup_study(search_space, output_dir: str) -> optuna.Study:
    study_name = f"{search_space.experiment_name}"
    storage_name = os.path.join(output_dir, f"{study_name}.db")

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.HyperbandPruner(),
        storage=f"sqlite:///{storage_name}",
        study_name=study_name,
        load_if_exists=True,
    )
    study.set_user_attr("output_dir", output_dir)

    return study


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    jax.config.update("jax_enable_x64", True)

    parser = argparse.ArgumentParser(
        description="Run experiment for the given search space"
    )
    parser.add_argument(
        "search_space_path",
        type=str,
        help="Path to the search space YAML file",
        default="./search_space.yaml",
        nargs="?",
    )
    args = parser.parse_args()

    monitor = GPUMonitor(interval=60)
    logging.info(f"Using devices: {jax.devices()}")

    try:
        monitor.start()

        search_space = load_search_space(args.search_space_path)
        output_dir, run_dir = create_directories(search_space)

        log_filename = setup_logging(run_dir)
        sys.stdout = sys.stderr = open(log_filename, "w")

        dryrun_w_max_param_config(search_space)

        study = setup_study(search_space, output_dir)
        save_model_if_best_path = partial(save_model_if_best, output_dir)

        study.optimize(
            partial(objective, search_space=search_space),
            n_trials=search_space.n_trials,
            callbacks=[save_model_if_best],
        )

        joblib.dump(study, os.path.join(output_dir, "study.pkl"))
        logging.info(f"Best trial: {study.best_trial.params}")

        time.sleep(360)
    except Exception as e:
        logging.exception(e)

    finally:
        monitor.stop()
        logging.info("GPU Monitoring Results:")
        logging.info(monitor.analyze_results())


if __name__ == "__main__":
    main()
