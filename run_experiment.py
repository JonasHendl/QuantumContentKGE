import argparse
import logging
from functools import partial

import jax

jax.config.update("jax_enable_x64", False)
import joblib
from py3nvml.py3nvml import *

from src.hpo_objective import dryrun_w_max_param_config, objective
from src.utils import (create_directories, load_search_space, setup_logging,
                       setup_study)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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

    logging.info(f"Using devices: {jax.devices()}")

    try:

        search_space = load_search_space(args.search_space_path)
        output_dir, run_dir = create_directories(search_space)

        log_filename = setup_logging(run_dir)
        sys.stdout = sys.stderr = open(log_filename, "w")

        dryrun_w_max_param_config(search_space)

        study = setup_study(search_space, output_dir)

        study.optimize(
            partial(objective, search_space=search_space),
            n_trials=search_space.n_trials,
        )

        joblib.dump(study, os.path.join(output_dir, "study.pkl"))
        logging.info(f"Best trial: {study.best_trial.params}")
    except Exception as e:
        logging.exception(e)


if __name__ == "__main__":
    main()
