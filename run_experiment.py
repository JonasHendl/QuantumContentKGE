import argparse
import logging
from functools import partial

import jax
import warnings
warnings.filterwarnings('ignore')
jax.config.update("jax_enable_x64", False)
# jax.config.update("jax_disable_jit", True)
import joblib
import os

from src.hpo_objective import dryrun_w_max_param_config, objective
from src.utils import create_directories, load_search_space, setup_study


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
        output_dir = create_directories(search_space)

        dryrun_w_max_param_config(search_space)

        study, study_summary = setup_study(search_space, output_dir)
        print(study_summary[0].user_attrs)
        if study_summary[0].user_attrs.get("perfect_on_eval"):
            logging.info("Study was stopped because of perfect performance on eval in previous run!")
            return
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
