import pandas as pd

from evaluate_runs_on_test_set import get_best_trial_artifacts, load_study
import logging
import os

from src.dataclasses import TrainingConfig
from src.utils import determine_best_trial
from pathlib import Path
from pprint import pprint
import glob
# df with rows = trials
# columns best trial value
# option to change db to trial.study.set_user_attr('perfect_on_eval', True)


# iterate over studies

# open db
# get best trial
#get dataset
# if FB target >701?
# if wn18rr target > 142
# just print max value
# return best trial metrics for df
# add to df




def find_db_status(root_dir):
    paths_with_db = []
    paths_missing_db = []

    for root, dirs, files in os.walk(root_dir):
        db_files = glob.glob(os.path.join(root, "*.db"))

        if db_files:
            paths_with_db.extend(db_files)
        else:
            paths_missing_db.append(root)

    return paths_with_db, paths_missing_db

def evaluate_study_directory(
    directory: str,
):
    """Evaluate all studies in a directory and save results."""
    results = []

    db_files, missing_files = find_db_status(directory)
    print("missing_dbs:", missing_files)

    if not db_files:
        logging.error(f"No .db files found in directory: {directory}")
        return

    for db_path in db_files:
        study_name = Path(db_path).stem
        logging.info(f"Evaluating study: {study_name}")

        study = load_study(db_path)
        if study is None:
            continue

        number_of_trials = len(study.trials)
        trial, best_value = determine_best_trial(study)
        agg_fn = trial.user_attrs['training_config']['aggregation_fn']

        data_set_name = trial.user_attrs['training_config']['data_set_name']
        print('data_set_name', data_set_name, "agg_fn", agg_fn, "best_value", best_value)
        if agg_fn == "scaled_additive_quantum":
            print("percentage_subject_predicate", trial.params["percentage_subject_predicate"])
            print("model", model)
            print("---------")
        mr = trial.user_attrs['MR']
        mrr = trial.user_attrs['MRR']
        hits_at_1 = trial.user_attrs['Hits@1']
        hits_at_3 = trial.user_attrs['Hits@3']
        hits_at_10 = trial.user_attrs['Hits@10']
        config_dict = trial.user_attrs["training_config"]
        config = TrainingConfig(**config_dict)
        model = config.model
        results.append([model, data_set_name, agg_fn, best_value, mr, mrr, hits_at_1, hits_at_3, hits_at_10])
    return pd.DataFrame(results, columns=["model", "data_set_name", "agg_fn", "best_value", "MR", "MRR", "Hits@1", "Hits@3", "Hits@10"])

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Evaluate Optuna studies from a directory"
    )
    parser.add_argument(
        "--directory",
        type=str,
        default="from_hpc/outputs", #./evaluation_dbs",
        help="Directory containing Optuna study databases (default: current directory)",
    )

    args = parser.parse_args()

    directory = str(Path(args.directory).resolve())

    # Validate input directory exists
    if not os.path.isdir(directory):
        raise ValueError(f"Directory does not exist: {directory}")

    results = evaluate_study_directory(
        directory,
    )

    results.to_csv("best_trial_values.csv", index=False)
    pprint(results)
