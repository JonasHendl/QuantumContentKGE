# This file takes a directory with optuna study results in a db
# it loads the TrainingConfig and the best weights from the best trial
# and runs rank_eval_pipeline on the test set
# the results are saved in a pd.DataFrame and exported as a csv
# the results are also printed to the console

import glob
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from pykeen.datasets import get_dataset

from src.dataclasses import TrainingConfig
from src.neural_baseline import NeuralBaseline
from src.quantum_simulation import QuantumSimulation
from src.rank_based_evaluator import rank_test_pipeline


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )


def validate_weights(weights: np.ndarray, model_type: str) -> bool:
    """Validate weights format and shape."""
    if weights is None:
        return False

    if not isinstance(weights, (np.ndarray, list)):
        return False

    # Add more model-specific validation as needed
    return True


def load_study(db_path: str) -> Optional[optuna.Study]:
    if not os.path.exists(db_path):
        logging.error(f"Study database not found: {db_path}")
        return None

    try:
        study_name = Path(db_path).stem
        storage_name = f"sqlite:///{db_path}"
        study = optuna.load_study(study_name=study_name, storage=storage_name)
        return study if len(study.trials) > 0 else None
    except Exception as e:
        logging.error(f"Failed to load study {db_path}: {str(e)}")
        return None


def load_model_fom_serialized_weights(config, weights):
    """Load model from saved weights and config"""
    model = NeuralBaseline(config)
    model.set_serialized_weights(weights)
    return model


def get_best_trial_artifacts(
    study: optuna.Study,
) -> Tuple[Optional[TrainingConfig], Optional[np.ndarray]]:
    best_trial = study.best_trial

    if (
        "training_config" not in best_trial.user_attrs
        or "best_weights" not in best_trial.user_attrs
    ):
        return None, None

    config_dict = best_trial.user_attrs["training_config"]

    if isinstance(config_dict["look_up_file"], dict):
        config_dict["look_up_file"] = {
            k: str(v) for k, v in config_dict["look_up_file"].items()
        }

    config = TrainingConfig(**config_dict)
    raw_weights = best_trial.user_attrs["best_weights"]
    print(f"Model type: {config.model}")

    return config, raw_weights


def initialize_model(config: TrainingConfig, weights) -> Optional[object]:
    """Initialize the appropriate model based on config."""
    if config.model == "neural_baseline":
        return load_model_fom_serialized_weights(config, weights)
    else:
        return QuantumSimulation(config)


def evaluate_model(
    model, weights, dataset, n_triples=None, n_evaluation_entities=None, batch_size=5000
):
    """Run evaluation pipeline and return metrics."""

    model.weights = weights
    logging.info("Evaluating model on test set")
    metrics = rank_test_pipeline(
        model,
        dataset,
        n_triples=n_triples,
        n_evaluation_entities=n_evaluation_entities,
        batch_size=batch_size,
    )
    return metrics


def evaluate_study_directory(
    directory: str,
    output_file: str,
    n_triples=None,
    n_evaluation_entities=None,
    batch_size=5000,
):
    """Evaluate all studies in a directory and save results."""
    results = []

    # Find all .db files
    db_files = glob.glob(os.path.join(directory, "*.db"))

    if not db_files:
        logging.error(f"No .db files found in directory: {directory}")
        return

    for db_path in db_files:
        study_name = Path(db_path).stem
        logging.info(f"Evaluating study: {study_name}")

        # Load study
        study = load_study(db_path)
        if study is None:
            continue

        # Get artifacts
        config, weights = get_best_trial_artifacts(study)
        if config is None or weights is None:
            continue

        # Initialize model
        model = initialize_model(config, weights)
        if model is None:
            continue

        # Load dataset
        try:
            dataset = get_dataset(dataset=config.data_set_name)
            logging.info(f"Determined dataset: {config.data_set_name}")
        except Exception as e:
            logging.error(f"Failed to load dataset {config.data_set_name}: {str(e)}")
            continue


        metrics = evaluate_model(
            model, model.weights, dataset, n_triples, n_evaluation_entities, batch_size
        )
        if metrics is None:
            continue

        # Store results
        result = {
            "study_name": study_name,
            "data_set": config.data_set_name,
            "model": config.model,
            "best_value": study.best_value,
            **metrics,
        }
        results.append(result)

        logging.info(f"Results for {study_name}:")
        logging.info(f"Mean Rank: {metrics['MR']:.2f}")
        logging.info(f"MRR: {metrics['MRR']:.4f}")
        logging.info(f"Hits@1: {metrics['Hits@1']:.4f}")
        logging.info(f"Hits@3: {metrics['Hits@3']:.4f}")
        logging.info(f"Hits@10: {metrics['Hits@10']:.4f}")
        logging.info("-" * 50)

    # Save results to CSV
    if results:
        output_file = os.path.join(
            output_file, study_name, "evaluation_results.csv"
        )  # we set name to last study incase it was only one
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        try:
            df = pd.DataFrame(results)
            df.to_csv(output_file, index=False)
            logging.info(f"Results saved to {output_file}")
        except Exception as e:
            logging.error(f"Failed to save results to CSV: {str(e)}")
    else:
        logging.warning("No results to save")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Evaluate Optuna studies from a directory"
    )
    parser.add_argument(
        "--directory",
        type=str,
        default="from_hpc/strongly_entangling_6q_quantum_stacking_quantum_wn18rr_label_only", #./evaluation_dbs",
        help="Directory containing Optuna study databases (default: current directory)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="test_results",
        help="Output CSV file path (default: evaluation_results.csv)",
    )
    parser.add_argument(
        "--n-triples",
        type=int,
        default=None,
        help="Number of triples to evaluate (default: all)",
    )
    parser.add_argument(
        "--n-evaluation-entities",
        type=int,
        default=None,
        help="Number of entities to use in evaluation (default: all)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=5000,
        help="Batch size for scoring corrupted triples.",
    )
    args = parser.parse_args()

    # Normalize paths
    directory = str(Path(args.directory).resolve())
    output_file = str(Path(args.output).resolve())

    # Validate input directory exists
    if not os.path.isdir(directory):
        raise ValueError(f"Directory does not exist: {directory}")

    # Validate output directory exists
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    setup_logging()
    evaluate_study_directory(
        directory,
        output_file,
        n_triples=args.n_triples,
        n_evaluation_entities=args.n_evaluation_entities,
        batch_size=args.batch_size,
    )
