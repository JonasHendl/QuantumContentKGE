#This file takes a directory with optuna study resilts in a db
# it loads the TrainingConfig and the best weights from the best trial
# and runs rank_eval_pipeline on the test set
#the results are saved in a pd.DataFrame and exported as a csv
# the results are also printed to the console

import os
import logging
import glob
from pathlib import Path
import pandas as pd
import optuna
import numpy as np
import jax
from typing import Tuple, Optional

from src.dataclasses import TrainingConfig
from src.neural_baseline import NeuralBaseline
from src.quantum_circuit import QuantumSimulation
from src.rank_based_evaluator import rank_eval_pipeline
from pykeen.datasets import get_dataset

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler()
        ]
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
    """Load an Optuna study from a SQLite database."""
    if not os.path.exists(db_path):
        logging.error(f"Study database not found: {db_path}")
        return None

    try:
        storage_name = f"sqlite:///{db_path}"
        study = optuna.load_study(storage=storage_name)

        if len(study.trials) == 0:
            logging.error(f"No completed trials found in study: {db_path}")
            return None

        return study

    except Exception as e:
        logging.error(f"Failed to load study {db_path}: {str(e)}")
        return None


def get_best_trial_artifacts(study: optuna.Study) -> Tuple[Optional[TrainingConfig], Optional[np.ndarray]]:
    """Extract and deserialize best trial configuration and weights."""
    try:
        best_trial = study.best_trial

        if "training_config" not in best_trial.user_attrs:
            logging.error("No training config found in best trial")
            return None, None

        if "weights" not in best_trial.user_attrs:
            logging.error("No weights found in best trial")
            return None, None

        # Get the raw config dictionary
        config_dict = best_trial.user_attrs["training_config"]

        # Deserialize weights from nested lists back to jax arrays
        if isinstance(config_dict["weights"], list):
            config_dict["weights"] = jax.numpy.array(config_dict["weights"])

        # Handle lookup file paths which are serialized as dicts with string values
        if isinstance(config_dict["look_up_file"], dict):
            config_dict["look_up_file"] = {
                k: str(v) for k, v in config_dict["look_up_file"].items()
            }

        # Create config object with deserialized values
        config = TrainingConfig(**config_dict)

        # Deserialize weights from nested lists back to jax array
        weights = best_trial.user_attrs["weights"]
        if isinstance(weights, list):
            weights = jax.numpy.array(weights)

        if not validate_weights(weights, config.model):
            logging.error("Invalid weights format/shape")
            return None, None

        return config, weights

    except Exception as e:
        logging.error(f"Failed to extract and deserialize trial artifacts: {str(e)}")
        logging.error(f"Config dict: {config_dict}")  # Log the config for debugging
        return None, None

def initialize_model(config: TrainingConfig) -> Optional[object]:
    """Initialize the appropriate model based on config."""
    try:
        if config.model == "neural_baseline":
            return NeuralBaseline(config)
        else:
            return QuantumSimulation(config)

    except Exception as e:
        logging.error(f"Failed to initialize model: {str(e)}")
        return None

def evaluate_model(model, weights, dataset, n_triples=None, n_evaluation_entities=None):
    """Run evaluation pipeline and return metrics."""
    try:
        model.weights = weights
        metrics = rank_eval_pipeline(
            model,
            dataset,
            validation=False,  # Use test set
            n_triples=n_triples,
            n_evaluation_entities=n_evaluation_entities
        )
        return metrics

    except Exception as e:
        logging.error(f"Evaluation failed: {str(e)}")
        return None

def evaluate_study_directory(directory: str, output_file: str, n_triples=None, n_evaluation_entities=None):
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

        try:
            # Load study
            study = load_study(db_path)
            if study is None:
                continue

            # Get artifacts
            config, weights = get_best_trial_artifacts(study)
            if config is None or weights is None:
                continue

            # Initialize model
            model = initialize_model(config)
            if model is None:
                continue

            # Load dataset
            try:
                dataset = get_dataset(dataset=config.data_set_name)
            except Exception as e:
                logging.error(f"Failed to load dataset {config.data_set_name}: {str(e)}")
                continue

            # Run evaluation
            metrics = evaluate_model(model, weights, dataset, n_triples, n_evaluation_entities)
            if metrics is None:
                continue

            # Store results
            result = {
                "study_name": study_name,
                "data_set": config.data_set_name,
                "model": config.model,
                "best_value": study.best_value,
                **metrics
            }
            results.append(result)

            logging.info(f"Results for {study_name}:")
            logging.info(f"Mean Rank: {metrics['MR']:.2f}")
            logging.info(f"MRR: {metrics['MRR']:.4f}")
            logging.info(f"Hits@1: {metrics['Hits@1']:.4f}")
            logging.info(f"Hits@3: {metrics['Hits@3']:.4f}")
            logging.info(f"Hits@10: {metrics['Hits@10']:.4f}")
            logging.info("-" * 50)

        except Exception as e:
            logging.error(f"Error evaluating {study_name}: {str(e)}")
            continue

    # Save results to CSV
    if results:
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

    parser = argparse.ArgumentParser(description="Evaluate Optuna studies from a directory")
    parser.add_argument("--directory", type=str, default=".",
                        help="Directory containing Optuna study databases (default: current directory)")
    parser.add_argument("--output", type=str, default="evaluation_results.csv",
                        help="Output CSV file path (default: evaluation_results.csv)")
    parser.add_argument("--n-triples", type=int, default=None,
                        help="Number of triples to evaluate (default: all)")
    parser.add_argument("--n-evaluation-entities", type=int, default=None,
                        help="Number of entities to use in evaluation (default: all)")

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
        raise ValueError(f"Output directory does not exist: {output_dir}")

    setup_logging()
    evaluate_study_directory(
        directory,
        output_file,
        n_triples=args.n_triples,
        n_evaluation_entities=args.n_evaluation_entities
    )

