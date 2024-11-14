import json
import os
import pickle
import numpy as np
import yaml

from src.dataclasses import SearchSpace, negative_samplers


def read_json(file_path):
    with open(os.path.join(file_path), "r", encoding="utf-8") as j:
        return json.loads(j.read())


def generate_output_path(search_space, model_name, method, target_dim, _is_relation):
    _dir = os.path.join(search_space.out_put_folder, search_space.custom_look_up_folder)
    os.makedirs(_dir, exist_ok=True)
    if _is_relation:
        _type = "relation"
    else:
        _type = "entity"
    path = os.path.join(
        str(_dir),
        f"{_type}_{model_name}_reduced_embeddings_{method}_{target_dim}d.json",
    )
    return path


def load_search_space(config_file):
    with open(config_file, "r") as f:
        return SearchSpace(**yaml.safe_load(f))


def save_model_if_best(study, trial):
    """
    Optuna callback to save the model if it's the best trial so far.

    Args:
        study (optuna.study.Study): The current study object
        trial (optuna.trial.FrozenTrial): The current trial object
    """
    # Check if the current trial is the best
    if study.best_trial.number == trial.number:
        output_dir = study.user_attrs.get("output_dir")
        if output_dir is None:
            raise ValueError("output_dir not set in study user_attrs")

        # Get config details from the trial
        if "training_config" in trial.user_attrs:
            training_config = trial.user_attrs["training_config"]
            model_name = training_config.get("model", "unknown_model")
            agg_fn = training_config.get("aggregation_fn", "unknown_agg")
            dataset = training_config.get("data_set_name", "unknown_dataset")

            # Create filename prefix with model details
            file_prefix = f"{model_name}_{agg_fn}_{dataset}"

            # Save the model weights if they exist
            if "weights" in trial.user_attrs:
                weights = trial.user_attrs["weights"]
                weights_path = os.path.join(output_dir, f"{file_prefix}_best_weights.pkl")
                with open(weights_path, "wb") as f:
                    pickle.dump(weights, f)

            # Save the training config
            config_path = os.path.join(output_dir, f"{file_prefix}_best_training_config.yaml")
            with open(config_path, "w") as f:
                yaml.dump(training_config, f)


def eval_epoch(epoch, max_epoch):
    if epoch == 0:
        return False
    if epoch == max_epoch:
        return True
    return epoch % 20 == 0


def add_labels(triples, corrupt=False):
    if corrupt:
        triples = triples.reshape(-1, 3)
        return np.concatenate([triples, -np.ones((triples.shape[0], 1))], axis=1)
    return np.concatenate([triples, np.ones((triples.shape[0], 1))], axis=1)


def corrupt_triples(true_triples, config):
    negative_sampler = negative_samplers[config.negative_sampler](
        mapped_triples=true_triples,
        num_negs_per_pos=config.neg_per_pos_sample,
        filtered=True,
    )  # negative_samplers[config.negative_sampler]
    corrupted_triples = negative_sampler.sample(true_triples)
    corrupted_triples = np.squeeze(
        corrupted_triples[0]
    )  # select only the corrupted triples not the labels

    corrupted_triples = add_labels(
        corrupted_triples, corrupt=True
    )  # add label -1 for corrupted triples
    true_triples = add_labels(true_triples, corrupt=False)
    data = np.concatenate([true_triples, corrupted_triples])
    np.random.shuffle(data)
    return data
