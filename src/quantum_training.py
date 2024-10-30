import logging

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optuna
from pykeen.datasets import get_dataset
from pykeen.sampling import BernoulliNegativeSampler

from src.dataclasses import TrainingConfig
from src.quantum_circuit import QuantumSimulation
from src.rank_based_evaluator import rank_eval_pipeline
from src.utils import generate_output_path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def mean_squared_error(prediction, ground_truth):
    return jnp.mean((prediction - ground_truth) ** (2 * 1))


def scale_for_bce_loss(prediction):
    return (prediction + 1) / 2


def binary_cross_entropy_loss(prediction, targets):
    prediction = scale_for_bce_loss(prediction)
    targets = scale_for_bce_loss(targets)
    bce = targets * -jnp.log(prediction) + (1 - targets) * -jnp.log(1 - prediction)
    return jnp.mean(bce)


loss_fns = {
    "mean_squared_error": mean_squared_error,
    "binary_cross_entropy_loss": binary_cross_entropy_loss,
}


def eval_epoch(epoch, max_epoch):
    if epoch == 0:
        return False
    if epoch == max_epoch:
        return True
    return epoch % 50 == 0


def add_labels(triples, corrupt=False):
    if corrupt:
        return np.concatenate([triples, -np.ones((triples.shape[0], 1))], axis=1)
    return np.concatenate([triples, np.ones((triples.shape[0], 1))], axis=1)


def corrupt_triples(true_triples, config):
    negative_sampler = config.negative_sampler(
        mapped_triples=true_triples,
        num_negs_per_pos=config.neg_per_pos_sample,
        filtered=True,
    )
    corrupted_triples = negative_sampler.sample(true_triples)
    corrupted_triples = np.squeeze(
        corrupted_triples[0]
    )  # select only the corrupted triples not the labels
    # add label -1 for corrupted triples
    corrupted_triples = add_labels(corrupted_triples, corrupt=True)
    true_triples = add_labels(true_triples, corrupt=False)
    data = np.concatenate([true_triples, corrupted_triples])
    np.random.shuffle(data)
    return data


def generate_batches(data, batch_size):
    for i in range(0, data.shape[0], batch_size):
        yield jnp.array(data[i : i + batch_size])


class QuantumTraining:

    def __init__(self, config: TrainingConfig):
        target_dim_digital = config.target_dim_digital
        if config.model == "stacking_quantum":
            target_dim_digital = (
                config.target_dim_digital * 2
            )  # TODO: move to run_experiment so tracking is correct

        self.model = QuantumSimulation(
            config,
            config.target_dim_digital,
            look_up_file=config.look_up_file,
        )

        self.optimizer = optax.adam(config.learning_rate)
        self.opt_state = self.optimizer.init(self.model.weights)
        self.cost_fn = loss_fns[config.loss_fn]
        self.config = config

        dataset = get_dataset(dataset=config.data_set_name)
        self.kg = dataset
        self.train_data = dataset.training.mapped_triples
        self.valid_data = dataset.validation.mapped_triples
        self.test_data = dataset.testing.mapped_triples

        self.rng_key = jax.random.PRNGKey(0)

    def loss_fn(self, weights, inputs, labels, batch_key):
        predictions = self.model.forward(
            inputs, weights, self.config.dropout, batch_key
        )
        cost = self.cost_fn(predictions, labels)
        return cost

    def validate(self):
        """loop over validation data to calculate loss"""
        loss = []
        data = add_labels(self.valid_data, corrupt=False)
        batches = generate_batches(data, self.config.batch_size)
        for batch in batches:
            inputs, labels = batch[:, :-1], batch[:, -1]
            inputs = jnp.array(inputs)
            predictions = self.model.forward(inputs, self.model.weights, dropout=0.0)
            loss.append(self.cost_fn(predictions, labels))
        average_loss = np.mean(loss)
        logging.info(f"Validation loss: {average_loss}")
        return average_loss

    def train_epoch(self, epoch, trail):
        epoch_loss = []
        data = corrupt_triples(self.train_data, self.config)
        batches = generate_batches(data, self.config.batch_size)
        for batch in batches:

            inputs, labels = batch[:, :-1], batch[:, -1]
            self.rng_key, batch_key = jax.random.split(self.rng_key)

            weights = self.model.weights
            loss, grads = jax.value_and_grad(self.loss_fn)(
                weights, inputs, labels, batch_key
            )

            updates, self.opt_state = self.optimizer.update(
                grads, self.opt_state, weights
            )

            self.model.weights = optax.apply_updates(weights, updates)

            epoch_loss.append(loss)
        logging.info(f"Epoch {epoch}  Train loss: {np.mean(epoch_loss)}")

    def report_rank_based_metrics(self, trial):
        metrics = rank_eval_pipeline(self.model, self.kg, validation=True)

        logging.info(f"Metrics: {metrics}")
        trial.set_user_attr("MR", metrics["MR"])
        trial.set_user_attr("MRR", metrics["MRR"])
        trial.set_user_attr("Hits@1", metrics["Hits@1"])
        trial.set_user_attr("Hits@3", metrics["Hits@3"])
        trial.set_user_attr("Hits@10", metrics["Hits@10"])
        return metrics


def suggest_hyperparameters(trial, search_space):
    return {
        "target_dim_digital": 2
        ** trial.suggest_int(
            "target_dim_digital",
            search_space.target_dim_digital_low,
            search_space.target_dim_digital_high,
        ),
        "strongly_entangling_layers": trial.suggest_int(
            "strongly_entangling_layers",
            search_space.strongly_entangling_layers_low,
            search_space.strongly_entangling_layers_high,
        ),
        "batch_size": 2
        ** trial.suggest_int(
            "batch_size", search_space.batch_size_low, search_space.batch_size_high
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            search_space.learning_rate_low,
            search_space.learning_rate_high,
            log=True,
        ),
        "dropout": trial.suggest_float(
            "dropout", search_space.dropout_low, search_space.dropout_high
        ),
        "neg_per_pos_sample": trial.suggest_int(
            "neg_per_pos_sample",
            search_space.neg_per_pos_sample_low,
            search_space.neg_per_pos_sample_high,
        ),
        "loss_fn": trial.suggest_categorical("loss_fn", search_space.loss_fn),
        "embedding_model_name": trial.suggest_categorical(
            "embedding_model_name", search_space.embedding_model_names
        ),
        "dimensionality_reduction_model": trial.suggest_categorical(
            "dimensionality_reduction_model",
            search_space.dimensionality_reduction_models,
        ),
    }


def objective(trial, search_space):
    params = suggest_hyperparameters(trial, search_space)
    look_up_file = {
        "entity": generate_output_path(
            search_space,
            params["embedding_model_name"],
            params["dimensionality_reduction_model"],
            params["target_dim_digital"],
            _is_relation=False,
        ),
        "relation": generate_output_path(
            search_space,
            params["embedding_model_name"],
            params["dimensionality_reduction_model"],
            params["target_dim_digital"],
            _is_relation=True,
        ),
    }
    config = TrainingConfig(
        model=search_space.model,
        init_weights_equally=search_space.init_weights_equally,
        percentage_subject_predicate=search_space.percentage_subject_predicate,
        strongly_entangling_layers=params["strongly_entangling_layers"],
        dropout=params["dropout"],
        target_dim_digital=params["target_dim_digital"],
        weights_path=search_space.weights_path,
        epochs=search_space.epochs,
        batch_size=params["batch_size"],
        learning_rate=params["learning_rate"],
        loss_fn=params["loss_fn"],
        neg_per_pos_sample=params["neg_per_pos_sample"],
        negative_sampler=BernoulliNegativeSampler,
        look_up_file=look_up_file,
        embedding_model_name=params["embedding_model_name"],
        dimensionality_reduction_model=params["dimensionality_reduction_model"],
        data_set_name=search_space.data_set_name,
        base_line=search_space.base_line,
    )

    trainer = QuantumTraining(config)
    best_intermediate_value = 2
    # metrics = trainer.report_rank_based_metrics(trial)
    for epoch in range(trainer.config.epochs):
        trainer.train_epoch(epoch, trial)
        if eval_epoch(epoch, max_epoch=trainer.config.epochs - 1):
            metrics = trainer.report_rank_based_metrics(trial)
            intermediate_value = metrics["MR"]
            if intermediate_value < min(best_intermediate_value, 0.9):
                best_intermediate_value = intermediate_value
                trial.set_user_attr(
                    "best_intermediate_value", (best_intermediate_value, epoch)
                )

            if trial.should_prune():
                raise optuna.TrialPruned()
    trial.set_user_attr("weights", trainer.model.weights.tolist())
    trial.set_user_attr("training_config", config.model_dump())
    return trainer.validate()
