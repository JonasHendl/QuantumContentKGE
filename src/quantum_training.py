import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optuna
import torch
from pykeen.cli import metrics
from pykeen.datasets import get_dataset

from src.dataclasses import TrainingConfig, loss_fns
from src.neural_baseline import NeuralBaseline
from src.quantum_circuit import QuantumSimulation
from src.rank_based_evaluator import rank_eval_pipeline
from src.utils import corrupt_triples

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
import logging


# @profile_memory(threshold_percentage=20)
def dry_run_trial(config) -> float:
    trainer = QuantumTraining(config)
    starting_time = time.time()
    logging.info("Dry run training starting ...")
    _ = trainer.train_epoch(1, is_dry_run=True)
    logging.info("Dry run training complete!")
    logging.info(f"Time taken for dry run: {time.time() - starting_time}")
    for bs in range(5000, 30000, 5000):
        starting_time = time.time()
        _ = trainer.train_epoch(1, is_dry_run=True)
        metrics = rank_eval_pipeline(
            trainer.model,
            trainer.kg,
            validation=True,
            n_triples=5,
            n_evaluation_entities=config.n_eval_triples,
            batch_size=bs,
        )
        logging.info(f"Time taken for eval batch size {bs}: {time.time() - starting_time}")
        logging.info(f"Mean Rank:  {metrics['MR']}!")
    return metrics["MR"]


def run_trial(trial, config):
    trainer = QuantumTraining(config)
    best_intermediate_value = intermediate_value = 200
    trial.set_user_attr("training_config", config.model_dump())
    for epoch in range(trainer.config.epochs):
        train_loss = trainer.train_epoch(epoch)
        trial.set_user_attr(f"train_loss_{epoch}", train_loss)
        # if eval_epoch(epoch, max_epoch=trainer.config.epochs - 1):
        if epoch % 2 == 0:
            _metrics = rank_eval_pipeline(
                trainer.model,
                trainer.kg,
                validation=True,
                n_triples=300,
                n_evaluation_entities=config.n_eval_triples,
            )
            trainer.report_rank_based_metrics(trial, _metrics)
            intermediate_value = _metrics["MR"]
        trial.report(intermediate_value, epoch)
        if intermediate_value < best_intermediate_value:
            best_intermediate_value = intermediate_value
            trial.set_user_attr(
                "best_intermediate_value", (best_intermediate_value, epoch)
            )
            trial.set_user_attr("weights", trainer.model.serialized_weights)

        if trial.should_prune():
            return intermediate_value  # pretend trials did complete to optuna
    trial.set_user_attr("weights", trainer.model.serialized_weights)
    return intermediate_value  # metrics["MR"]


def generate_batches(data, batch_size):
    for i in range(0, data.shape[0], batch_size):
        yield jnp.array(data[i : i + batch_size])


class QuantumTraining:
    def __init__(self, config: TrainingConfig):
        torch.cuda.empty_cache()
        logging.info(f"Starting training with config: {config}")
        if config.aggregation_fn in ["stacking_quantum"]:
            config.target_dim_digital = config.target_dim_digital * 2
        if config.model in ["neural_baseline"]:
            self.model = NeuralBaseline(config)
        else:
            self.model = QuantumSimulation(
                config,
            )

        self.optimizer = optax.adam(config.learning_rate)
        self.opt_state = self.optimizer.init(self.model.weights)
        self.cost_fn = loss_fns[config.loss_fn]
        self.config = config

        dataset = get_dataset(dataset=config.data_set_name)
        self.kg = dataset
        self.train_data = dataset.training.mapped_triples
        self.valid_data = dataset.validation.mapped_triples
        # self.test_data = dataset.testing.mapped_triples

        self.rng_key = jax.random.PRNGKey(0)

    def loss_fn(self, weights, inputs, labels, batch_key):
        predictions = self.model.forward(
            inputs, weights, self.config.dropout, is_training=True, rng_keys=batch_key
        )
        cost = self.cost_fn(predictions, labels)
        return cost

    def validate(self):
        """loop over validation data to calculate loss"""
        loss = []
        data = corrupt_triples(self.valid_data, self.config)
        batches = generate_batches(data, self.config.batch_size)
        for batch in batches:
            inputs, labels = batch[:, :-1], batch[:, -1]
            inputs = jnp.array(inputs)
            predictions = self.model.forward(
                inputs, self.model.weights, dropout=0.0, is_training=False
            )
            loss.append(self.cost_fn(predictions, labels))
        average_loss = np.mean(loss)
        logging.info(f"Validation loss: {average_loss}")
        return average_loss

    def train_epoch(self, epoch, is_dry_run: bool = False) -> float:
        epoch_loss = []
        data = corrupt_triples(self.train_data, self.config)
        batches = generate_batches(data, self.config.batch_size)
        for batch in batches:
            batch = jax.device_put(batch)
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
            if is_dry_run:
                break
        logging.info(f"Epoch {epoch}  Train loss: {np.mean(epoch_loss)}")
        return float(np.mean(epoch_loss))

    def report_rank_based_metrics(self, trial, metrics):
        logging.info(f"Metrics: {metrics}")
        trial.set_user_attr("MR", metrics["MR"])
        trial.set_user_attr("MRR", metrics["MRR"])
        trial.set_user_attr("Hits@1", metrics["Hits@1"])
        trial.set_user_attr("Hits@3", metrics["Hits@3"])
        trial.set_user_attr("Hits@10", metrics["Hits@10"])
        return metrics
