import logging

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optuna
from pykeen.datasets import get_dataset
import time

from src.dataclasses import TrainingConfig, loss_fns, negative_samplers
from src.quantum_circuit import QuantumSimulation
from src.rank_based_evaluator import rank_eval_pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
from functools import wraps
import logging


def profile_memory(threshold_percentage=90):
    """
    Decorator to profile memory usage of a function.

    Args:
        threshold_percentage (int): Percentage of available memory that triggers a warning

    Usage:
        @profile_memory(threshold_percentage=90)
        def my_function(arg1, arg2, ...):
            ...
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Get initial memory stats
            initial_mem = jax.devices()[0].memory_stats()
            start_time = time.time()

            # Run function
            result = func(*args, **kwargs)

            # Force compilation and execution if result is a JAX array
            if hasattr(result, 'block_until_ready'):
                result.block_until_ready()

            # Get final memory stats
            final_mem = jax.devices()[0].memory_stats()
            end_time = time.time()

            # Calculate memory info
            try:
                memory_info = {
                    "initial_memory": initial_mem['peak_utilized_bytes'],
                    "final_memory": final_mem['peak_utilized_bytes'],
                    "memory_increase": final_mem['peak_utilized_bytes'] - initial_mem['peak_utilized_bytes'],
                    "execution_time": end_time - start_time
                }

                # Log memory usage
                logging.info(f"\nMemory profile for {func.__name__}:")
                logging.info(f"Initial memory: {memory_info['initial_memory'] / 1e9:.2f} GB")
                logging.info(f"Final memory: {memory_info['final_memory'] / 1e9:.2f} GB")
                logging.info(f"Memory increase: {memory_info['memory_increase'] / 1e9:.2f} GB")
                logging.info(f"Execution time: {memory_info['execution_time']:.2f} seconds")

                # Check against threshold
                device_memory = jax.devices()[0].memory_stats()
                total_memory = device_memory['bytes_in_use']
                if memory_info['final_memory'] > (threshold_percentage / 100) * total_memory:
                    logging.warning(
                        f"Function {func.__name__} used {memory_info['final_memory'] / 1e9:.2f} GB, "
                        f"which is more than {threshold_percentage}% of available memory"
                    )
            except Exception as e:
                logging.error(f"Error profiling memory: {e}. Perhaps you aren't running on GPU so memory stats are not available.")
                memory_info = None

            return result, memory_info

        return wrapper

    return decorator

@profile_memory(threshold_percentage=10)
def dry_run_trial(config):
    trainer = QuantumTraining(config)
    logging.info("Dry run training starting ...")
    trainer.train_epoch(1, is_dry_run=True)
    logging.info("Dry run training complete!")
    metrics = rank_eval_pipeline(trainer.model, trainer.kg, validation=True, n_triples=1, n_evaluation_entities=5000)
    logging.info(f"Mean Rank:  {metrics['MR']}!")

def run_trial(trial, config):
    trainer = QuantumTraining(config)
    best_intermediate_value= intermediate_value = 200
    trial.set_user_attr("training_config", config.model_dump())
    # metrics = trainer.report_rank_based_metrics(trial)
    for epoch in range(trainer.config.epochs):
        trainer.train_epoch(epoch)
        if eval_epoch(epoch, max_epoch=trainer.config.epochs - 1):
            _metrics = trainer.report_rank_based_metrics(trial)["MR"]
            intermediate_value = _metrics # trainer.validate()
            trial.report(intermediate_value, epoch)
            if intermediate_value < best_intermediate_value:
                best_intermediate_value = intermediate_value
                trial.set_user_attr(
                    "best_intermediate_value", (best_intermediate_value, epoch)
                )
                trial.set_user_attr("weights", trainer.model.weights.tolist())

                trial.set_user_attr("training_config", config.model_dump(mode="json"))

            if trial.should_prune():
                raise optuna.TrialPruned()
    trial.set_user_attr("weights", trainer.model.weights.tolist())
    trial.set_user_attr("training_config", config.model_dump(mode="json"))
    return intermediate_value # metrics["MR"]




def eval_epoch(epoch, max_epoch):
    if epoch == 0:
        return False
    if epoch == max_epoch:
        return True
    return epoch % 5 == 0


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


def generate_batches(data, batch_size):
    for i in range(0, data.shape[0], batch_size):
        yield jnp.array(data[i : i + batch_size])


class QuantumTraining:

    def __init__(self, config: TrainingConfig):
        logging.info(f"Starting training with config: {config}")
        if config.model in ["stacking_quantum"]:
            config.target_dim_digital = config.target_dim_digital * 2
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
        data = corrupt_triples(self.valid_data, self.config)
        batches = generate_batches(data, self.config.batch_size)
        for batch in batches:
            inputs, labels = batch[:, :-1], batch[:, -1]
            inputs = jnp.array(inputs)
            predictions = self.model.forward(inputs, self.model.weights, dropout=0.0)
            loss.append(self.cost_fn(predictions, labels))
        average_loss = np.mean(loss)
        logging.info(f"Validation loss: {average_loss}")
        return average_loss

    def train_epoch(self, epoch, is_dry_run: bool =False):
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
            if is_dry_run:
                break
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
