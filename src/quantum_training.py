import logging
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from pykeen.datasets import get_dataset

from src.dataclasses import TrainingConfig, loss_fns
from src.neural_baseline import NeuralBaseline, NewNeuralBaseline
from src.quantum_simulation import QuantumSimulation
from src.rank_based_evaluator import rank_eval_pipeline
from src.utils import corrupt_triples, check_for_leakage

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
import logging


# @profile_memory(threshold_percentage=20)
def dry_run_trial(config) -> float:
    trainer = QuantumTraining(config)
    metrics, _, _ = rank_eval_pipeline(
        trainer.model,
        trainer.kg,
        n_triples=5,
        n_evaluation_entities=5,
        batch_size=5000,
    )
    starting_time = time.time()
    logging.info("Dry run training starting ...")
    _ = trainer.train_epoch(1, is_dry_run=True)
    """head_mu = trainer.model.aggregated_inputs[:, 0, :].mean()
    tail_mu = trainer.model.aggregated_inputs[:, 1, :].mean()
    head_sigma = trainer.model.aggregated_inputs[:, 0, :].std()
    tail_sigma = trainer.model.aggregated_inputs[:, 1, :].std()
    head_max = trainer.model.aggregated_inputs[:, 0, :].max()
    tail_max = trainer.model.aggregated_inputs[:, 1, :].max()
    logging.info(f"Head mu: {head_mu}, Tail mu: {tail_mu}")
    logging.info(f"Head sigma: {head_sigma}, Tail sigma: {tail_sigma}")
    logging.info(f"Head max: {head_max}, Tail max: {tail_max}")"""
    logging.info("Dry run training complete!")
    logging.info(f"Time taken for dry run: {time.time() - starting_time}")
    starting_time = time.time()


    logging.info(f"Time taken for eval: {time.time() - starting_time}")
    logging.info(f"Mean Rank:  {metrics['MR']}!")
    return metrics["MR"]

def calc_progressive_eval_target_value(times_triples_sampled, intermediate_value):
    # 1 + 1/2 = 1.5
    # 1 + 1/3 = 1.33
    # it can never be 1 +1/1 because if intermediate_value = 1, we sample more triples
    return times_triples_sampled + 1/intermediate_value

def run_trial(trial, config):
    trainer = QuantumTraining(config)
    best_intermediate_value = intermediate_value = 20000
    target = 0
    stop_study = False
    trial.set_user_attr("training_config", config.model_dump())
    best_times_triples_sampled = times_triples_sampled = 0
    for epoch in range(trainer.config.epochs):
        train_loss = trainer.train_epoch(epoch)
        trial.set_user_attr(f"train_loss_{epoch}", train_loss)
        # if eval_epoch(epoch, max_epoch=trainer.config.epochs - 1):
        if epoch % 5 == 0:
            _metrics, times_triples_sampled, stop_study = rank_eval_pipeline(
                trainer.model,
                trainer.kg,
                n_triples=200,
                n_evaluation_entities=config.n_eval_entities,
            )
            target = calc_progressive_eval_target_value(times_triples_sampled, intermediate_value)
            trainer.report_rank_based_metrics("train", trial, _metrics)
            intermediate_value = _metrics["MR"]
            logging.info(f"target: {target}")
            trainer.report_rank_based_metrics("eval", trial, _metrics)

        trial.report(target, epoch)
        if best_times_triples_sampled < times_triples_sampled or (intermediate_value < best_intermediate_value and best_times_triples_sampled == times_triples_sampled):
            #case 1: we scored MR=1 for more triples than before
            #case 2: we scored better MR than before for the same number of triples
            best_intermediate_value = intermediate_value
            trial.set_user_attr(
                "best_intermediate_value", (best_intermediate_value, epoch)
            )
            trial.set_user_attr("target_value", calc_progressive_eval_target_value(times_triples_sampled, intermediate_value))
            best_times_triples_sampled = times_triples_sampled
            trial.set_user_attr("best_times_triples_sampled", best_times_triples_sampled)
            trial.set_user_attr("best_weights", trainer.model.serialized_weights)
            logging.info(f"Number of times new triples sampled: {times_triples_sampled}")
            trainer.report_rank_based_metrics("best", trial, _metrics)
            if stop_study:
                logging.info("Stopping study, because perfect score achieved!")
                trial.study.set_user_attr('perfect_on_eval', True)
                trial.study.stop()


        if trial.should_prune():
            return calc_progressive_eval_target_value(best_times_triples_sampled, best_intermediate_value)  # pretend trials did complete to optuna
    return calc_progressive_eval_target_value(best_times_triples_sampled, best_intermediate_value)


def generate_batches(data, batch_size):
    for i in range(0, data.shape[0], batch_size):
        yield jnp.array(data[i : i + batch_size])



class QuantumTraining:
    def __init__(self, config: TrainingConfig):
        torch.cuda.empty_cache()
        logging.info(f"Starting training with config: {config}")

        if config.model in ["neural_baseline"]:
            self.model = NeuralBaseline(config)
        elif config.model in ["new_neural_baseline"]:
            self.model = NewNeuralBaseline(config)

        else:
            self.model = QuantumSimulation(
                config,
            )
        self.model.initial_weights = self.model.weights
        self.optimizer = optax.adam(config.learning_rate)
        self.opt_state = self.optimizer.init(self.model.weights)
        self.cost_fn = loss_fns[config.loss_fn]
        self.config = config

        dataset = get_dataset(dataset=config.data_set_name)
        self.kg = dataset
        self.train_data = dataset.training.mapped_triples
        self.valid_data = dataset.validation.mapped_triples

        self.rng_key = jax.random.PRNGKey(0)

    def loss_fn(self, weights, inputs, labels, batch_key):
        predictions = self.model.forward(
            inputs, weights, self.config.dropout, rng_keys=batch_key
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

    def train_epoch(self, epoch, is_dry_run: bool = False) -> float:
        epoch_loss = []
        #weights_changed = np.equal(self.model.weights[0], self.model.initial_weights[0])
        #any_false = jnp.any(weights_changed == False)
        #logging.info(f"weights changed: {any_false}")
        data = corrupt_triples(self.train_data, self.config)
        batches = generate_batches(data, self.config.batch_size)
        # _ = check_for_leakage(self.kg.testing.mapped_triples, data)

        micro_bs = self.config.micro_batch_size

        for batch in batches:
            batch = jax.device_put(batch)
            inputs, labels = batch[:, :-1], batch[:, -1]
            weights = self.model.weights

            if micro_bs is None or micro_bs >= inputs.shape[0]:
                # Original path: single forward/backward over the full batch
                self.rng_key, batch_key = jax.random.split(self.rng_key)
                loss, grads = jax.value_and_grad(self.loss_fn)(
                    weights, inputs, labels, batch_key
                )
            else:
                # Gradient accumulation over micro-batches
                n_micro = math.ceil(inputs.shape[0] / micro_bs)
                accumulated_grads = jax.tree.map(jnp.zeros_like, weights)
                total_loss = 0.0

                for mb_idx in range(n_micro):
                    start = mb_idx * micro_bs
                    end = min(start + micro_bs, inputs.shape[0])
                    mb_inputs = inputs[start:end]
                    mb_labels = labels[start:end]
                    self.rng_key, mb_key = jax.random.split(self.rng_key)

                    mb_loss, mb_grads = jax.value_and_grad(self.loss_fn)(
                        weights, mb_inputs, mb_labels, mb_key
                    )
                    accumulated_grads = jax.tree.map(
                        lambda a, g: a + g / n_micro, accumulated_grads, mb_grads
                    )
                    total_loss += mb_loss / n_micro

                loss = total_loss
                grads = accumulated_grads

            updates, self.opt_state = self.optimizer.update(
                grads, self.opt_state, weights
            )
            self.model.weights = optax.apply_updates(weights, updates)

            epoch_loss.append(loss)
            if is_dry_run:
                break
        logging.info(f"Epoch {epoch}  Train loss: {np.mean(epoch_loss)}")
        #check if weights are updated compared to self.model.initial_weights
        #weights_changed = np.equal(self.model.weights[0], self.model.initial_weights[0])
        #any_false = jnp.any(weights_changed == False)
       # logging.info(f"weights changed: {any_false}")
        return float(np.mean(epoch_loss))

    def report_rank_based_metrics(self, train_eval_best, trial, metrics):
        logging.info(f"Metrics: {metrics}")
        trial.set_user_attr(f"{train_eval_best}_MR", metrics["MR"])
        trial.set_user_attr(f"{train_eval_best}_MRR", metrics["MRR"])
        trial.set_user_attr(f"{train_eval_best}_Hits@1", metrics["Hits@1"])
        trial.set_user_attr(f"{train_eval_best}_Hits@3", metrics["Hits@3"])
        trial.set_user_attr(f"{train_eval_best}_Hits@10", metrics["Hits@10"])
        return metrics
