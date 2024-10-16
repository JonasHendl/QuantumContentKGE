import logging
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optuna

from src.data_loaders import CustomTripleDataset, NumpyLoader
from src.dataclasses import TrainingConfig
from src.preprocessing import create_dir_path
from src.quantum_circuit import QuantumSimulation
from src.rank_based_evaluator import rank_eval_pipeline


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

class QuantumTraining:

    def __init__(self, config: TrainingConfig):

        target_dim_digital = config.target_dim_digital
        if config.model == "stacking_quantum":
            target_dim_digital = config.target_dim_digital * 2

        self.model = QuantumSimulation(
            config, target_dim_digital,
        )

        self.optimizer = optax.adam(config.learning_rate)
        self.opt_state = self.optimizer.init(self.model.weights)
        self.cost_fn = loss_fns[config.loss_fn]
        self.config = config
        self.train_loader = self.init_dataloader(self.config.train_path)
        self.val_loader = self.init_dataloader(self.config.val_path)

    def loss_fn(self, weights, inputs, labels):
        predictions = self.model.forward(inputs, weights, self.config.dropout)
        cost = self.cost_fn(predictions, labels)
        return cost

    def validate(self):
        """loop over validation data to calculate loss"""
        loss = []
        for i, data in enumerate(self.val_loader, 0):
            inputs, labels = data
            inputs = jnp.array(inputs)
            predictions = self.model.forward(inputs, self.model.weights, dropout=0.0)
            loss.append(self.cost_fn(predictions, labels))
        average_loss = np.mean(loss)
        print(f"Validation loss: {average_loss}")
        return average_loss

    def train_epoch(self, epoch, trail):
        epoch_loss = []
        for i, data in enumerate(self.train_loader, 0):
            inputs, labels = data
            inputs = jnp.array(inputs)
            weights = self.model.weights
            loss, grads = jax.value_and_grad(self.loss_fn)(weights, inputs, labels)

            updates, self.opt_state = self.optimizer.update(
                grads, self.opt_state, weights
            )

            self.model.weights = optax.apply_updates(weights, updates)

            epoch_loss.append(loss)
        print(f"Epoch {epoch} loss: {np.mean(epoch_loss)}")

    def report_rank_based_metrics(self, trial, final_eval=False):
        if final_eval:
            metrics = rank_eval_pipeline(
                self.model, self.config.test_path, [self.config.train_path, self.config.val_path]
            )
            logging.info(f"Final metrics: {metrics}")
            return metrics
        else:
            metrics = rank_eval_pipeline(
                self.model, self.config.val_path, [self.config.train_path]
            )
        logging.info(f"Metrics: {metrics}")
        trial.set_user_attr("MR", metrics["MR"])
        trial.set_user_attr("MRR", metrics["MRR"])
        trial.set_user_attr("Hits@1", metrics["Hits@1"])
        trial.set_user_attr("Hits@3", metrics["Hits@3"])
        trial.set_user_attr("Hits@10", metrics["Hits@10"])
        return metrics
    def init_dataloader(self, path):
        data = CustomTripleDataset(data_path=path)
        return NumpyLoader(data, self.config.batch_size, shuffle=True)


def objective(trial, search_space):
    exponent_target_dim_digital = trial.suggest_int(
        "target_dim_digital",
        search_space.target_dim_digital_low,
        search_space.target_dim_digital_high,
    )
    target_dim_digital = 2**exponent_target_dim_digital
    strongly_entangling_layers = trial.suggest_int(
        "strongly_entangling_layers",
        search_space.strongly_entangling_layers_low,
        search_space.strongly_entangling_layers_high,
    )
    exponent_batch_size = trial.suggest_int(
        "batch_size", search_space.batch_size_low, search_space.batch_size_high
    )
    batch_size = 2**exponent_batch_size
    learning_rate = trial.suggest_float(
        "learning_rate",
        search_space.learning_rate_low,
        search_space.learning_rate_high,
        log=True,
    )
    dropout = trial.suggest_float(
        "dropout", search_space.dropout_low, search_space.dropout_high
    )

    loss_fn = trial.suggest_categorical("loss_fn", search_space.loss_fn)
    dir_path = create_dir_path(search_space, target_dim_digital)
    config = TrainingConfig(
        target_dim_digital=target_dim_digital,
        strongly_entangling_layers=strongly_entangling_layers,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=search_space.epochs,
        train_path=os.path.join(dir_path, "train.npy"),
        val_path=os.path.join(dir_path, "valid.npy"),
        test_path=os.path.join(dir_path, "test.npy"),
        weights_path="best_weights.npy",
        dropout=dropout,
        loss_fn=loss_fn,
        model=search_space.model,
        init_weights_equally=search_space.init_weights_equally,
        percentage_subject_predicate=search_space.percentage_subject_predicate,
    )

    trainer = QuantumTraining(config)
    best_intermediate_value = 2
    for epoch in range(trainer.config.epochs):
        trainer.train_epoch(epoch, trial)
        if eval_epoch(epoch, max_epoch=trainer.config.epochs-1):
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
