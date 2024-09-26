import logging
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optuna
from torch.utils.tensorboard import SummaryWriter

from src.data_loaders import CustomTripleDataset, NumpyLoader
from src.dataclasses import TrainingConfig
from src.preprocessing import create_dir_path
from src.quantum_circuit import QuantumSimulation, forward
from src.rank_based_evaluator import rank_eval_pipeline


class QuantumTraining:

    def __init__(self, config):
        self.model = QuantumSimulation(
            config.target_dim_digital, config.strongly_entangling_layers
        )
        self.optimizer = optax.adam(config.learning_rate)
        self.opt_state = self.optimizer.init(self.model.get_weights())
        self.kappa = 1
        self.config = config
        self.train_loader = self.init_dataloader(self.config.train_path)
        self.val_loader = self.init_dataloader(self.config.val_path)
        self.writer = SummaryWriter()

        self.writer.add_hparams(
            {
                "target_dim_digital": config.target_dim_digital,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "epochs": config.epochs,
                "strongly_entangling_layers": config.strongly_entangling_layers,
            },
            {},
        )

    def cost_fn(self, prediction, ground_truth):
        return jnp.mean((prediction - ground_truth) ** (2 * self.kappa))

    def loss_fn(self, weights, features, labels):
        predictions = forward(features, weights, self.model.max_wire)
        return self.cost_fn(predictions, labels)

    def validate(self, epoch):
        """loop over validation data to calculate loss"""
        loss = []
        for i, data in enumerate(self.val_loader, 0):
            inputs, labels = data
            inputs = jnp.array(inputs)
            predictions = forward(inputs, self.model.get_weights(), self.model.max_wire)
            loss.append(self.cost_fn(predictions, labels))
        average_loss = np.mean(loss)
        print(f"Validation loss: {average_loss}")
        self.writer.add_scalar("Loss/val", average_loss, epoch)
        return average_loss

    def train_epoch(self, epoch):
        epoch_loss = []
        for i, data in enumerate(self.train_loader, 0):
            features, labels = data
            features = jnp.array(features)
            weights = self.model.get_weights()
            loss, grads = jax.value_and_grad(self.loss_fn)(weights, features, labels)
            updates, self.opt_state = self.optimizer.update(
                grads, self.opt_state, weights
            )
            weights = optax.apply_updates(weights, updates)
            self.model.set_weights(weights)
            epoch_loss.append(loss)
        print(f"Epoch {epoch} loss: {np.mean(epoch_loss)}")
        self.writer.add_scalar("EpochLoss/train", np.mean(epoch_loss), epoch)

    def finish_training(self, validation_loss=2):
        weights = self.model.get_weights()
        np.save("weights.npy", weights)  # TODO: add trial name

        if validation_loss < 0.95:
            metrics = rank_eval_pipeline(
                self.model, self.config.train_path, [self.config.val_path]
            )
            logging.info(f"Metrics: {metrics}")
            self.writer.add_scalar("Metrics/MeanRank", metrics["mean_rank"], 0)
            self.writer.add_scalar(
                "Metrics/MeanReciprocalRank", metrics["mean_reciprocal_rank"], 0
            )
            self.writer.add_scalar("Metrics/HitsAt1", metrics["hits_at_1"], 0)
            self.writer.add_scalar("Metrics/HitsAt3", metrics["hits_at_3"], 0)
            self.writer.add_scalar("Metrics/HitsAt10", metrics["hits_at_10"], 0)
        self.writer.close()
        print("Finished Training")

    def init_dataloader(self, path):
        data = CustomTripleDataset(data_path=path)
        return NumpyLoader(data, self.config.batch_size, shuffle=True)

    def training_loop(self):
        for epoch in range(self.config.epochs):
            self.train_epoch(epoch)
        self.finish_training()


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
    dir_path = create_dir_path(search_space, target_dim_digital)
    config = TrainingConfig(
        target_dim_digital=target_dim_digital,
        strongly_entangling_layers=strongly_entangling_layers,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=search_space.epochs,
        train_path=os.path.join(dir_path, "train.npy"),
        val_path=os.path.join(dir_path, "valid.npy"),
    )

    trainer = QuantumTraining(config)

    for epoch in range(trainer.config.epochs):
        trainer.train_epoch(epoch)
        intermediate_value = trainer.validate(epoch)
        trial.report(intermediate_value, epoch)

        if trial.should_prune():
            trainer.finish_training(intermediate_value)
            raise optuna.TrialPruned()

    trainer.finish_training(intermediate_value)
    return trainer.validate(trainer.config.epochs - 1)
