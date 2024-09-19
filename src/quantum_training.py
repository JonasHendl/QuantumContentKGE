import logging
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap
from pydantic import BaseModel
from typing import Tuple
import numpy as np
from torch import Tensor
from src.quantum_circuit import QuantumSimulation, forward
import optax
import os

# from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from jax.tree_util import tree_map
from torch.utils import data

embedded_triple = Tuple[
    Tensor, Tensor, Tensor
]  # todo fix typehinting; it is numpy array not torch tensor


def numpy_collate(batch):
    return tree_map(np.asarray, data.default_collate(batch))


class NumpyLoader(data.DataLoader):
    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=False,
        sampler=None,
        batch_sampler=None,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        timeout=0,
        worker_init_fn=None,
    ):
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=numpy_collate,
            pin_memory=pin_memory,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
        )


class TrainingConfig(BaseModel):
    target_dim_digital: int
    strongly_entangling_layers: int
    batch_size: int
    learning_rate: float
    epochs: int
    train_path: str
    val_path: str
    validation_interval: int


class CustomTripleDataset:
    def __init__(self, data_path: str) -> None:
        data = np.load(data_path)
        self.data = np.array(data, dtype=jnp.float32)
        self.embedding_length = (self.data.shape[1] - 1) // 3
        logging.info(f"embedding length: {self.embedding_length}")

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[embedded_triple, Tensor]:

        (
            head,
            relation,
            tail,
        ) = (  # this should already by a tensor of shape (3, embedding_length) TODO: check
            self.data[idx, 0 : self.embedding_length],
            self.data[idx, self.embedding_length : self.embedding_length * 2],
            self.data[idx, self.embedding_length * 2 : self.embedding_length * 3],
        )
        return (head, relation, tail), self.data[idx, -1]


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
                "validation_interval": config.validation_interval,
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

    def train_epoch(self, epoch):
        epoch_loss = []
        for i, data in enumerate(self.train_loader, 0):
            features, labels = data
            features = jnp.array(features)
            # grad_fn = jax.grad(self.loss_fn)
            weights = self.model.get_weights()
            # print(weights[0].shape, features[0].shape, labels.shape)
            loss, grads = jax.value_and_grad(self.loss_fn)(weights, features, labels)
            updates, self.opt_state = self.optimizer.update(
                grads, self.opt_state, weights
            )
            weights = optax.apply_updates(weights, updates)
            self.model.set_weights(weights)
            epoch_loss.append(loss)
            n = 8
            """if i % n == 0 and i != 0:
                print(
                    f"[{epoch + 1}, datapoint-{i * self.config.batch_size + 1:5d}] loss: {np.mean(epoch_loss):.5f}"
                )"""
        print(f"Epoch {epoch} loss: {np.mean(epoch_loss)}")
        self.writer.add_scalar("EpochLoss/train", np.mean(epoch_loss), epoch)

    def finish_training(self):
        weights = self.model.get_weights()
        np.save("head_weights.npy", weights[0])
        np.save("tail_weights.npy", weights[1])
        self.writer.close()
        print("Finished Training")

    def init_dataloader(self, path):
        data = CustomTripleDataset(data_path=path)
        return NumpyLoader(data, self.config.batch_size, shuffle=True)

    def training_loop(self):
        for epoch in range(self.config.epochs):
            self.train_epoch(epoch)
            if epoch % self.config.validation_interval == 0:
                pass
                self.validate(epoch)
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
    learning_rate = trial.suggest_loguniform(
        "learning_rate", search_space.learning_rate_low, search_space.learning_rate_high
    )
    epochs = trial.suggest_int("epochs", search_space.epochs_low, search_space.epochs_high)
    data_folder = search_space.data_folder
    config = TrainingConfig(
        target_dim_digital=target_dim_digital,
        strongly_entangling_layers=strongly_entangling_layers,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=epochs,
        train_path=os.path.join(data_folder, str(target_dim_digital), "train" + ".npy"),
        val_path=os.path.join(data_folder, str(target_dim_digital), "valid" + ".npy"),
        validation_interval=search_space.validation_interval,
    )

    trainer = QuantumTraining(config)
    trainer.training_loop()
    return trainer.validate(epochs - 1)
