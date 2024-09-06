import logging
from pydantic import BaseModel
from typing import Tuple
import numpy as np
import torch
from src.quantum_circuit import QuantumSimulation
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


embedded_triple = Tuple[Tensor, Tensor, Tensor]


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
        self.data = torch.from_numpy(data).to("cuda").requires_grad_(False)
        self.embedding_length = int((self.data.shape[1] - 1) / 3)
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

    def __init__(
        self,
        config: TrainingConfig,
    ):
        self.model = QuantumSimulation(config.target_dim_digital, config.strongly_entangling_layers)
        self.opt = torch.optim.Adam(
            [self.model.head_weights, self.model.tail_weights], lr=config.learning_rate
        )
        self.kappa = 1
        self.config = config
        self.train_loader = self.init_dataloader(self.config.train_path)
        self.val_loader = self.init_dataloader(self.config.val_path)
        self.writer = SummaryWriter()

        torch.set_default_device("cuda")
        torch.cuda.seed_all()

        self.writer.add_hparams(
            {
                'target_dim_digital': config.target_dim_digital,
                'batch_size': config.batch_size,
                'learning_rate': config.learning_rate,
                'epochs': config.epochs,
                'validation_interval': config.validation_interval,
                'strongly_entangling_layers': config.strongly_entangling_layers
            },
            {}
        )

    def cost_fn(self, prediction, ground_truth) -> torch.Tensor:
        return torch.mean(torch.abs(prediction - ground_truth) ** (2 * self.kappa))

    def validate(self, epoch: int):
        """loop over validation data to calculate loss"""
        loss = 0
        for i, data in enumerate(self.val_loader, 0):
            inputs, labels = data
            outputs = self.model.forward(inputs)
            loss += self.cost_fn(outputs, labels)
        total_loss = loss / len(self.val_loader)
        print(f"Validation loss: {loss / len(self.val_loader)}")
        self.writer.add_scalar("Loss/val", total_loss, epoch)
        # calculate validation loss
        # calculate MR, MRR, HITS@1, HITS@3, HITS@10

    def mean_rank(self, prediction, ground_truth) -> float:
        """Calculate the mean rank of the predictions"""
        pass

    # TODO: implement validation metrics
    def train_epoch(self, epoch: int):
        running_loss = 0.0
        for i, data in enumerate(self.train_loader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data

            # zero the parameter gradients
            self.opt.zero_grad()

            # forward + backward + optimize
            outputs = self.model.forward(inputs)

            # assert outputs.shape == labels.shape
            # assert inputs[0].shape == outputs.shape
            loss = self.cost_fn(outputs, labels)
            loss.backward()
            self.opt.step()

            # print statistics
            running_loss += loss.item()

            n = 4
            avg_running_loss = running_loss / (i+1)
            if i % n == 0 and i != 0:  # print every n mini-batches

                print(
                    f"[{epoch + 1}, datapoint-{i*self.config.batch_size + 1:5d}] loss: {avg_running_loss:.5f}"
                )
        self.writer.add_scalar("EpochLoss/train", avg_running_loss, epoch)

    def finish_training(self):
        torch.save(self.model.head_weights, "head_weights.pth")
        torch.save(self.model.tail_weights, "tail_weights.pth")
        self.writer.close()
        print("Finished Training")

    def init_dataloader(self, path: str):
        data = CustomTripleDataset(data_path=path)
        return DataLoader(
            data,
            self.config.batch_size,
            shuffle=True,
            generator=torch.Generator(device="cuda"),
        )

    def training_loop(self):
        for epoch in range(self.config.epochs):  # loop over the dataset for each epoch
            self.train_epoch(epoch)
            if epoch % self.config.validation_interval == 0:
                self.validate(epoch)
        self.finish_training()