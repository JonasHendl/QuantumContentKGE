import logging

from pydantic import BaseModel
from functools import partial
from typing import Tuple

import numpy as np
import pandas as pd
import pennylane as qml
import torch
from pennylane import CVNeuralNetLayers
from pennylane.templates import AmplitudeEmbedding
from torch import Tensor
from torch.utils.data import DataLoader


embedded_triple = Tuple[Tensor, Tensor, Tensor]


class TrainingConfig(BaseModel):
    target_dim_digital: int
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

        head, relation, tail = (
            self.data[idx, 0 : self.embedding_length],
            self.data[idx, self.embedding_length : self.embedding_length * 2],
            self.data[idx, self.embedding_length * 2 : self.embedding_length * 3],
        )
        return (head, relation, tail), self.data[idx, -1]


class QuantumSimulation:
    def __init__(self, config: TrainingConfig):
        self.N = int(np.log2(config.target_dim_digital))
        self.weights_wire_range = [*range(1, self.N + 1)]
        self.dev = qml.device("default.qubit", wires=[*range(0, self.N + 1)])
        logging.info(f'number of qubits w/o qubit: {self.N}')

        shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=self.N)

        # add a batch_dim to shape
        shape = (config.batch_size, *shape)
        self.head_weights = torch.rand(size=shape, requires_grad=True, device="cuda")
        self.tail_weights = torch.rand(size=shape, requires_grad=True, device="cuda")

    def strongly_entangling_block(self, features, weights):
        AmplitudeEmbedding(
            features=features, wires=self.weights_wire_range, normalize=True
        )
        qml.StronglyEntanglingLayers(weights, wires=self.weights_wire_range)

    def circuit(self, head, tail) -> qml.measurements.ExpectationMP:
        ancilla_qubit = [0]
        qml.Hadamard(wires=ancilla_qubit)
        qml.ctrl(
            partial(
                self.strongly_entangling_block, features=head, weights=self.head_weights
            ),
            control=ancilla_qubit,
            control_values=False,
        )()
        qml.ctrl(
            partial(
                self.strongly_entangling_block, features=tail, weights=self.tail_weights
            ),
            control=ancilla_qubit,
            control_values=True,
        )()

        qml.Hadamard(wires=ancilla_qubit)
        return qml.expval(qml.PauliZ(ancilla_qubit))

    def forward(self, head, relation, tail) -> torch.FloatTensor:
        q_node = qml.QNode(self.circuit, self.dev, interface="torch")
        q_node = qml.transforms.broadcast_expand(q_node)
        q_node = qml.batch_params(q_node, all_operations=False)

        return q_node(head, tail)


class QuantumTraining:

    def __init__(
        self,
        model: QuantumSimulation,
        config: TrainingConfig,
    ):
        self.model = model
        self.opt = torch.optim.Adam(
            [model.head_weights, model.tail_weights], lr=config.learning_rate
        )
        self.kappa = 1
        self.config = config
        self.train_loader = self.init_dataloader(self.config.train_path)
        self.val_loader = self.init_dataloader(self.config.val_path)

        torch.set_default_device("cuda")
        torch.cuda.seed_all()

    def cost_fn(self, prediction, ground_truth) -> torch.Tensor:
        return torch.mean(torch.abs(prediction - ground_truth) ** (2 * self.kappa))

    def validate(self):
        pass

    def init_dataloader(self, path: str):
        data = CustomTripleDataset(data_path=path)
        return DataLoader(
            data,
            self.config.batch_size,
            shuffle=True,
            generator=torch.Generator(device="cuda"),
        )

    def training_loop(self):

        for epoch in range(self.config.epochs):  # loop over the dataset multiple times

            running_loss = 0.0
            for i, data in enumerate(self.train_loader, 0):
                # get the inputs; data is a list of [inputs, labels]
                inputs, labels = data

                # zero the parameter gradients
                self.opt.zero_grad()

                # forward + backward + optimize
                outputs = self.model.forward(*inputs)
                loss = self.cost_fn(outputs, labels)
                loss.backward()
                self.opt.step()

                # print statistics
                running_loss += loss.item()
                if i % 2 == 0:  # print every 2000 mini-batches
                    print(f"[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2:.5f}")
                    running_loss = 0.0
                if i % self.config.validation_interval == 0:
                    self.validate()
