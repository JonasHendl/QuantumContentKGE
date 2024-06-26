import numpy as np
import pandas as pd
import pennylane as qml
from typing import List, Tuple

from pennylane import CVNeuralNetLayers
from functools import partial
from src.preprocessing import ModellingConfig
import torch
from pennylane.templates import AmplitudeEmbedding


embedded_triple = Tuple[np.ndarray, np.ndarray, np.ndarray]

class CustomTripleLoader:
    def __init__(self, data_path: str) -> None:
        self.data = np.load(data_path)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(
        self, idx: int
    ) -> Tuple[embedded_triple, int]:
        embedding_length = int((self.data.shape[1] - 1) / 3)
        head, relation, tail = (
            self.data[idx, 0:embedding_length],
            self.data[idx, embedding_length : embedding_length * 2],
            self.data[idx, embedding_length * 2 : embedding_length * 3],
        )
        return (head, relation, tail), self.data[idx, -1]


class QuantumSimulation:
    def __init__(self, head, tail, config: ModellingConfig):
        self.head = (
            torch.from_numpy(head).to("cuda").requires_grad_(False)
        )  # refactor to use trianloader
        self.tail = torch.from_numpy(tail).to("cuda").requires_grad_(False)
        self.N = int(np.log2(config.target_dim_digital))
        self.full_wire_range = [*range(1, self.N + 1)]
        self.dev = qml.device("default.qubit", wires=self.full_wire_range)
        shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=self.N)
        self.head_weights = torch.rand(size=shape, requires_grad=True)
        self.tail_weights = torch.rand(size=shape, requires_grad=True)
        self.kappa = 1

        self.opt = torch.optim.Adam([self.weights], lr=0.1)
        self.steps = 200

        print("number of qubits:", self.N)

    def strongly_entangling_block(self, features, weights):
        AmplitudeEmbedding(
            features=features, wires=self.full_wire_range, normalize=True
        )
        qml.StronglyEntanglingLayers(weights, wires=self.full_wire_range)

    def circuit(self, head, tail, weights) -> qml.measurements.ExpectationMP:
        ancilla_qubit = 0
        qml.Hadamard(wires=ancilla_qubit)
        qml.ctrl(
            partial(
                self.strongly_entangling_block, features=head, weights=self.head_weights
            ),
            control=[ancilla_qubit],
            control_values=False,
        )()
        qml.ctrl(
            partial(
                self.strongly_entangling_block, features=tail, weights=self.tail_weights
            ),
            control=[ancilla_qubit],
            control_values=True,
        )()

        qml.Hadamard(wires=ancilla_qubit)
        return qml.expval(qml.PauliZ((ancilla_qubit)))

    def forward(self, triple) -> torch.FloatTensor:
        q_node = qml.QNode(self.circuit, self.dev, interface="torch")
        return qml.transforms.broadcast_expand(q_node)


class QuantumTraining:
    def cost_fn(self, prediction, ground_truth) -> torch.FloatTensor:
        return torch.abs(prediction - ground_truth) ** (2 * self.kappa)

    def training_loop(self):
        for epoch in range(2):  # loop over the dataset multiple times

            running_loss = 0.0
            for i, data in enumerate(trainloader, 0):
                # get the inputs; data is a list of [inputs, labels]
                inputs, labels = data

                # zero the parameter gradients
                self.opt.zero_grad()

                # forward + backward + optimize
                outputs = self.forward()
                loss = self.cost_fn(outputs, labels)
                loss.backward()
                self.opt.step()

                # print statistics
                running_loss += loss.item()
                if i % 2000 == 1999:  # print every 2000 mini-batches
                    print(f"[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}")
                    running_loss = 0.0


"""
    def cost(self, ground_truth: float) -> torch.FloatTensor:
        q_node = qml.QNode(self.circuit, self.dev, interface="torch")
        pred = qml.transforms.broadcast_expand(q_node)
        return (pred - ground_truth) ** (2 * self.kappa)




    def closure(self):
        self.opt.zero_grad()
        loss = self.cost(self.weights)
        loss.backward()
        return loss

    def train(self):
        for i in range(self.steps):
            self.opt.step(self.closure)

"""
