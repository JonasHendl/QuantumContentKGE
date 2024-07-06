from functools import partial
import logging
from pennylane.measurements import ProbabilityMP
import numpy as np
import pennylane as qml
from pennylane import CVNeuralNetLayers
from pennylane.templates import AmplitudeEmbedding, MottonenStatePreparation
from pennylane import StatePrep
from torch import Tensor
import torch

def calc_prob_spo(probs: Tensor) -> Tensor:
    probabilities_zero_state = probs[0]
    return 2*probabilities_zero_state - torch.zeros(probabilities_zero_state.shape, device="cuda")


    def strongly_entangling_block(self, features, weights):
        AmplitudeEmbedding(
            features=features, wires=self.weights_wire_range, normalize=True
        )
        qml.StronglyEntanglingLayers(weights, wires=self.weights_wire_range)

    def strongly_entangling_block_2(self, features, weights):
        #normalize features with Torch
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        MottonenStatePreparation(features, wires=self.weights_wire_range)
        qml.StronglyEntanglingLayers(weights, wires=self.weights_wire_range)

    def simple_circuit(self, inputs, weights) -> ProbabilityMP:
        head, _, tail = inputs
        head_weights, tail_weights = weights
        qml.Hadamard(wires=[0])
        qml.RX(head[0][0], wires=[0])
        qml.RX(head_weights[1][0], wires=[0])
        return qml.probs(wires=0)
    def circuit(self, inputs, weights) -> ProbabilityMP:
        head, _, tail = inputs
        head_weights, tail_weights = weights
        ancilla_qubit = [0]
        self.strongly_entangling_block_2(head, head_weights)
        """qml.Hadamard(wires=ancilla_qubit)
        qml.ctrl(
            partial(
                self.strongly_entangling_block_2, features=head, weights=head_weights
            ),
            control=ancilla_qubit,
            control_values=False,
        )()
        qml.ctrl(
            partial(
                self.strongly_entangling_block_2, features=tail, weights=tail_weights
            ),
            control=ancilla_qubit,
            control_values=True,
        )()

        qml.Hadamard(wires=ancilla_qubit)"""
        return qml.probs(wires=ancilla_qubit)
         #qml.expval(qml.PauliZ(ancilla_qubit))
class QuantumSimulation:
    def __init__(self, batch_size: int, target_dim_digital: int):
        self.N = int(np.log2(target_dim_digital))
        self.weights_wire_range = [*range(1, self.N + 1)]
        self.dev = qml.device("default.qubit", wires=[*range(0, self.N + 1)])
        logging.info(f'number of qubits w/o qubit: {self.N}')

        shape = qml.StronglyEntanglingLayers.shape(n_layers=1, n_wires=self.N)

        shape = (batch_size, *shape)
        self.head_weights = torch.rand(size=shape, requires_grad=True, device="cuda")
        self.tail_weights = torch.rand(size=shape, requires_grad=True, device="cuda")




    def forward(self, inputs) -> torch.FloatTensor:
        q_node = qml.QNode(self.circuit, self.dev, interface="torch")
        #q_node = qml.transforms.broadcast_expand(q_node)
        q_node = qml.batch_input(q_node, argnum=0)
        probs = q_node(inputs, (self.head_weights, self.tail_weights))
        prob_spo = calc_prob_spo(probs)
        return prob_spo
