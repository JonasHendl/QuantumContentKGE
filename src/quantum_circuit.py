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
    probabilities_zero_state = probs[:, 0]
    return 2 * probabilities_zero_state - torch.ones(probabilities_zero_state.shape, device="cuda")

weights_wire_range = [*range(1, 5 + 1)]
def strongly_entangling_block_2(features, weights):
    # normalize features with Torch
    features = torch.nn.functional.normalize(features, p=2, dim=1)
    MottonenStatePreparation(features, wires=weights_wire_range)
    qml.RX(weights[0], wires=weights_wire_range[1])
    #qml.StronglyEntanglingLayers(weights, wires=self.weights_wire_range)


dev = qml.device("default.qubit", wires=[*range(0, 5 + 1)])
#@partial(qml.batch_input, argnum=0) #must be 0, the 1 is wrong in the docs
@qml.qnode(dev, interface="torch")
def circuit(inputs, weights) -> ProbabilityMP:
    head, _, tail = inputs
    head_weights, tail_weights = weights
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)
    head = torch.nn.functional.normalize(head, p=2, dim=1)
    tail = torch.nn.functional.normalize(tail, p=2, dim=1)

    qml.ctrl(
        MottonenStatePreparation(head, wires=weights_wire_range),
        control=ancilla_qubit,
        control_values=True,
    ) # TODO check if I have to switch to false, true according to paper. What would the difference be???
    qml.ctrl(
        qml.RX(head_weights[0], wires=weights_wire_range[1]),
        control=ancilla_qubit,
        control_values=True,
    )

    qml.ctrl(MottonenStatePreparation(tail, wires=weights_wire_range), control=ancilla_qubit, control_values=False)
    qml.ctrl(qml.RX(tail_weights[0], wires=weights_wire_range[1]), control=ancilla_qubit, control_values=False)

    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])

class QuantumSimulation:
    def __init__(self, target_dim_digital: int):
        self.N = int(np.log2(target_dim_digital))
        self.weights_wire_range = [*range(1, 5 + 1)]
        logging.info(f'number of qubits w/o qubit: {self.N}')

        #shape = qml.StronglyEntanglingLayers.shape(n_layers=1, n_wires=self.N)

        #shape = (1, *shape)
        self.head_weights = torch.rand(size=[1], requires_grad=True, device="cuda")
        self.tail_weights = torch.rand(size=[1], requires_grad=True, device="cuda")

    def forward(self, inputs) -> Tensor:
        #q_node = qml.QNode(self.circuit, self.dev, interface="torch")
        #q_node = qml.transforms.broadcast_expand(q_node)
        #q_node = qml.batch_input(q_node, argnum=0)
        expanded_circuit = qml.transforms.broadcast_expand(circuit)
        probs = expanded_circuit(inputs, (self.head_weights, self.tail_weights))
        print(probs)
        print(qml.draw(expanded_circuit)(inputs, (self.head_weights, self.tail_weights)))
        #print(self.head_weights[0])
        print("__________________________")
        prob_spo = calc_prob_spo(probs)
        return prob_spo
