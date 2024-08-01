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
    return 2 * probabilities_zero_state - torch.ones(
        probabilities_zero_state.shape, device="cuda"
    )

def strongly_entangling_block(features, weights, weights_wire_range):
    features = torch.nn.functional.normalize(features, p=2, dim=1)
    MottonenStatePreparation(features, wires=weights_wire_range)
    qml.StronglyEntanglingLayers(weights, wires=weights_wire_range)


dev = qml.device("default.qubit", wires=[*range(0, 5 + 1)])

@qml.qnode(dev, interface="torch")
def circuit(inputs, weights, weights_wire_range) -> ProbabilityMP:
    head, _, tail = inputs
    head_weights, tail_weights = weights
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

    qml.ctrl(
        partial(strongly_entangling_block, head, head_weights, weights_wire_range),
        control=ancilla_qubit,
        control_values=True,
    )()
    # TODO check if I have to switch to false, true according to paper. What would the difference be???

    qml.ctrl(
        partial(strongly_entangling_block, tail, tail_weights, weights_wire_range),
        control=ancilla_qubit,
        control_values=False,
    )()

    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


class QuantumSimulation:
    def __init__(self, target_dim_digital: int):
        self.N = int(np.log2(target_dim_digital))
        logging.info(f"number of qubits w/o qubit: {self.N}")
        self.weights_wire_range = [*range(1, self.N + 1)]

        shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=self.N)

        self.head_weights = torch.rand(size=shape, requires_grad=True, device="cuda")
        self.tail_weights = torch.rand(size=shape, requires_grad=True, device="cuda")

    def forward(self, inputs) -> Tensor:
        expanded_circuit = qml.transforms.broadcast_expand(circuit)
        probs = expanded_circuit(inputs, (self.head_weights, self.tail_weights), self.weights_wire_range)
        #print(probs)
        #print(
        #    qml.draw(expanded_circuit)(inputs, (self.head_weights, self.tail_weights))
       # )
        #print(self.head_weights[0])
        #print("__________________________")
        prob_spo = calc_prob_spo(probs)
        return prob_spo

    def draw_circuit(self) -> None:
        expanded_circuit = qml.transforms.broadcast_expand(circuit)
        inputs = torch.rand(size=(3,  1, 32), device="cuda")
        fig, ax = qml.drawer.draw_mpl(expanded_circuit, decimals=2, style="pennylane",  expansion_strategy="device")(inputs, (self.head_weights, self.tail_weights), self.weights_wire_range)
        fig.savefig("circuit.png")
    def prediction(self, inputs) -> Tensor:
        return self.forward(inputs)
