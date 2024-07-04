from typing import List, Tuple

import numpy as np
import pennylane as qml

from src.preprocessing import PreprocessingConfig


class QuantumSimulation:
    def __init__(self, head, tail, config: PreprocessingConfig):
        self.head = head
        self.tail = tail
        self.N = int(np.log2(config.target_dim_digital))
        self.wires = range(self.N + 1)
        self.dev = qml.device("default.qubit", self.wires)
        self.single_call = len(self.head.shape) == 1
        self.state_demo = False

        print("single triple:", self.single_call)
        print("number of qubits:", self.N)

    def circuit(self) -> qml.measurements.ProbabilityMP:
        ancilla_qubit = 0
        qml.Hadamard(wires=ancilla_qubit)
        qml.ctrl(
            qml.MottonenStatePreparation(
                state_vector=self.head, wires=[*range(1, self.N + 1)]
            ),
            control=[ancilla_qubit],
            control_values=False,
        )
        qml.ctrl(
            qml.MottonenStatePreparation(
                state_vector=self.tail, wires=[*range(1, self.N + 1)]
            ),
            control=[ancilla_qubit],
            control_values=True,
        )
        if self.state_demo:
            return qml.state()

        qml.Hadamard(wires=ancilla_qubit)
        return qml.probs(wires=ancilla_qubit)

    @staticmethod
    def calc_mean_of_dot_product(measurements: List[Tuple[float, float]]) -> float:
        state_different = []
        for triple_evaluation in measurements:
            state_different.append(triple_evaluation[0])
        return np.mean(state_different)

    def run(self):
        q_node = qml.QNode(self.circuit, self.dev)

        if self.single_call:
            measurements = q_node()
        else:
            expanded_circuit = qml.transforms.broadcast_expand(q_node)
            measurements = self.calc_mean_of_dot_product(expanded_circuit())

        print(measurements)
