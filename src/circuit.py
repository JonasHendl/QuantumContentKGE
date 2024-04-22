import qiskit

class quantum_circuit:
    def __init__(self, n_qubits):
        self.n_qubits = n_qubits
        self.circuit = qiskit.QuantumCircuit(n_qubits)
        self.circuit.h(range(n_qubits))
        self.circuit.measure_all()

    def add_gate(self, gate, qubit):
        if gate == 'X':
            self.circuit.x(qubit)
        elif gate == 'Y':
            self.circuit.y(qubit)
        elif gate == 'Z':
            self.circuit.z(qubit)
        elif gate == 'H':
            self.circuit.h(qubit)
        elif gate == 'S':
            self.circuit.s(qubit)
        elif gate == 'T':
            self.circuit.t(qubit)
        elif gate == 'CX':
            self.circuit.cx(qubit[0], qubit[1])
        else:
            print('Invalid gate')

    def get_circuit(self):
        return self.circuit

