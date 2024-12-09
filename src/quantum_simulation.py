import logging
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from jax import vmap
from jaxlib.xla_extension import ArrayImpl
from pennylane import AmplitudeEmbedding, MottonenStatePreparation, AngleEmbedding
from pennylane.measurements import ProbabilityMP

from src.aggregation_functions import aggregation_fns, no_aggregation
from src.dataclasses import TrainingConfig, create_aggregation_config
from src.init_quantum_weights import identity_initialize_weights, initialization_fns
from src.model_utils import _map_id_to_embedding, _sort_embeddings, ids_to_embeddings
from src.utils import read_json


def calc_prob_spo(probs):
    return 2 * probs[:, 0] - 1


def strongly_entangling_block(features, weights, max_wire):
    features = (features - jnp.mean(features)) / jnp.std(features)
    AmplitudeEmbedding(features, wires=range(1, max_wire + 1))
    qml.StronglyEntanglingLayers(weights, wires=range(1, max_wire + 1))


def normalize_n_sigma_to_2pi(sigmas, x):
    x_centered = x - jnp.mean(x)
    current_std = jnp.std(x_centered)

    # We want n standard deviations to equal 2π
    # So 1 standard deviation should equal 2π/sigma
    target_scale = (2 * jnp.pi) / sigmas
    x_normalized = x_centered * (target_scale / current_std)
    return x_normalized


def efficient_block(features, weights, max_wire):
    features = normalize_n_sigma_to_2pi(6, features)
    AngleEmbedding(features, wires=range(1, max_wire + 1))
    qml.SimplifiedTwoDesign(weights, wires=range(1, max_wire + 1))


def neural_network_block(features, weights, max_wire):
    features = normalize_n_sigma_to_2pi(6, features)
    AngleEmbedding(features, wires=range(1, max_wire + 1))
    qml.CVNeuralNetLayers(weights, wires=range(1, max_wire + 1))


def control(block, features, weights, max_wire, condition=True, ancilla_qubit=[0]):
    qml.ctrl(
        partial(block, features, weights, max_wire),
        control=ancilla_qubit,
        control_values=condition,
    )()


dev = qml.device("default.qubit", wires=[*range(0, 11)])


def _dropout(weights, dropout_rate, rng_keys):
    bernoulli_mean = 1.0 - dropout_rate
    mask = jax.random.bernoulli(rng_keys, p=bernoulli_mean, shape=weights.shape)
    return weights * mask  # Todo: check if I should rotate further / bernoulli_mean


def create_gradient_analyzer(circuit, params, dev):
    """
    Creates functions to analyze gradients of a quantum circuit using JAX.

    Args:
        circuit: PennyLane quantum circuit
        params: Initial parameters
        dev: PennyLane device
    """
    # Create QNode with JAX interface
    qnode = qml.QNode(circuit, dev, interface="jax")

    # Create gradient function using JAX
    grad_fn = jax.grad(qnode)

    def analyze_gradients(params, n_samples=100):
        """
        Analyze gradients by sampling different parameter configurations.
        """
        # Store gradient statistics
        gradient_stats = []

        # Sample parameters around the current point
        for _ in range(n_samples):
            # Add small random perturbation to parameters
            perturbed_params = params + jnp.random.normal(0, 0.1, params.shape)

            # Calculate gradients
            grads = grad_fn(perturbed_params)

            gradient_stats.append(
                {
                    "mean": float(jnp.abs(grads).mean()),
                    "std": float(jnp.std(grads)),
                    "max": float(jnp.abs(grads).max()),
                    "min": float(jnp.abs(grads).min()),
                    "params": list(range(len(grads))),
                }
            )

        return gradient_stats

    def plot_gradient_analysis(gradient_stats):
        """
        Visualize gradient statistics for the quantum circuit.
        """
        plt.figure(figsize=(15, 5))

        # Plot 1: Mean gradient magnitude
        plt.subplot(1, 3, 1)
        means = [stats["mean"] for stats in gradient_stats]
        plt.hist(means, bins=30)
        plt.title("Distribution of Mean Gradient Magnitudes")
        plt.xlabel("Mean Gradient Magnitude")
        plt.ylabel("Count")

        # Plot 2: Parameter-wise gradient distribution
        plt.subplot(1, 3, 2)
        all_grads = []
        for stats in gradient_stats:
            all_grads.append(stats["max"])
        plt.hist(all_grads, bins=30)
        plt.title("Distribution of Maximum Gradients")
        plt.xlabel("Maximum Gradient Magnitude")
        plt.ylabel("Count")

        # Plot 3: Gradient magnitude by parameter index
        plt.subplot(1, 3, 3)
        param_indices = range(len(gradient_stats[0]["params"]))
        mean_grads_by_param = []

        for param_idx in param_indices:
            param_grads = [abs(grad_fn(params)[param_idx]) for _ in range(10)]
            mean_grads_by_param.append(np.mean(param_grads))

        plt.bar(param_indices, mean_grads_by_param)
        plt.title("Mean Gradient Magnitude by Parameter")
        plt.xlabel("Parameter Index")
        plt.ylabel("Mean Gradient Magnitude")

        plt.tight_layout()
        plt.show()

        # Print summary statistics
        print("\nGradient Statistics Summary:")
        print(
            f"Overall mean gradient magnitude: {np.mean([s['mean'] for s in gradient_stats]):.6f}"
        )
        print(
            f"Maximum gradient observed: {max([s['max'] for s in gradient_stats]):.6f}"
        )
        print(
            f"Minimum gradient observed: {min([s['min'] for s in gradient_stats]):.6f}"
        )

    return analyze_gradients, plot_gradient_analysis


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def circuit(inputs, weights, max_wire, rng_keys, dropout=0.0) -> ProbabilityMP:

    weights = _dropout(weights, dropout, rng_keys)

    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

    control(strongly_entangling_block, inputs[0], weights[0:1, ...], max_wire)
    control(
        strongly_entangling_block,
        inputs[1],
        weights[1:2, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def efficient_circuit(
    inputs, weights, max_wire, rng_keys, dropout=0.0
) -> ProbabilityMP:
    weights = _dropout(weights, dropout, rng_keys)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

    control(efficient_block, inputs[0], weights[0:1, ...], max_wire)
    control(
        efficient_block,
        inputs[1],
        weights[1:2, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


@partial(jax.jit, static_argnames=["max_wire"])
@qml.qnode(dev, interface="jax-jit")
def neural_net_circuit_circuit(
    inputs, weights, max_wire, rng_keys, dropout=0.0
) -> ProbabilityMP:
    weights = _dropout(weights, dropout, rng_keys)
    ancilla_qubit = [0]
    qml.Hadamard(wires=ancilla_qubit)

    control(neural_network_block, inputs[0], weights[0:1, ...], max_wire)
    control(
        neural_network_block,
        inputs[1],
        weights[1:2, ...],
        condition=False,
        max_wire=max_wire,
    )
    qml.Hadamard(wires=ancilla_qubit)
    return qml.probs(wires=[0])


@jax.jit
def batched_dot_product(subject_pred, object_):
    # Element-wise multiplication and sum over the 'values' axis
    return jnp.sum(subject_pred * object_, axis=1)


circuit_fns = {
    "strongly_entangling": circuit,
    "efficient": efficient_circuit,
    "neural_net": neural_net_circuit_circuit,
}

def linear(x):
    return x

def exponential(x):
    return 2 ** x

digital_dim_for_qubit =  { "strongly_entangling": exponential, "efficient": linear, "neural_net": linear}

class QuantumSimulation:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self._aggregation_fn = config.aggregation_fn
        self.id_to_entity = jax.device_put(read_json(config.look_up_file["entity"]))
        self.id_to_relation = jax.device_put(read_json(config.look_up_file["relation"]))
        self.id_baseline = config.base_line == "id_baseline"
        self.cosine_base_line = config.base_line == "cosine_base_line"

        self.aggregation_fn = aggregation_fns.get(self._aggregation_fn, no_aggregation)
        self.aggregation_config = create_aggregation_config(config)
        self.circuit = circuit_fns.get(config.circuit_type, circuit)
        self.max_wire = int(
            jnp.round(jnp.log2(config.number_qubits)).astype(jnp.int32)
        )
        initialization_fn = initialization_fns.get(
            config.init_strategy, identity_initialize_weights
        )
        self.weights = self.initialize_head_tail_weights(
            lambda *args, **kwargs: initialization_fn(
                *args, **kwargs, init_type=config.init_distribution
            )
        )

        self.sorted_ids, self.sorted_embeddings = _sort_embeddings(self.id_to_entity)
        self.sorted_relation_ids, self.sorted_relation_embeddings = _sort_embeddings(
            self.id_to_relation
        )

        self.map_entity_id_to_embedding = partial(
            _map_id_to_embedding,
            sorted_ids=self.sorted_ids,
            sorted_embeddings=self.sorted_embeddings,
        )
        self.map_relation_id_to_embedding = partial(
            _map_id_to_embedding,
            sorted_ids=self.sorted_relation_ids,
            sorted_embeddings=self.sorted_relation_embeddings,
        )
        logging.info(
            f"number of qubits w/o ancilla: {self.max_wire}, Target dim: {config.number_qubits}"
        )

    @property
    def serialized_weights(self):
        return self.weights.tolist()

    def initialize_head_tail_weights(self, init_func) -> ArrayImpl:
        weights = init_func(self.config, self.max_wire, key=0)
        if self.config.init_weights_equally:
            tail_weights = head_weights = weights
        else:
            head_weights = weights
            tail_weights = init_func(self.config, self.max_wire, key=1)
        return jnp.concatenate((head_weights, tail_weights))

    def forward(
        self,
        inputs: ArrayImpl,
        weights,
        dropout=0.0,
        is_training: bool = True,
        rng_keys=jax.random.PRNGKey(0),
    ) -> ArrayImpl:
        """Inputs shape batch_size, 3"""

        inputs = ids_to_embeddings(
            inputs, self.map_entity_id_to_embedding, self.map_relation_id_to_embedding
        )

        subject_predicate, object_ = self.aggregation_fn(
            inputs, config=self.aggregation_config
        )

        aggregated_inputs = jnp.stack((subject_predicate, object_), axis=1)
        # aggregated_inputs shape batch_size, 2, number_qubits
        if self.cosine_base_line:
            return batched_dot_product(
                aggregated_inputs[:, 0, :], aggregated_inputs[:, 1, :]
            )

        dropout_keys = jax.random.split(rng_keys, inputs.shape[0])
        expanded_circuit = vmap(self.circuit, in_axes=(0, None, None, 0, None))
        probs = expanded_circuit(
            aggregated_inputs, weights, self.max_wire, dropout_keys, dropout
        )  # if some dim suddenly is not right check here: in_axes=(0, None, None, 0, None))
        return calc_prob_spo(probs)

    """def draw_circuit(self) -> None:
            jax.config.update("jax_enable_x64", True)
            expanded_circuit = vmap(circuit, in_axes=(1, None))
            inputs = (jax.random.uniform(jax.random.PRNGKey(2), (1, self.N**2)),) * 3
            fig, ax = qml.drawer.draw_mpl(
                expanded_circuit,
                style="pennylane",
                expansion_strategy="device",
                show_matrices=True,
            )(inputs, self.get_weights(), self.max_wire)
            fig.savefig("circuit.svg", dpi=600)"""
