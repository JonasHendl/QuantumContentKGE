from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from jax import vmap


def create_quantum_gradient_analyzer(
    quantum_simulation, batch_size=4, learning_rate=0.01
):
    """
    Creates functions to analyze gradients and parameter updates of the quantum simulation circuit.

    Args:
        quantum_simulation: Instance of QuantumSimulation class
        batch_size: Size of batch to analyze
        learning_rate: Learning rate to use for update analysis
    """

    def generate_sample_inputs(key):
        return jax.random.randint(
            key,
            shape=(batch_size, 3),
            minval=0,
            maxval=len(quantum_simulation.sorted_ids),
        )

    def loss_fn(weights, inputs, rng_key):
        return jnp.mean(
            quantum_simulation.forward(
                inputs=inputs,
                weights=weights,
                dropout=0.0,
                is_training=True,
                rng_keys=rng_key,
            )
        )

    grad_fn = jax.grad(loss_fn)

    def get_layer_gradients(grads, weights, analyze_head=True):
        """Extract gradients and update magnitudes for selected layers."""
        if analyze_head:
            layers = grads[0]
            current_weights = weights[0]
            prefix = "head"
        else:
            layers = grads[1]
            current_weights = weights[1]
            prefix = "tail"

        layer_stats = []

        for i in range(len(layers)):
            updates = learning_rate * layers[i]
            relative_update = jnp.abs(updates / (current_weights[i] + 1e-7))

            layer_stats.append(
                {
                    "name": f"{prefix}_layer_{i}",
                    "mean": float(jnp.abs(layers[i]).mean()),
                    "std": float(jnp.std(layers[i])),
                    "max": float(jnp.abs(layers[i]).max()),
                    "min": float(jnp.abs(layers[i]).min()),
                    "mean_update": float(jnp.abs(updates).mean()),
                    "max_update": float(jnp.abs(updates).max()),
                    "mean_relative_update": float(relative_update.mean()),
                    "max_relative_update": float(relative_update.max()),
                }
            )

        return layer_stats

    def analyze_gradients(n_samples=100, analyze_head=True):
        """
        Analyze gradients and parameter updates by sampling different configurations.

        Args:
            n_samples: Number of samples to analyze
            analyze_head: If True, analyze head weights, if False, analyze tail weights
        """
        all_stats = []
        base_key = jax.random.PRNGKey(0)

        for i in range(n_samples):
            key1, key2, base_key = jax.random.split(base_key, 3)
            sample_inputs = generate_sample_inputs(key1)
            grads = grad_fn(quantum_simulation.weights, sample_inputs, key2)

            layer_stats = get_layer_gradients(
                grads, quantum_simulation.weights, analyze_head
            )
            all_stats.append(layer_stats)

        return all_stats

    def plot_gradient_analysis(all_stats, analyze_head=True):
        """
        Visualize gradient and update statistics for selected layers.
        """
        n_layers = len(all_stats[0])
        section = "Head" if analyze_head else "Tail"
        fig = plt.figure(figsize=(15, 12))

        # Plot 1: Layer-wise gradient distribution
        plt.subplot(2, 2, 1)
        layer_means = []
        layer_names = []
        for layer_idx in range(n_layers):
            layer_means.append([stats[layer_idx]["mean"] for stats in all_stats])
            layer_names.append(all_stats[0][layer_idx]["name"])

        plt.boxplot(layer_means, labels=[f"L{i}" for i in range(n_layers)])
        plt.title(f"{section} Gradient Distribution by Layer (lr={learning_rate})")
        plt.yscale("log")
        plt.ylabel("Gradient Magnitude (log scale)")
        plt.xticks(rotation=45)

        # Plot 2: Parameter update magnitudes
        plt.subplot(2, 2, 2)
        update_means = []
        for layer_idx in range(n_layers):
            update_means.append(
                [stats[layer_idx]["mean_update"] for stats in all_stats]
            )

        plt.boxplot(update_means, labels=[f"L{i}" for i in range(n_layers)])
        plt.title(f"{section} Parameter Update Magnitudes")
        plt.yscale("log")
        plt.ylabel("Update Magnitude (log scale)")
        plt.xticks(rotation=45)

        # Plot 3: Relative update magnitudes
        plt.subplot(2, 2, 3)
        relative_updates = []
        for layer_idx in range(n_layers):
            relative_updates.append(
                [stats[layer_idx]["mean_relative_update"] for stats in all_stats]
            )

        plt.boxplot(relative_updates, labels=[f"L{i}" for i in range(n_layers)])
        plt.title(f"{section} Relative Update Magnitudes\n(Update / Parameter Value)")
        plt.yscale("log")
        plt.ylabel("Relative Update Size (log scale)")
        plt.xticks(rotation=45)

        # Plot 4: Update distribution across layers
        plt.subplot(2, 2, 4)
        mean_updates = np.array(
            [
                [stats[layer_idx]["mean_update"] for layer_idx in range(n_layers)]
                for stats in all_stats
            ]
        )
        update_correlation = np.corrcoef(mean_updates.T)

        plt.imshow(update_correlation, cmap="RdBu", vmin=-1, vmax=1)
        plt.colorbar(label="Update Correlation")
        plt.title(f"{section} Layer Update Correlation")
        plt.xlabel("Layer")
        plt.ylabel("Layer")

        plt.tight_layout()
        plt.show()

        # Print detailed statistics
        print(f"\n{section} Layer Statistics (Learning Rate: {learning_rate}):")
        for layer_idx in range(n_layers):
            layer_name = all_stats[0][layer_idx]["name"]
            means = [stats[layer_idx]["mean"] for stats in all_stats]
            updates = [stats[layer_idx]["mean_update"] for stats in all_stats]
            relative_updates = [
                stats[layer_idx]["mean_relative_update"] for stats in all_stats
            ]

            print(f"\n{layer_name}:")
            print(f"  Gradient magnitude: {np.mean(means):.2e} ± {np.std(means):.2e}")
            print(f"  Parameter update: {np.mean(updates):.2e} ± {np.std(updates):.2e}")
            print(
                f"  Relative update: {np.mean(relative_updates):.2%} ± {np.std(relative_updates):.2%}"
            )

            # Check for potential issues
            if np.mean(updates) < 1e-7:
                print(f"  WARNING: Very small parameter updates in {layer_name}")
            if np.mean(relative_updates) > 0.1:
                print(
                    f"  WARNING: Large relative updates in {layer_name} might cause instability"
                )
            if np.mean(relative_updates) < 1e-4:
                print(
                    f"  WARNING: Very small relative updates in {layer_name} might slow learning"
                )

    return analyze_gradients, plot_gradient_analysis


from src.hpo_objective import init_training_config, suggest_max_params
from src.quantum_training import QuantumSimulation

# load search space yaml
from src.utils import load_search_space

search_space = load_search_space("gradient_analysis.yaml")
params = suggest_max_params(search_space)
config = init_training_config(search_space, params)
quantum_sim = QuantumSimulation(config)
analyze_gradients, plot_gradient_analysis = create_quantum_gradient_analyzer(
    quantum_sim,
    learning_rate=config.learning_rate,  # Adjust to match your actual learning rate
)
# Run the analysis
head_stats = analyze_gradients(n_samples=100, analyze_head=True)
plot_gradient_analysis(head_stats, analyze_head=True)

# Analyze tail weights
tail_stats = analyze_gradients(n_samples=100, analyze_head=False)
plot_gradient_analysis(tail_stats, analyze_head=False)
