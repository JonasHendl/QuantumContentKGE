"""
Profile the PennyLane-based quantum circuit training pipeline.
Run this BEFORE migrating to pure JAX to establish a baseline.

Usage:
    python profile_pennylane.py [search_space_path]

Results are saved to profiling_results/pennylane_baseline/
"""
import argparse
import json
import logging
import time

import jax
import warnings
warnings.filterwarnings('ignore')
jax.config.update("jax_enable_x64", False)

import jax.numpy as jnp
import numpy as np
import os

from src.hpo_objective import init_training_config, suggest_max_params
from src.quantum_training import QuantumTraining, generate_batches, dry_run_trial
from src.utils import load_search_space, create_directories, corrupt_triples

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

RESULTS_DIR = "profiling_results/pennylane_baseline"


def profile_training_step(trainer, data, n_warmup=2, n_timed=10):
    """Profile individual training steps, separating JIT warmup from steady-state."""
    batches = list(generate_batches(data, trainer.config.batch_size))
    if not batches:
        raise ValueError("No batches generated from data")

    batch = jax.device_put(batches[0])
    inputs, labels = batch[:, :-1], batch[:, -1]
    weights = trainer.model.weights

    # --- Warmup (includes JIT compilation) ---
    warmup_times = []
    for i in range(n_warmup):
        trainer.rng_key, batch_key = jax.random.split(trainer.rng_key)
        t0 = time.perf_counter()
        loss, grads = jax.value_and_grad(trainer.loss_fn)(weights, inputs, labels, batch_key)
        jax.block_until_ready(loss)
        jax.block_until_ready(grads)
        warmup_times.append(time.perf_counter() - t0)
        logging.info(f"  Warmup step {i}: {warmup_times[-1]:.4f}s")

    # --- Timed runs (JIT cache is warm) ---
    step_times = []
    for i in range(n_timed):
        trainer.rng_key, batch_key = jax.random.split(trainer.rng_key)
        t0 = time.perf_counter()
        loss, grads = jax.value_and_grad(trainer.loss_fn)(weights, inputs, labels, batch_key)
        jax.block_until_ready(loss)
        jax.block_until_ready(grads)
        step_times.append(time.perf_counter() - t0)

    return {
        "warmup_times_s": warmup_times,
        "step_times_s": step_times,
        "mean_step_s": float(np.mean(step_times)),
        "std_step_s": float(np.std(step_times)),
        "min_step_s": float(np.min(step_times)),
        "jit_compilation_s": float(warmup_times[0]),
    }


def profile_forward_only(trainer, data, n_timed=20):
    """Profile forward pass without gradient computation."""
    batches = list(generate_batches(data, trainer.config.batch_size))
    batch = jax.device_put(batches[0])
    inputs, labels = batch[:, :-1], batch[:, -1]
    weights = trainer.model.weights

    # Warmup
    preds = trainer.model.forward(inputs, weights, dropout=0.0)
    jax.block_until_ready(preds)

    forward_times = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        preds = trainer.model.forward(inputs, weights, dropout=0.0)
        jax.block_until_ready(preds)
        forward_times.append(time.perf_counter() - t0)

    return {
        "forward_times_s": forward_times,
        "mean_forward_s": float(np.mean(forward_times)),
        "std_forward_s": float(np.std(forward_times)),
    }


def profile_full_epoch(trainer):
    """Profile a full training epoch."""
    t0 = time.perf_counter()
    loss = trainer.train_epoch(0)
    elapsed = time.perf_counter() - t0
    return {
        "epoch_time_s": elapsed,
        "epoch_loss": float(loss),
    }


def get_memory_info():
    """Get JAX device memory stats if available."""
    try:
        device = jax.devices()[0]
        stats = device.memory_stats()
        return {
            "peak_bytes_in_use": stats.get("peak_bytes_in_use", None),
            "bytes_in_use": stats.get("bytes_in_use", None),
            "device_kind": str(device.device_kind),
            "device_name": str(device),
        }
    except Exception:
        return {
            "device_kind": str(jax.devices()[0].device_kind),
            "device_name": str(jax.devices()[0]),
            "note": "memory_stats not available on this device",
        }


def main():
    parser = argparse.ArgumentParser(description="Profile PennyLane training pipeline")
    parser.add_argument(
        "search_space_path",
        type=str,
        default="./search_space.yaml",
        nargs="?",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    logging.info(f"Devices: {jax.devices()}")
    search_space = load_search_space(args.search_space_path)
    params = suggest_max_params(search_space)
    config = init_training_config(search_space, params)

    logging.info(f"Config: qubits={config.number_qubits}, batch_size={config.batch_size}, "
                 f"layers={config.strongly_entangling_layers}, circuit={config.circuit_type}")

    trainer = QuantumTraining(config)
    data = corrupt_triples(trainer.train_data, config)

    results = {
        "config": {
            "number_qubits": config.number_qubits,
            "batch_size": config.batch_size,
            "strongly_entangling_layers": config.strongly_entangling_layers,
            "circuit_type": config.circuit_type,
            "aggregation_fn": config.aggregation_fn,
            "dropout": config.dropout,
        },
        "device": get_memory_info(),
    }

    logging.info("=== Profiling forward pass ===")
    results["forward"] = profile_forward_only(trainer, data)
    logging.info(f"  Mean forward: {results['forward']['mean_forward_s']:.4f}s")

    logging.info("=== Profiling training step (forward + backward + update) ===")
    results["training_step"] = profile_training_step(trainer, data)
    logging.info(f"  Mean step: {results['training_step']['mean_step_s']:.4f}s")
    logging.info(f"  JIT compilation: {results['training_step']['jit_compilation_s']:.4f}s")

    logging.info("=== Profiling full epoch ===")
    results["epoch"] = profile_full_epoch(trainer)
    logging.info(f"  Epoch time: {results['epoch']['epoch_time_s']:.4f}s")

    # Memory after everything
    results["memory_after"] = get_memory_info()

    # Save results
    output_file = os.path.join(RESULTS_DIR, "profile.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    logging.info(f"Results saved to {output_file}")

    # Print summary
    print("\n" + "=" * 60)
    print("PENNYLANE BASELINE PROFILING SUMMARY")
    print("=" * 60)
    print(f"Circuit:        {config.circuit_type}")
    print(f"Qubits:         {config.number_qubits} (+1 ancilla)")
    print(f"Batch size:     {config.batch_size}")
    print(f"Layers:         {config.strongly_entangling_layers}")
    print(f"Device:         {results['device'].get('device_name', 'unknown')}")
    print(f"---")
    print(f"Forward pass:   {results['forward']['mean_forward_s']*1000:.2f} ms (mean)")
    print(f"Training step:  {results['training_step']['mean_step_s']*1000:.2f} ms (mean)")
    print(f"JIT compile:    {results['training_step']['jit_compilation_s']:.2f} s")
    print(f"Full epoch:     {results['epoch']['epoch_time_s']:.2f} s")
    print("=" * 60)


if __name__ == "__main__":
    main()
