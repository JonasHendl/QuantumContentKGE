import csv
import json
import logging
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Lock, Thread

import jax
import joblib
import optuna
import torch
from py3nvml.py3nvml import *

from src.preprocessing import CreateEmbeddingLookupTable
from src.quantum_training import objective
from src.utils import load_search_space, save_model_if_best


class GPUMonitor:
    def __init__(
        self,
        output_dir: str = "gpu_monitoring",
        interval: int = 60,
        torch_output: str = "torch_gpu_metrics.csv",
        nvml_output: str = "nvml_gpu_metrics.csv",
        nvidia_smi_output: str = "nvidia_smi_metrics.jsonl",
    ):

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Create output directory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.interval = interval
        self.torch_path = self.output_dir / torch_output
        self.nvml_path = self.output_dir / nvml_output
        self.nvidia_smi_path = self.output_dir / nvidia_smi_output

        # Initialize file locks
        self.torch_lock = Lock()
        self.nvml_lock = Lock()
        self.nvidia_smi_lock = Lock()

        self.running = False
        self.threads = []

    def _setup_csv(self, filepath: Path, headers: list):
        """Setup CSV file with headers if it doesn't exist"""
        if not filepath.exists():
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    @contextmanager
    def _safe_open(self, filepath: Path, mode: str, lock: Lock):
        """Safely open a file with a lock"""
        lock.acquire()
        try:
            with open(filepath, mode, encoding="utf-8") as f:
                yield f
        finally:
            lock.release()

    def monitor_torch(self):
        """Monitor GPU using PyTorch"""
        headers = [
            "timestamp",
            "memory_allocated_mb",
            "memory_reserved_mb",
            "memory_cached_mb",
        ]
        self._setup_csv(self.torch_path, headers)

        while self.running:
            try:
                if torch.cuda.is_available():
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    memory_allocated = torch.cuda.memory_allocated() / 1024**2
                    memory_reserved = torch.cuda.memory_reserved() / 1024**2
                    memory_cached = memory_reserved - memory_allocated

                    with self._safe_open(self.torch_path, "a", self.torch_lock) as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                timestamp,
                                memory_allocated,
                                memory_reserved,
                                memory_cached,
                            ]
                        )

            except Exception as e:
                self.logger.error(f"Error in PyTorch monitoring: {e}")

            time.sleep(self.interval)

    def monitor_nvml(self):
        """Monitor GPU using NVML wrapper"""
        try:
            from py3nvml import py3nvml as nvml

            headers = [
                "timestamp",
                "gpu_id",
                "memory_used_mb",
                "memory_total_mb",
                "gpu_utilization",
                "power_usage_watts",
            ]
            self._setup_csv(self.nvml_path, headers)

            nvml.nvmlInit()

            while self.running:
                try:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    device_count = nvml.nvmlDeviceGetCount()

                    for i in range(device_count):
                        handle = nvml.nvmlDeviceGetHandleByIndex(i)
                        info = nvml.nvmlDeviceGetMemoryInfo(handle)
                        utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
                        power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0

                        with self._safe_open(self.nvml_path, "a", self.nvml_lock) as f:
                            writer = csv.writer(f)
                            writer.writerow(
                                [
                                    timestamp,
                                    i,
                                    info.used / 1024**2,
                                    info.total / 1024**2,
                                    utilization.gpu,
                                    power,
                                ]
                            )

                except Exception as e:
                    self.logger.error(f"Error in NVML monitoring loop: {e}")

                time.sleep(self.interval)

        except ImportError:
            self.logger.warning("py3nvml not available. NVML monitoring disabled.")
        except Exception as e:
            self.logger.error(f"Error initializing NVML: {e}")
        finally:
            try:
                nvml.nvmlShutdown()
            except:
                pass

    def monitor_nvidia_smi(self):
        """Monitor GPU using nvidia-smi command"""
        while self.running:
            try:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )

                for line in result.stdout.strip().split("\n"):
                    values = line.split(", ")
                    if len(values) >= 5:
                        data = {
                            "timestamp": timestamp,
                            "gpu_id": int(values[0]),
                            "memory_used_mb": float(values[1]),
                            "memory_total_mb": float(values[2]),
                            "gpu_utilization": float(values[3]),
                            "power_draw_watts": (
                                float(values[4]) if values[4] != "N/A" else None
                            ),
                        }

                        with self._safe_open(
                            self.nvidia_smi_path, "a", self.nvidia_smi_lock
                        ) as f:
                            f.write(json.dumps(data) + "\n")

            except subprocess.SubprocessError:
                self.logger.warning(
                    "nvidia-smi command failed. Limited access or not available."
                )
                break  # Stop this monitoring method if it's not available
            except Exception as e:
                self.logger.error(f"Error in nvidia-smi monitoring: {e}")

            time.sleep(self.interval)

    def start(self):
        """Start all monitoring threads"""
        self.running = True

        # Start PyTorch monitoring
        torch_thread = Thread(target=self.monitor_torch, daemon=True)
        torch_thread.start()
        self.threads.append(torch_thread)

        # Start NVML monitoring
        nvml_thread = Thread(target=self.monitor_nvml, daemon=True)
        nvml_thread.start()
        self.threads.append(nvml_thread)

        # Start nvidia-smi monitoring
        nvidia_smi_thread = Thread(target=self.monitor_nvidia_smi, daemon=True)
        nvidia_smi_thread.start()
        self.threads.append(nvidia_smi_thread)

        self.logger.info("GPU monitoring started")

    def stop(self):
        """Stop all monitoring threads"""
        self.running = False
        for thread in self.threads:
            thread.join(timeout=5.0)
        self.logger.info("GPU monitoring stopped")

    def analyze_results(self):
        """Analyze and print summary of collected metrics"""
        try:
            import matplotlib.pyplot as plt
            import pandas as pd

            results = {
                "torch": {"path": self.torch_path, "data": None},
                "nvml": {"path": self.nvml_path, "data": None},
                "nvidia_smi": {"path": self.nvidia_smi_path, "data": None},
            }

            # Load available data
            if self.torch_path.exists():
                with self._safe_open(self.torch_path, "r", self.torch_lock) as f:
                    results["torch"]["data"] = pd.read_csv(f)

            if self.nvml_path.exists():
                with self._safe_open(self.nvml_path, "r", self.nvml_lock) as f:
                    results["nvml"]["data"] = pd.read_csv(f)

            if self.nvidia_smi_path.exists():
                with self._safe_open(
                    self.nvidia_smi_path, "r", self.nvidia_smi_lock
                ) as f:
                    results["nvidia_smi"]["data"] = pd.read_json(f, lines=True)

            # Create summary report
            summary = "GPU Monitoring Summary\n" + "=" * 20 + "\n"

            for source, info in results.items():
                if info["data"] is not None:
                    df = info["data"]
                    summary += f"\n{source.upper()} Metrics:\n"

                    if "memory_allocated_mb" in df.columns:
                        summary += f"Max Memory Allocated: {df['memory_allocated_mb'].max():.2f} MB\n"
                    if "memory_used_mb" in df.columns:
                        summary += (
                            f"Max Memory Used: {df['memory_used_mb'].max():.2f} MB\n"
                        )
                    if "gpu_utilization" in df.columns:
                        summary += f"Average GPU Utilization: {df['gpu_utilization'].mean():.2f}%\n"

                    # Create plots
                    plt.figure(figsize=(12, 6))
                    if "memory_allocated_mb" in df.columns:
                        plt.plot(
                            df["timestamp"],
                            df["memory_allocated_mb"],
                            label="Memory Allocated (MB)",
                        )
                    if "memory_used_mb" in df.columns:
                        plt.plot(
                            df["timestamp"],
                            df["memory_used_mb"],
                            label="Memory Used (MB)",
                        )

                    plt.title(f"{source.upper()} GPU Memory Usage Over Time")
                    plt.xticks(rotation=45)
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(self.output_dir / f"{source}_memory_usage.png")
                    plt.close()

            # Save summary to file
            with open(self.output_dir / "summary.txt", "w") as f:
                f.write(summary)

            return summary

        except ImportError:
            self.logger.warning(
                "Pandas or matplotlib not available. Cannot create detailed analysis."
            )
            return "Analysis requires pandas and matplotlib to be installed."


# Example usage
if __name__ == "__main__":

    # Set environment variables
    os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/usr/local/cuda"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Check if JAX is using the GPU
    logging.info(jax.devices())
    monitor = GPUMonitor(interval=60)  # Monitor every 60 seconds

    try:
        monitor.start()
        jax.config.update("jax_enable_x64", True)
        search_space_path = os.path.join("./search_space.yaml")
        search_space = load_search_space(search_space_path)
        _timestamp = datetime.now().strftime("%d_%H_%S")
        study_name = f"{search_space.experiment_name}_{_timestamp}"

        output_dir = os.path.join("outputs", study_name)
        search_space.out_put_folder = output_dir
        os.makedirs(output_dir, exist_ok=True)
        CreateEmbeddingLookupTable(search_space).run()
        storage_name = os.path.join(output_dir, f"{study_name}.db")
        study = optuna.create_study(
            direction="minimize",
            pruner=optuna.pruners.HyperbandPruner(),
            storage="sqlite:///{}".format(storage_name),
            study_name=study_name,
            load_if_exists=True,
        )
        save_model_if_best_path = partial(save_model_if_best, output_dir)
        study.optimize(
            partial(objective, search_space=search_space),
            n_trials=search_space.n_trials,
            callbacks=[save_model_if_best],
        )
        joblib.dump(study, os.path.join(output_dir, "study.pkl"))
        logging.info(f"Best trial: {study.best_trial.params}")
        # Your training code here
        time.sleep(3600)  # Run for 1 hour

    finally:
        monitor.stop()
        print(monitor.analyze_results())
