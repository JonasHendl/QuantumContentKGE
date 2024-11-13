import csv
import json
import logging
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path
from threading import Lock, Thread

import jax
import matplotlib.pyplot as plt
import pandas as pd
import torch


def profile_memory(threshold_percentage=90):
    """
    Decorator to profile memory usage of a function.

    Args:
        threshold_percentage (int): Percentage of available memory that triggers a warning

    Usage:
        @profile_memory(threshold_percentage=90)
        def my_function(arg1, arg2, ...):
            ...
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Get initial memory stats
            initial_mem = jax.devices()[0].memory_stats()
            start_time = time.time()

            # Run function
            result = func(*args, **kwargs)

            # Force compilation and execution if result is a JAX array
            if hasattr(result, "block_until_ready"):
                result.block_until_ready()

            # Get final memory stats
            final_mem = jax.devices()[0].memory_stats()
            end_time = time.time()

            # Calculate memory info
            try:
                memory_info = {
                    "initial_memory": initial_mem["peak_utilized_bytes"],
                    "final_memory": final_mem["peak_utilized_bytes"],
                    "memory_increase": final_mem["peak_utilized_bytes"]
                    - initial_mem["peak_utilized_bytes"],
                    "execution_time": end_time - start_time,
                }

                # Log memory usage
                logging.info(f"\nMemory profile for {func.__name__}:")
                logging.info(
                    f"Initial memory: {memory_info['initial_memory'] / 1e9:.2f} GB"
                )
                logging.info(
                    f"Final memory: {memory_info['final_memory'] / 1e9:.2f} GB"
                )
                logging.info(
                    f"Memory increase: {memory_info['memory_increase'] / 1e9:.2f} GB"
                )
                logging.info(
                    f"Execution time: {memory_info['execution_time']:.2f} seconds"
                )

                # Check against threshold
                device_memory = jax.devices()[0].memory_stats()
                total_memory = device_memory["bytes_in_use"]
                if (
                    memory_info["final_memory"]
                    > (threshold_percentage / 100) * total_memory
                ):
                    logging.warning(
                        f"Function {func.__name__} used {memory_info['final_memory'] / 1e9:.2f} GB, "
                        f"which is more than {threshold_percentage}% of available memory"
                    )
            except Exception as e:
                logging.error(
                    f"Error profiling memory: {e}. Perhaps you aren't running on GPU so memory stats are not available."
                )
                memory_info = None

            return result, memory_info

        return wrapper

    return decorator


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
