import logging
import time
from collections import deque
from datetime import timedelta
from typing import Dict, Optional

import numpy as np
import optuna
from optuna.pruners import BasePruner


class TimeAwareRankPruner(BasePruner):
    def __init__(
        self,
        patience: int = 6,  # Number of epochs to wait for improvement
        min_improvement: float = 0.5,  # Minimum improvement in Mean Rank
        min_epochs: int = 5,  # 5 Minimum epochs before allowing pruning
        window_size: int = 5,  # Window size for smoothing
        max_stagnation_hours: float = 2.0,  # Maximum hours without improvement
        epoch_time_minutes: float = 30.0,  # Expected time per epoch
    ):
        self.patience = patience
        self.min_improvement = min_improvement
        self.min_epochs = min_epochs
        self.window_size = window_size
        self.max_stagnation_seconds = max_stagnation_hours * 3600
        self.epoch_time_seconds = epoch_time_minutes * 60

        # Tracking dictionaries
        self.best_values: Dict[int, float] = {}
        self.stagnation_counters: Dict[int, int] = {}
        self.value_history: Dict[int, deque] = {}
        self.last_improvement_time: Dict[int, float] = {}
        self.epoch_start_times: Dict[int, float] = {}
        self.actual_epoch_durations: Dict[int, deque] = {}

    def _get_smoothed_value(self, trial_id: int, current_value: float) -> float:
        """Calculate smoothed value using moving average."""
        if trial_id not in self.value_history:
            self.value_history[trial_id] = deque(maxlen=self.window_size)

        self.value_history[trial_id].append(current_value)
        return np.mean(list(self.value_history[trial_id]))

    def _update_epoch_duration(self, trial_id: int) -> None:
        """Update the running average of epoch duration."""
        if trial_id not in self.actual_epoch_durations:
            self.actual_epoch_durations[trial_id] = deque(maxlen=5)

        current_time = time.time()
        if trial_id in self.epoch_start_times:
            duration = current_time - self.epoch_start_times[trial_id]
            self.actual_epoch_durations[trial_id].append(duration)

        self.epoch_start_times[trial_id] = current_time

    def _get_avg_epoch_duration(self, trial_id: int) -> float:
        """Get average epoch duration for this trial."""
        if (
            trial_id in self.actual_epoch_durations
            and len(self.actual_epoch_durations[trial_id]) > 0
        ):
            return np.mean(list(self.actual_epoch_durations[trial_id]))
        return self.epoch_time_seconds

    def _format_time(self, seconds: float) -> str:
        """Format seconds into human-readable time."""
        return str(timedelta(seconds=int(seconds)))

    def prune(self, study: optuna.study.Study, trial: optuna.trial.FrozenTrial) -> bool:
        trial_id = trial.number
        step = trial.last_step
        current_time = time.time()

        # Don't prune if we haven't reached minimum epochs
        if step is None or step < self.min_epochs:
            return False
        try:
            # if we did not reach the top 5% of evaluation triples, we prune.
            perc_eval_triples = study.user_attrs["n_eval_entities"] * 0.05
            if trial.intermediate_values[step] > perc_eval_triples:
                logging.info(
                    f"Pruning trial {trial_id} due to failing to reach sub 10%  performance."
                )
                return True
        # if the user attribute is not set, the other conditions apply
        except KeyError:
            pass

        # Initialize tracking for new trials
        if trial_id not in self.best_values:
            self.best_values[trial_id] = float("inf")  # For Mean Rank, lower is better
            self.stagnation_counters[trial_id] = 0
            self.last_improvement_time[trial_id] = current_time

        # Update epoch duration tracking
        self._update_epoch_duration(trial_id)

        current_value = trial.intermediate_values[step]
        smoothed_value = self._get_smoothed_value(trial_id, current_value)

        # Calculate improvement (negative because lower rank is better)
        improvement = self.best_values[trial_id] - smoothed_value

        # Calculate time-based metrics
        time_since_improvement = current_time - self.last_improvement_time[trial_id]
        avg_epoch_duration = self._get_avg_epoch_duration(trial_id)

        if improvement > self.min_improvement:
            # We found an improvement
            self.best_values[trial_id] = smoothed_value
            self.stagnation_counters[trial_id] = 0
            self.last_improvement_time[trial_id] = current_time
            return False
        else:
            # No significant improvement
            self.stagnation_counters[trial_id] += 1

            # Log stagnation for monitoring
            if self.stagnation_counters[trial_id] % 5 == 0:  # Log every n epochs
                logging.info(f"\nTrial {trial_id} Status:")
                logging.info(
                    f"Epochs without improvement: {self.stagnation_counters[trial_id]}"
                )
                logging.info(
                    f"Time without improvement: {self._format_time(time_since_improvement)}"
                )
                logging.info(f"Current smoothed Mean Rank: {smoothed_value:.3f}")
                logging.info(f"Best Mean Rank so far: {self.best_values[trial_id]:.3f}")
                logging.info(
                    f"Average epoch duration: {self._format_time(avg_epoch_duration)}"
                )

        # Prune based on either epoch patience or time without improvement
        should_prune_epochs = self.stagnation_counters[trial_id] >= self.patience
        should_prune_time = time_since_improvement >= self.max_stagnation_seconds

        if should_prune_time:
            logging.info(f"\nPruning trial {trial_id} due to time stagnation:")
            logging.info(
                f"Time without improvement: {self._format_time(time_since_improvement)}"
            )
            logging.info(
                f"Maximum allowed stagnation: {self._format_time(self.max_stagnation_seconds)}"
            )

        return should_prune_epochs or should_prune_time
