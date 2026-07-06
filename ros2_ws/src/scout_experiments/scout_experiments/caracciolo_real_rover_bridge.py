# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Realism wrapper for Caracciolo closed-loop experiments.

The underlying Caracciolo bridges implement the nominal reduced or extended
plant models used by the controllers.  This wrapper leaves those equations
untouched and injects practical nonidealities at the simulation interface:
delayed/noisy observations toward the controller and delayed/lagged/saturated
commands toward the plant.
"""

from collections import deque
from dataclasses import replace
from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle


class CaraccioloRealRoverBridge:
    """Runtime realism wrapper around an ideal Caracciolo plant bridge.

    This wrapper keeps the reduced / extended Caracciolo equations unchanged and
    applies practical nonidealities only at the simulation boundary:

    - noisy and delayed state observations passed to the controller;
    - delayed, lagged, and saturated control channels passed to the plant.
    """

    def __init__(
        self,
        base_model,
        *,
        realism_profile_key: str = "real_rover_custom",
        realism_profile_title: str = "Real rover custom",
        realism_note: str = "",
        torque_limit: float | None = None,
        virtual_input_limit: tuple[float, float] | None = None,
        actuator_time_constant: float = 0.0,
        command_delay: float = 0.0,
        sensor_delay: float = 0.0,
        state_noise_std: float | tuple[float, ...] = 0.0,
        random_seed: int = 0,
    ) -> None:
        self.base_model = base_model
        self.realism_profile_key = str(realism_profile_key)
        self.realism_profile_title = str(realism_profile_title)
        self.realism_note = str(realism_note)
        self.torque_limit = None if torque_limit is None else float(torque_limit)
        self.virtual_input_limit = None if virtual_input_limit is None else np.asarray(virtual_input_limit, dtype=float).reshape(2)
        self.actuator_time_constant = max(float(actuator_time_constant), 0.0)
        self.command_delay = max(float(command_delay), 0.0)
        self.sensor_delay = max(float(sensor_delay), 0.0)
        self.state_noise_std = state_noise_std
        self.random_seed = int(random_seed)

        self._rng = np.random.default_rng(self.random_seed)
        self._sensor_buffer: deque[np.ndarray] | None = None
        self._command_buffer: deque[np.ndarray] | None = None
        self._actuator_state: np.ndarray | None = None
        self._last_true_state: np.ndarray | None = None
        self._last_observed_state: np.ndarray | None = None
        self._last_sensor_error: np.ndarray | None = None
        self._last_raw_command: np.ndarray | None = None
        self._last_applied_command: np.ndarray | None = None
        self._last_input_kind: str = ""

    def __getattr__(self, name: str):
        """Forward unknown attributes to the wrapped ideal model bridge."""
        return getattr(self.base_model, name)

    @staticmethod
    def _delay_steps(delay: float, dt: float) -> int:
        """Convert a physical delay in seconds into an integer sample lag."""
        if delay <= 0.0:
            return 0
        return max(int(round(float(delay) / max(float(dt), 1.0e-9))), 0)

    def _state_noise_vector(self, state_dim: int) -> np.ndarray:
        """Build the per-state standard-deviation vector for measurement noise."""
        if np.isscalar(self.state_noise_std):
            sigma = float(self.state_noise_std)
            return np.full(state_dim, sigma, dtype=float)
        noise = np.asarray(self.state_noise_std, dtype=float).reshape(-1)
        if noise.size < state_dim:
            pad_value = float(noise[-1]) if noise.size > 0 else 0.0
            noise = np.pad(noise, (0, state_dim - noise.size), constant_values=pad_value)
        return noise[:state_dim].copy()

    @staticmethod
    def _normalized_state_error(observed: np.ndarray, truth: np.ndarray) -> np.ndarray:
        """Compute a state error with yaw wrapped to the principal interval."""
        error = np.asarray(observed, dtype=float) - np.asarray(truth, dtype=float)
        if error.size >= 3:
            error[2] = normalize_angle(float(error[2]))
        return error

    def reset_runtime_state(self, state: np.ndarray | None = None) -> None:
        """Reset random generator, delay buffers, and cached realism diagnostics."""
        reset_runtime_state = getattr(self.base_model, "reset_runtime_state", None)
        if callable(reset_runtime_state):
            reset_runtime_state(state)
        self._rng = np.random.default_rng(self.random_seed)
        self._sensor_buffer = None
        self._command_buffer = None
        self._actuator_state = None
        self._last_true_state = None if state is None else np.asarray(state, dtype=float).copy()
        self._last_observed_state = None
        self._last_sensor_error = None
        self._last_raw_command = None
        self._last_applied_command = None
        self._last_input_kind = ""

    def observe_state(
        self,
        state: np.ndarray,
        *,
        dt: float,
        time: float | None = None,
        reference=None,
    ) -> np.ndarray:
        """Return the delayed and noisy state seen by the controller."""
        del time, reference
        truth = np.asarray(state, dtype=float).copy()
        sensor_delay_steps = self._delay_steps(self.sensor_delay, dt)
        if self._sensor_buffer is None or self._sensor_buffer.maxlen != sensor_delay_steps + 1:
            self._sensor_buffer = deque([truth.copy()] * (sensor_delay_steps + 1), maxlen=sensor_delay_steps + 1)
        self._sensor_buffer.append(truth.copy())
        delayed_state = self._sensor_buffer[0].copy()
        noise = self._rng.normal(scale=self._state_noise_vector(delayed_state.size))
        observed = delayed_state + noise
        if observed.size >= 3:
            observed[2] = normalize_angle(float(observed[2]))

        self._last_true_state = truth.copy()
        self._last_observed_state = observed.copy()
        self._last_sensor_error = self._normalized_state_error(observed, truth)
        return observed

    def _extract_command(self, controller_step) -> tuple[str, np.ndarray]:
        """Extract the active actuation channel from a controller output step."""
        if hasattr(controller_step, "torque_cmd"):
            return "torque", np.asarray(controller_step.torque_cmd, dtype=float).reshape(-1)
        if hasattr(controller_step, "virtual_input"):
            return "virtual_input", np.asarray(controller_step.virtual_input, dtype=float).reshape(-1)
        raise TypeError("real rover wrapper only supports Caracciolo torque and FL control steps")

    def _command_limit(self, kind: str, shape: tuple[int, ...]) -> np.ndarray | None:
        """Return the channel-wise saturation limit for torque or virtual input."""
        if kind == "torque":
            if self.torque_limit is None:
                return None
            return np.full(shape, float(self.torque_limit), dtype=float)
        if self.virtual_input_limit is None:
            return None
        limit = np.asarray(self.virtual_input_limit, dtype=float).reshape(-1)
        if limit.size < int(np.prod(shape)):
            limit = np.pad(limit, (0, int(np.prod(shape)) - limit.size), constant_values=float(limit[-1]))
        return limit.reshape(shape)

    def prepare_control_step(
        self,
        *,
        state: np.ndarray,
        observed_state: np.ndarray,
        controller_step,
        dt: float,
        time: float | None = None,
        reference=None,
    ) -> tuple[Any, dict[str, np.ndarray]]:
        """Apply delay, actuator lag, and saturation to the controller command."""
        del state, observed_state, time, reference
        kind, raw_command = self._extract_command(controller_step)
        command_delay_steps = self._delay_steps(self.command_delay, dt)
        if self._command_buffer is None or self._command_buffer.maxlen != command_delay_steps + 1:
            self._command_buffer = deque([np.zeros_like(raw_command)] * (command_delay_steps + 1), maxlen=command_delay_steps + 1)
        self._command_buffer.append(raw_command.copy())
        delayed_command = self._command_buffer[0].copy()

        if self._actuator_state is None or self._actuator_state.shape != raw_command.shape:
            self._actuator_state = np.zeros_like(raw_command)
        if self.actuator_time_constant > 1.0e-9:
            alpha = 1.0 - np.exp(-float(dt) / max(self.actuator_time_constant, 1.0e-9))
            self._actuator_state = self._actuator_state + alpha * (delayed_command - self._actuator_state)
        else:
            self._actuator_state = delayed_command.copy()

        pre_clip_command = self._actuator_state.copy()
        command_limit = self._command_limit(kind, pre_clip_command.shape)
        if command_limit is None:
            applied_command = pre_clip_command.copy()
        else:
            applied_command = np.clip(pre_clip_command, -command_limit, command_limit)
        self._actuator_state = applied_command.copy()

        if kind == "torque":
            applied_step = replace(controller_step, torque_cmd=applied_command)
        else:
            applied_step = replace(controller_step, virtual_input=applied_command)

        self._last_raw_command = raw_command.copy()
        self._last_applied_command = applied_command.copy()
        self._last_input_kind = kind

        lag_error = delayed_command - applied_command
        saturation_flag = 0.0
        if command_limit is not None and np.any(np.abs(pre_clip_command) > command_limit + 1.0e-12):
            saturation_flag = 1.0

        diagnostics = {
            "real_rover_command_delay_steps": np.array([float(command_delay_steps)], dtype=float),
            "real_rover_sensor_delay_steps": np.array([float(self._delay_steps(self.sensor_delay, dt))], dtype=float),
            "real_rover_actuator_time_constant": np.array([self.actuator_time_constant], dtype=float),
            "real_rover_command_saturation_flag": np.array([saturation_flag], dtype=float),
            "real_rover_command_gap_norm": np.array([float(np.linalg.norm(raw_command - applied_command))], dtype=float),
            "real_rover_actuator_lag_norm": np.array([float(np.linalg.norm(lag_error))], dtype=float),
            "real_rover_profile_code": np.array([1.0], dtype=float),
        }
        if self._last_sensor_error is not None:
            diagnostics["real_rover_measurement_error_norm"] = np.array(
                [float(np.linalg.norm(self._last_sensor_error))],
                dtype=float,
            )
        if kind == "torque":
            diagnostics["real_rover_torque_raw"] = raw_command.copy()
            diagnostics["real_rover_torque_applied"] = applied_command.copy()
            diagnostics["real_rover_torque_saturation_flag"] = np.array([saturation_flag], dtype=float)
        else:
            diagnostics["real_rover_virtual_input_raw"] = raw_command.copy()
            diagnostics["real_rover_virtual_input_applied"] = applied_command.copy()
            diagnostics["real_rover_virtual_input_saturation_flag"] = np.array([saturation_flag], dtype=float)
        return applied_step, diagnostics

    def compute_signals(self, state: np.ndarray, reference=None) -> dict[str, np.ndarray]:
        """Augment nominal plant signals with realism-specific diagnostics."""
        signals = dict(self.base_model.compute_signals(state, reference))
        if self._last_observed_state is not None:
            signals["real_rover_observed_pose"] = np.asarray(self.base_model.pose_from_state(self._last_observed_state), dtype=float)
            signals["real_rover_observed_body"] = np.asarray(self.base_model.body_from_state(self._last_observed_state), dtype=float)
        if self._last_sensor_error is not None:
            signals["real_rover_measurement_error"] = self._last_sensor_error.copy()
        if self._last_raw_command is not None:
            signals["real_rover_command_raw"] = self._last_raw_command.copy()
        if self._last_applied_command is not None:
            signals["real_rover_command_applied"] = self._last_applied_command.copy()
        return signals
