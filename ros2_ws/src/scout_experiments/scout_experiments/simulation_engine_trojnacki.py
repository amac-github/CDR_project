# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Closed-loop simulation engine for Trojnacki experiments.

This module mirrors the Caracciolo simulation engine but targets the Trojnacki
full-order plant bridge and controller family.  It centralizes rollout,
logging, and artifact formatting so all Trojnacki report scripts read the same
simulation result schema.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle


@dataclass
class SimulationResultTrojnacki:
    """Time history container returned by Trojnacki closed-loop simulations."""

    time: np.ndarray
    state: np.ndarray
    reference: dict[str, np.ndarray]
    control: dict[str, np.ndarray]
    signals: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray]
    summary: dict[str, float]

    def to_serializable(self) -> dict[str, Any]:
        """Convert the result payload into JSON-friendly Python objects."""
        def _serialize_array(value: np.ndarray) -> Any:
            return value.tolist()

        return {
            "time": self.time.tolist(),
            "state": self.state.tolist(),
            "reference": {key: value.tolist() for key, value in self.reference.items()},
            "control": {key: value.tolist() for key, value in self.control.items()},
            "signals": {key: value.tolist() for key, value in self.signals.items()},
            "diagnostics": {key: _serialize_array(value) for key, value in self.diagnostics.items()},
            "summary": self.summary,
        }


class ClosedLoopSimulatorTrojnacki:
    """Generic closed-loop runner for the Trojnacki model/controller pair."""

    def __init__(self, model, controller, trajectory) -> None:
        """Store the plant bridge, controller instance, and scenario generator."""
        self.model = model
        self.controller = controller
        self.trajectory = trajectory

    def _rk4_step(self, state: np.ndarray, voltage: np.ndarray, dt: float) -> np.ndarray:
        """Advance the plant by one step with fixed-input RK4 integration."""
        dt = float(dt)
        k1 = self.model.state_derivative(state, voltage)
        k2 = self.model.state_derivative(state + 0.5 * dt * k1, voltage)
        k3 = self.model.state_derivative(state + 0.5 * dt * k2, voltage)
        k4 = self.model.state_derivative(state + dt * k3, voltage)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _advance_state(self, state: np.ndarray, step, dt: float) -> np.ndarray:
        """Use the model-native integrator when available, otherwise use RK4."""
        integrate_control_step = getattr(self.model, "integrate_control_step", None)
        if callable(integrate_control_step):
            return np.asarray(integrate_control_step(state, step, dt), dtype=float)
        return self._rk4_step(state, step.voltage, dt)

    def _pose_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover pose either from bridge helpers or from the raw state layout."""
        pose_from_state = getattr(self.model, "pose_from_state", None)
        if callable(pose_from_state):
            return np.asarray(pose_from_state(state), dtype=float)
        state = np.asarray(state, dtype=float)
        return state[0:3].copy()

    def _body_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover the planar body variables used by Trojnacki reports."""
        body_from_state = getattr(self.model, "body_from_state", None)
        if callable(body_from_state):
            return np.asarray(body_from_state(state), dtype=float)
        state = np.asarray(state, dtype=float)
        return np.array([state[3], state[5]], dtype=float)

    def _wheel_speed_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover wheel angular speeds from the bridge or raw state vector."""
        wheel_speed_from_state = getattr(self.model, "wheel_speed_from_state", None)
        if callable(wheel_speed_from_state):
            return np.asarray(wheel_speed_from_state(state), dtype=float)
        state = np.asarray(state, dtype=float)
        return np.asarray(state[6:10], dtype=float)

    def _current_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover electrical current states when present in the plant bridge."""
        current_from_state = getattr(self.model, "current_from_state", None)
        if callable(current_from_state):
            return np.asarray(current_from_state(state), dtype=float)
        state = np.asarray(state, dtype=float)
        return np.asarray(state[10:14], dtype=float)

    @staticmethod
    def _optional_mapping_value(mapping: dict[str, np.ndarray], key: str) -> np.ndarray | None:
        """Fetch one logged signal if present and normalize it to ``ndarray``."""
        if key not in mapping:
            return None
        return np.asarray(mapping[key], dtype=float)

    @staticmethod
    def _scenario_reference_signals(reference) -> dict[str, np.ndarray] | None:
        """Extract the geometric scenario reference when it is explicitly stored."""
        required = ("x", "y", "yaw", "v_x", "omega_z", "a_x", "alpha_z")
        if not all(hasattr(reference, key) for key in required):
            return None
        if not all(hasattr(reference, key) for key in ("z", "z_dot", "z_ddot")):
            return None

        z = np.asarray(getattr(reference, "z"), dtype=float).reshape(2)
        z_dot = np.asarray(getattr(reference, "z_dot"), dtype=float).reshape(2)
        z_ddot = np.asarray(getattr(reference, "z_ddot"), dtype=float).reshape(2)
        return {
            "pose": np.array([reference.x, reference.y, reference.yaw], dtype=float),
            "body": np.array([reference.v_x, reference.omega_z], dtype=float),
            "body_dot": np.array([reference.a_x, reference.alpha_z], dtype=float),
            "lookahead_output": z.copy(),
            "lookahead_velocity": z_dot.copy(),
            "lookahead_acceleration": z_ddot.copy(),
        }

    @staticmethod
    def _append_control_step(control_log: dict[str, list[np.ndarray]], step, *, raw: bool = False) -> None:
        """Append any control channels exposed by a controller step object."""
        suffix = "_raw" if raw else ""
        virtual_input = getattr(step, "virtual_input", None)
        if virtual_input is not None:
            control_log.setdefault(f"virtual_input{suffix}", []).append(np.asarray(virtual_input, dtype=float))
        voltage = getattr(step, "voltage", None)
        if voltage is not None:
            control_log.setdefault(f"voltage{suffix}", []).append(np.asarray(voltage, dtype=float))
        torque_cmd = getattr(step, "torque_cmd", None)
        if torque_cmd is not None:
            control_log.setdefault(f"torque{suffix}", []).append(np.asarray(torque_cmd, dtype=float))
        u_cmd = getattr(step, "u_cmd", None)
        if u_cmd is not None:
            control_log.setdefault(f"u_cmd{suffix}", []).append(np.asarray(u_cmd, dtype=float))
        current_cmd = getattr(step, "current_cmd", None)
        if current_cmd is not None:
            control_log.setdefault(f"current{suffix}", []).append(np.asarray(current_cmd, dtype=float))

    def run(
        self,
        *,
        duration: float | None = None,
        dt: float = 0.005,
        initial_state: np.ndarray | None = None,
    ) -> SimulationResultTrojnacki:
        """Simulate one full Trojnacki closed-loop run and collect diagnostics."""
        duration = float(self.trajectory.config.duration if duration is None else duration)
        state = self.model.default_state() if initial_state is None else np.asarray(initial_state, dtype=float).copy()
        wheel_theta_ref = np.zeros(4, dtype=float)
        if initial_state is None:
            initial_reference = self.trajectory.sample(0.0, wheel_theta_ref.copy(), state=state.copy())
            initial_state_from_reference = getattr(self.model, "initial_state_from_reference", None)
            if callable(initial_state_from_reference):
                state = np.asarray(initial_state_from_reference(initial_reference), dtype=float)
        reset_runtime_state = getattr(self.model, "reset_runtime_state", None)
        if callable(reset_runtime_state):
            reset_runtime_state(state.copy())
        self.controller.reset()

        time_log: list[float] = []
        state_log: list[np.ndarray] = []
        reference_log = {
            "pose": [],
            "body": [],
            "body_dot": [],
            "wheel_theta": [],
            "wheel_omega": [],
            "wheel_alpha": [],
            "lookahead_output": [],
            "lookahead_velocity": [],
            "lookahead_acceleration": [],
        }
        control_log: dict[str, list[np.ndarray]] = {}
        signal_log = {
            "state_pose": [],
            "state_body": [],
            "state_wheel_omega": [],
            "state_current": [],
            "lookahead_output": [],
        }
        diagnostic_log: dict[str, list[np.ndarray]] = {}

        num_steps = int(np.ceil(duration / dt))
        for step_idx in range(num_steps + 1):
            t = step_idx * dt
            reference = self.trajectory.sample(t, wheel_theta_ref.copy(), state=state.copy())
            observe_state = getattr(self.model, "observe_state", None)
            if callable(observe_state):
                controller_state = np.asarray(
                    observe_state(state.copy(), dt=dt, time=t, reference=reference),
                    dtype=float,
                )
            else:
                controller_state = state.copy()
            controller_step = self.controller.update(controller_state, reference, dt, t)
            prepare_control_step = getattr(self.model, "prepare_control_step", None)
            runtime_diagnostics: dict[str, np.ndarray] = {}
            if callable(prepare_control_step):
                step, runtime_diagnostics = prepare_control_step(
                    state=state.copy(),
                    observed_state=controller_state.copy(),
                    controller_step=controller_step,
                    dt=dt,
                    time=t,
                    reference=reference,
                )
            else:
                step = controller_step
            tracking_pose = np.asarray(step.diagnostics["tracking_reference_pose"], dtype=float)
            tracking_body = np.asarray(step.diagnostics["tracking_reference_body"], dtype=float)
            tracking_body_dot = np.asarray(step.diagnostics["tracking_reference_body_dot"], dtype=float)
            tracking_z = np.asarray(step.diagnostics["tracking_reference_z"], dtype=float)
            tracking_z_dot = np.asarray(step.diagnostics["tracking_reference_z_dot"], dtype=float)
            tracking_z_ddot = np.asarray(step.diagnostics["tracking_reference_z_ddot"], dtype=float)
            scenario_reference = self._scenario_reference_signals(reference)
            if scenario_reference is None:
                scenario_pose = tracking_pose
                scenario_body = tracking_body
                scenario_body_dot = tracking_body_dot
                scenario_z = tracking_z
                scenario_z_dot = tracking_z_dot
                scenario_z_ddot = tracking_z_ddot
            else:
                scenario_pose = np.asarray(scenario_reference["pose"], dtype=float)
                scenario_body = np.asarray(scenario_reference["body"], dtype=float)
                scenario_body_dot = np.asarray(scenario_reference["body_dot"], dtype=float)
                scenario_z = np.asarray(scenario_reference["lookahead_output"], dtype=float)
                scenario_z_dot = np.asarray(scenario_reference["lookahead_velocity"], dtype=float)
                scenario_z_ddot = np.asarray(scenario_reference["lookahead_acceleration"], dtype=float)
            signals = self.model.compute_signals(state, reference)
            pose_state = self._pose_from_state(state)
            body_state = self._body_from_state(state)
            wheel_speed_state = self._wheel_speed_from_state(state)
            current_state = self._current_from_state(state)

            time_log.append(t)
            state_log.append(state.copy())
            reference_log["pose"].append(scenario_pose.copy())
            reference_log["body"].append(scenario_body.copy())
            reference_log["body_dot"].append(scenario_body_dot.copy())
            reference_log["wheel_theta"].append(step.wheel_theta_ref.copy())
            reference_log["wheel_omega"].append(step.wheel_omega_ref.copy())
            reference_log["wheel_alpha"].append(step.wheel_alpha_ref.copy())
            reference_log["lookahead_output"].append(scenario_z.copy())
            reference_log["lookahead_velocity"].append(scenario_z_dot.copy())
            reference_log["lookahead_acceleration"].append(scenario_z_ddot.copy())
            if step is not controller_step:
                self._append_control_step(control_log, controller_step, raw=True)
            self._append_control_step(control_log, step)
            signal_log["state_pose"].append(pose_state)
            signal_log["state_body"].append(body_state)
            signal_log["state_wheel_omega"].append(wheel_speed_state)
            signal_log["state_current"].append(current_state)
            signal_log["lookahead_output"].append(np.asarray(signals["lookahead_output"], dtype=float))
            signal_log.setdefault("tracking_reference_pose", []).append(tracking_pose.copy())
            signal_log.setdefault("tracking_reference_body", []).append(tracking_body.copy())
            signal_log.setdefault("tracking_reference_body_dot", []).append(tracking_body_dot.copy())
            signal_log.setdefault("tracking_reference_lookahead_output", []).append(tracking_z.copy())
            signal_log.setdefault("tracking_reference_lookahead_velocity", []).append(tracking_z_dot.copy())
            signal_log.setdefault("tracking_reference_lookahead_acceleration", []).append(tracking_z_ddot.copy())
            optional_signal_map = {
                "slip_ratio": "lambda_i",
                "slip_angle": "alpha_i",
                "f_long": "F_Aix",
                "f_lat": "F_Aiy",
                "f_normal": "F_Aiz",
                "tau_state": "tau_i",
            }
            for signal_key, model_key in optional_signal_map.items():
                if model_key in signals:
                    signal_value = np.asarray(signals[model_key], dtype=float)
                    signal_log.setdefault(signal_key, []).append(signal_value)
                    signal_log.setdefault(model_key, []).append(signal_value.copy())
            already_logged_signal_keys = {
                "pose",
                "body",
                "state_pose",
                "state_body",
                "state_wheel_omega",
                "state_current",
                "lookahead_output",
            }
            already_logged_signal_keys.update(optional_signal_map.values())
            for signal_key, signal_value in signals.items():
                if signal_key in already_logged_signal_keys:
                    continue
                try:
                    signal_log.setdefault(signal_key, []).append(np.asarray(signal_value, dtype=float))
                except (TypeError, ValueError):
                    continue
            for key, value in step.diagnostics.items():
                try:
                    diagnostic_log.setdefault(key, []).append(np.asarray(value, dtype=float))
                except (TypeError, ValueError):
                    diagnostic_log.setdefault(key, []).append(value)
            for key, value in runtime_diagnostics.items():
                try:
                    diagnostic_log.setdefault(key, []).append(np.asarray(value, dtype=float))
                except (TypeError, ValueError):
                    diagnostic_log.setdefault(key, []).append(value)

            if step_idx < num_steps:
                state = self._advance_state(state, step, dt)
                wheel_theta_ref = wheel_theta_ref + dt * step.wheel_omega_ref

        time_arr = np.asarray(time_log, dtype=float)
        state_arr = np.asarray(state_log, dtype=float)
        reference_arr = {key: np.asarray(value, dtype=float) for key, value in reference_log.items()}
        control_arr = {key: np.asarray(value, dtype=float) for key, value in control_log.items()}
        signal_arr = {key: np.asarray(value, dtype=float) for key, value in signal_log.items()}
        diagnostic_arr: dict[str, np.ndarray] = {}
        for key, value in diagnostic_log.items():
            try:
                diagnostic_arr[key] = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                diagnostic_arr[key] = np.asarray(value, dtype=object)

        pose_state_arr = signal_arr["state_pose"]
        wheel_speed_state_arr = signal_arr["state_wheel_omega"]
        current_state_arr = signal_arr["state_current"]
        wheel_speed_error = wheel_speed_state_arr - reference_arr["wheel_omega"]

        tracking_pose_arr = self._optional_mapping_value(signal_arr, "tracking_reference_pose")
        if tracking_pose_arr is not None and tracking_pose_arr.shape == reference_arr["pose"].shape:
            metric_pose_reference = tracking_pose_arr
        else:
            metric_pose_reference = reference_arr["pose"]

        pose_error_xy = pose_state_arr[:, 0:2] - metric_pose_reference[:, 0:2]
        yaw_error = np.array(
            [
                normalize_angle(float(yaw - yaw_ref))
                for yaw, yaw_ref in zip(pose_state_arr[:, 2], metric_pose_reference[:, 2])
            ],
            dtype=float,
        )
        voltage_arr = self._optional_mapping_value(control_arr, "voltage")
        power = np.full(time_arr.shape, np.nan, dtype=float)
        energy = float("nan")
        if (
            voltage_arr is not None
            and voltage_arr.size > 0
            and current_state_arr.size > 0
            and voltage_arr.shape == current_state_arr.shape
        ):
            power = np.sum(np.abs(voltage_arr * current_state_arr), axis=1)
            energy = float(np.trapz(power, time_arr))

        wheel_speed_error_rms = float(np.sqrt(np.mean(wheel_speed_error**2)))
        wheel_speed_error_peak = float(np.max(np.abs(wheel_speed_error)))
        summary = {
            "wheel_speed_rms": wheel_speed_error_rms,
            "wheel_speed_peak": wheel_speed_error_peak,
            "wheel_speed_error_rms": wheel_speed_error_rms,
            "wheel_speed_error_peak": wheel_speed_error_peak,
            "pose_rms": float(np.sqrt(np.mean(np.sum(pose_error_xy**2, axis=1)))),
            "yaw_rms": float(np.sqrt(np.mean(yaw_error**2))),
            "energy_joule": energy,
            "final_x": float(pose_state_arr[-1, 0]),
            "final_y": float(pose_state_arr[-1, 1]),
            "final_yaw": float(pose_state_arr[-1, 2]),
            "final_pose_error_norm": float(
                np.sqrt(
                    pose_error_xy[-1, 0] ** 2
                    + pose_error_xy[-1, 1] ** 2
                    + yaw_error[-1] ** 2
                )
            ),
        }

        tail_mask = time_arr >= (0.8 * duration)
        if np.any(tail_mask):
            tail_pose_error_xy = pose_error_xy[tail_mask]
            tail_yaw_error = yaw_error[tail_mask]
            summary["tail_pose_rms"] = float(np.sqrt(np.mean(np.sum(tail_pose_error_xy**2, axis=1))))
            summary["tail_yaw_rms"] = float(np.sqrt(np.mean(tail_yaw_error**2)))

        scenario_type = str(self.trajectory.config.type).lower()
        if scenario_type == "posture":
            summary["posture_final_position_error"] = float(np.linalg.norm(pose_error_xy[-1]))
            summary["posture_final_yaw_error"] = float(abs(yaw_error[-1]))
        elif scenario_type in {"circle", "track_circle"}:
            params = self.trajectory.config.params
            center_x = float(params["center_x"])
            center_y = float(params["center_y"])
            radius = float(params["radius"])
            rho = np.hypot(pose_state_arr[:, 0] - center_x, pose_state_arr[:, 1] - center_y)
            radial_error = rho - radius
            summary["path_radial_rms"] = float(np.sqrt(np.mean(radial_error**2)))
            summary["path_radial_final"] = float(radial_error[-1])
        elif scenario_type in {"figure8", "track_figure8"}:
            params = self.trajectory.config.params
            a = float(params["a"])
            b = float(params["b"])
            x0 = float(params["x0"])
            y0 = float(params["y0"])
            samples = np.linspace(0.0, 2.0 * np.pi, 2000, endpoint=False, dtype=float)
            path_x = x0 + a * np.sin(samples)
            path_y = y0 + 0.5 * b * np.sin(2.0 * samples)
            path_points = np.stack([path_x, path_y], axis=1)
            min_distance = np.empty(pose_state_arr.shape[0], dtype=float)
            for idx, point in enumerate(pose_state_arr[:, 0:2]):
                delta = path_points - point
                min_distance[idx] = float(np.sqrt(np.min(np.sum(delta**2, axis=1))))
            summary["path_distance_rms"] = float(np.sqrt(np.mean(min_distance**2)))
            summary["path_distance_final"] = float(min_distance[-1])

        torque_arr = self._optional_mapping_value(control_arr, "torque")
        if torque_arr is not None and torque_arr.size > 0:
            summary["torque_rms"] = float(np.sqrt(np.mean(torque_arr**2)))
            summary["torque_peak"] = float(np.max(np.abs(torque_arr)))
            summary["torque_effort"] = float(np.trapz(np.sum(np.abs(torque_arr), axis=1), time_arr))

        current_cmd_arr = self._optional_mapping_value(control_arr, "current")
        if current_cmd_arr is not None and current_cmd_arr.size > 0:
            summary["current_command_rms"] = float(np.sqrt(np.mean(current_cmd_arr**2)))
            summary["current_command_peak"] = float(np.max(np.abs(current_cmd_arr)))

        voltage_cmd_arr = self._optional_mapping_value(control_arr, "voltage")
        if voltage_cmd_arr is not None and voltage_cmd_arr.size > 0:
            summary["voltage_rms"] = float(np.sqrt(np.mean(voltage_cmd_arr**2)))
            summary["voltage_peak"] = float(np.max(np.abs(voltage_cmd_arr)))

        for signal_key, summary_prefix in (
            ("lambda_i", "slip_ratio"),
            ("alpha_i", "slip_angle"),
            ("solver_residual", "solver_residual"),
        ):
            arr = self._optional_mapping_value(signal_arr, signal_key)
            if arr is None or arr.size == 0:
                continue
            summary[f"{summary_prefix}_rms"] = float(np.sqrt(np.mean(arr**2)))
            summary[f"{summary_prefix}_peak"] = float(np.max(np.abs(arr)))

        solver_iterations = self._optional_mapping_value(signal_arr, "solver_iterations")
        if solver_iterations is not None and solver_iterations.size > 0:
            summary["solver_iterations_mean"] = float(np.mean(solver_iterations))
            summary["solver_iterations_peak"] = float(np.max(solver_iterations))

        solver_converged = self._optional_mapping_value(signal_arr, "solver_converged")
        if solver_converged is not None and solver_converged.size > 0:
            summary["solver_converged_fraction"] = float(np.mean(solver_converged > 0.5))

        diagnostic_arr["power"] = power[:, None]
        return SimulationResultTrojnacki(
            time=time_arr,
            state=state_arr,
            reference=reference_arr,
            control=control_arr,
            signals=signal_arr,
            diagnostics=diagnostic_arr,
            summary=summary,
        )


__all__ = [
    "ClosedLoopSimulatorTrojnacki",
    "SimulationResultTrojnacki",
]
