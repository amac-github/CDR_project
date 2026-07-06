# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Closed-loop simulation engine for Caracciolo experiments.

The engine sits between a Caracciolo model bridge, a controller, and a
trajectory generator.  It advances the plant, records the reference/control/
signal histories needed by reports, and normalizes the bookkeeping so every
Caracciolo experiment artifact has a consistent structure.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.control_types import ReferenceSample


@dataclass
class SimulationResult:
    """Time history container returned by Caracciolo closed-loop simulations."""

    time: np.ndarray
    state: np.ndarray
    reference: dict[str, np.ndarray]
    control: dict[str, np.ndarray]
    signals: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray]
    summary: dict[str, float]

    def to_serializable(self) -> dict[str, Any]:
        """Convert the full result payload to JSON-friendly Python objects."""
        return {
            "time": self.time.tolist(),
            "state": self.state.tolist(),
            "reference": {key: value.tolist() for key, value in self.reference.items()},
            "control": {key: value.tolist() for key, value in self.control.items()},
            "signals": {key: value.tolist() for key, value in self.signals.items()},
            "diagnostics": {key: value.tolist() for key, value in self.diagnostics.items()},
            "summary": self.summary,
        }


class ClosedLoopSimulator:
    """Generic closed-loop runner for Caracciolo bridges and controllers."""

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
        """Use the model-native stepper when available, otherwise fall back to RK4."""
        integrate_control_step = getattr(self.model, "integrate_control_step", None)
        if callable(integrate_control_step):
            return np.asarray(integrate_control_step(state, step, dt), dtype=float)
        return self._rk4_step(state, step.voltage, dt)

    def _pose_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover pose either from bridge helpers or from the state layout."""
        pose_from_state = getattr(self.model, "pose_from_state", None)
        if callable(pose_from_state):
            return np.asarray(pose_from_state(state), dtype=float)
        state = np.asarray(state, dtype=float)
        return state[0:3].copy()

    def _body_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover the planar body variables used by report scripts."""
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
        """Recover electrical current states when the model exposes them."""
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
    def _scenario_reference_signals(reference: ReferenceSample) -> dict[str, np.ndarray] | None:
        """Extract a fully geometric scenario reference when the sample provides it."""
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
    ) -> SimulationResult:
        """Simulate one full Caracciolo closed-loop run and collect diagnostics."""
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
                    signal_log.setdefault(signal_key, []).append(np.asarray(signals[model_key], dtype=float))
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
                    continue
            for key, value in runtime_diagnostics.items():
                try:
                    diagnostic_log.setdefault(key, []).append(np.asarray(value, dtype=float))
                except (TypeError, ValueError):
                    continue

            if step_idx < num_steps:
                state = self._advance_state(state, step, dt)
                wheel_theta_ref = wheel_theta_ref + dt * step.wheel_omega_ref

        time_arr = np.asarray(time_log, dtype=float)
        state_arr = np.asarray(state_log, dtype=float)
        reference_arr = {key: np.asarray(value, dtype=float) for key, value in reference_log.items()}
        control_arr = {key: np.asarray(value, dtype=float) for key, value in control_log.items()}
        signal_arr = {key: np.asarray(value, dtype=float) for key, value in signal_log.items()}
        diagnostic_arr = {key: np.asarray(value, dtype=float) for key, value in diagnostic_log.items()}

        pose_state_arr = signal_arr["state_pose"]
        body_state_arr = signal_arr["state_body"]
        wheel_speed_state_arr = signal_arr["state_wheel_omega"]
        current_state_arr = signal_arr["state_current"]

        wheel_speed_error = wheel_speed_state_arr - reference_arr["wheel_omega"]
        scenario_type = str(self.trajectory.config.type).lower()
        tracking_pose_arr = self._optional_mapping_value(signal_arr, "tracking_reference_pose")
        if scenario_type in {"track_circle", "track_figure8"} and tracking_pose_arr is not None:
            metric_pose_reference = tracking_pose_arr
        else:
            metric_pose_reference = reference_arr["pose"]

        pose_error_xy = pose_state_arr[:, 0:2] - metric_pose_reference[:, 0:2]
        yaw_error = np.array(
            [normalize_angle(float(yaw - yaw_ref)) for yaw, yaw_ref in zip(pose_state_arr[:, 2], metric_pose_reference[:, 2])],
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
        summary = {
            "wheel_speed_rms": float(np.sqrt(np.mean(wheel_speed_error**2))),
            "wheel_speed_peak": float(np.max(np.abs(wheel_speed_error))),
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
        virtual_input_arr = self._optional_mapping_value(control_arr, "virtual_input")
        if virtual_input_arr is not None and virtual_input_arr.size > 0:
            virtual_input_norm = np.linalg.norm(virtual_input_arr, axis=1)
            summary["virtual_input_rms"] = float(np.sqrt(np.mean(virtual_input_norm**2)))
            summary["virtual_input_peak"] = float(np.max(np.abs(virtual_input_arr)))
            summary["virtual_input_effort"] = float(np.trapz(virtual_input_norm, time_arr))
        torque_arr = self._optional_mapping_value(control_arr, "torque")
        if torque_arr is not None and torque_arr.size > 0:
            torque_norm = np.linalg.norm(torque_arr, axis=1)
            summary["torque_rms"] = float(np.sqrt(np.mean(torque_norm**2)))
            summary["torque_peak"] = float(np.max(np.abs(torque_arr)))
            summary["torque_effort"] = float(np.trapz(torque_norm, time_arr))
        torque_raw_arr = self._optional_mapping_value(control_arr, "torque_raw")
        if torque_raw_arr is not None and torque_arr is not None and torque_raw_arr.shape == torque_arr.shape:
            torque_gap = torque_raw_arr - torque_arr
            summary["real_rover_torque_command_gap_rms"] = float(np.sqrt(np.mean(torque_gap**2)))
            summary["real_rover_torque_command_gap_peak"] = float(np.max(np.abs(torque_gap)))
        virtual_input_raw_arr = self._optional_mapping_value(control_arr, "virtual_input_raw")
        if virtual_input_raw_arr is not None and virtual_input_arr is not None and virtual_input_raw_arr.shape == virtual_input_arr.shape:
            virtual_input_gap = virtual_input_raw_arr - virtual_input_arr
            summary["real_rover_virtual_input_command_gap_rms"] = float(np.sqrt(np.mean(virtual_input_gap**2)))
            summary["real_rover_virtual_input_command_gap_peak"] = float(np.max(np.abs(virtual_input_gap)))
        tail_mask = time_arr >= (0.8 * duration)
        if np.any(tail_mask):
            tail_pose_error_xy = pose_error_xy[tail_mask]
            tail_yaw_error = yaw_error[tail_mask]
            summary["tail_pose_rms"] = float(np.sqrt(np.mean(np.sum(tail_pose_error_xy**2, axis=1))))
            summary["tail_yaw_rms"] = float(np.sqrt(np.mean(tail_yaw_error**2)))

        lookahead_distance = float(getattr(self.controller, "lookahead", 0.0))
        lookahead_xy = np.stack(
            [
                pose_state_arr[:, 0] + lookahead_distance * np.cos(pose_state_arr[:, 2]),
                pose_state_arr[:, 1] + lookahead_distance * np.sin(pose_state_arr[:, 2]),
            ],
            axis=1,
        )
        if scenario_type == "posture":
            summary["posture_final_position_error"] = float(np.linalg.norm(pose_error_xy[-1]))
            summary["posture_final_yaw_error"] = float(abs(yaw_error[-1]))
        elif scenario_type == "circle":
            params = self.trajectory.config.params
            center_x = float(params["center_x"])
            radius = float(params["radius"])
            center_y = float(params["center_y"])
            rho = np.hypot(pose_state_arr[:, 0] - center_x, pose_state_arr[:, 1] - center_y)
            radial_error = rho - radius
            summary["path_radial_rms"] = float(np.sqrt(np.mean(radial_error**2)))
            summary["path_radial_final"] = float(radial_error[-1])
            lookahead_rho = np.hypot(lookahead_xy[:, 0] - center_x, lookahead_xy[:, 1] - center_y)
            lookahead_radial_error = lookahead_rho - radius
            summary["lookahead_path_radial_rms"] = float(np.sqrt(np.mean(lookahead_radial_error**2)))
            summary["lookahead_path_radial_final"] = float(lookahead_radial_error[-1])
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
            min_distance = np.empty(state_arr.shape[0], dtype=float)
            for idx, point in enumerate(pose_state_arr[:, 0:2]):
                delta = path_points - point
                min_distance[idx] = float(np.sqrt(np.min(np.sum(delta**2, axis=1))))
            summary["path_distance_rms"] = float(np.sqrt(np.mean(min_distance**2)))
            summary["path_distance_final"] = float(min_distance[-1])
            lookahead_distance_arr = np.empty(lookahead_xy.shape[0], dtype=float)
            for idx, point in enumerate(lookahead_xy):
                delta = path_points - point
                lookahead_distance_arr[idx] = float(np.sqrt(np.min(np.sum(delta**2, axis=1))))
            summary["lookahead_path_distance_rms"] = float(np.sqrt(np.mean(lookahead_distance_arr**2)))
            summary["lookahead_path_distance_final"] = float(lookahead_distance_arr[-1])
        elif scenario_type == "track_circle":
            params = self.trajectory.config.params
            center_x = float(params["center_x"])
            radius = float(params["radius"])
            center_y = float(params["center_y"])
            rho = np.hypot(pose_state_arr[:, 0] - center_x, pose_state_arr[:, 1] - center_y)
            radial_error = rho - radius
            summary["path_radial_rms"] = float(np.sqrt(np.mean(radial_error**2)))
            summary["path_radial_final"] = float(radial_error[-1])

        if "fl_validity_flag" in diagnostic_arr:
            valid_flag = np.asarray(diagnostic_arr["fl_validity_flag"], dtype=float).reshape(-1)
            summary["fl_valid_fraction"] = float(np.mean(valid_flag > 0.5))
        if "fl_fallback_flag" in diagnostic_arr:
            fallback_flag = np.asarray(diagnostic_arr["fl_fallback_flag"], dtype=float).reshape(-1)
            summary["fl_fallback_fraction"] = float(np.mean(fallback_flag > 0.5))
        if "task_supervision_flag" in diagnostic_arr:
            supervision_flag = np.asarray(diagnostic_arr["task_supervision_flag"], dtype=float).reshape(-1)
            summary["task_supervision_fraction"] = float(np.mean(supervision_flag > 0.5))
        if "decoupling_rank" in diagnostic_arr:
            rank_arr = np.asarray(diagnostic_arr["decoupling_rank"], dtype=float).reshape(-1)
            summary["fl_rank_min"] = float(np.min(rank_arr))
        if "decoupling_condition" in diagnostic_arr:
            cond_arr = np.asarray(diagnostic_arr["decoupling_condition"], dtype=float).reshape(-1)
            finite_cond = cond_arr[np.isfinite(cond_arr)]
            if finite_cond.size > 0:
                summary["fl_condition_max"] = float(np.max(finite_cond))
        if "governor_scale" in diagnostic_arr:
            scale_arr = np.asarray(diagnostic_arr["governor_scale"], dtype=float).reshape(-1)
            summary["fl_governor_scale_min"] = float(np.min(scale_arr))
        if "real_rover_command_saturation_flag" in diagnostic_arr:
            sat_flag = np.asarray(diagnostic_arr["real_rover_command_saturation_flag"], dtype=float).reshape(-1)
            summary["real_rover_command_saturation_fraction"] = float(np.mean(sat_flag > 0.5))
        if "real_rover_torque_saturation_flag" in diagnostic_arr:
            sat_flag = np.asarray(diagnostic_arr["real_rover_torque_saturation_flag"], dtype=float).reshape(-1)
            summary["real_rover_torque_saturation_fraction"] = float(np.mean(sat_flag > 0.5))
        if "real_rover_virtual_input_saturation_flag" in diagnostic_arr:
            sat_flag = np.asarray(diagnostic_arr["real_rover_virtual_input_saturation_flag"], dtype=float).reshape(-1)
            summary["real_rover_virtual_input_saturation_fraction"] = float(np.mean(sat_flag > 0.5))
        if "real_rover_measurement_error_norm" in diagnostic_arr:
            meas_err = np.asarray(diagnostic_arr["real_rover_measurement_error_norm"], dtype=float).reshape(-1)
            summary["real_rover_measurement_error_rms"] = float(np.sqrt(np.mean(meas_err**2)))
            summary["real_rover_measurement_error_peak"] = float(np.max(np.abs(meas_err)))
        if "real_rover_command_gap_norm" in diagnostic_arr:
            gap = np.asarray(diagnostic_arr["real_rover_command_gap_norm"], dtype=float).reshape(-1)
            summary["real_rover_command_gap_norm_rms"] = float(np.sqrt(np.mean(gap**2)))
            summary["real_rover_command_gap_norm_peak"] = float(np.max(np.abs(gap)))
        if "real_rover_actuator_lag_norm" in diagnostic_arr:
            lag = np.asarray(diagnostic_arr["real_rover_actuator_lag_norm"], dtype=float).reshape(-1)
            summary["real_rover_actuator_lag_rms"] = float(np.sqrt(np.mean(lag**2)))
            summary["real_rover_actuator_lag_peak"] = float(np.max(np.abs(lag)))
        if "real_rover_command_delay_steps" in diagnostic_arr:
            delay = np.asarray(diagnostic_arr["real_rover_command_delay_steps"], dtype=float).reshape(-1)
            summary["real_rover_command_delay_steps"] = float(delay[-1])
        if "real_rover_sensor_delay_steps" in diagnostic_arr:
            delay = np.asarray(diagnostic_arr["real_rover_sensor_delay_steps"], dtype=float).reshape(-1)
            summary["real_rover_sensor_delay_steps"] = float(delay[-1])
        if "real_rover_actuator_time_constant" in diagnostic_arr:
            tau = np.asarray(diagnostic_arr["real_rover_actuator_time_constant"], dtype=float).reshape(-1)
            summary["real_rover_actuator_time_constant"] = float(tau[-1])
        if "terrain_disturbance" in signal_arr:
            terrain_arr = np.asarray(signal_arr["terrain_disturbance"], dtype=float)
            if terrain_arr.ndim == 2 and terrain_arr.shape[1] == 3:
                summary["terrain_disturbance_rms"] = float(np.sqrt(np.mean(np.sum(terrain_arr**2, axis=1))))
                summary["terrain_disturbance_peak"] = float(np.max(np.abs(terrain_arr)))
                summary["terrain_longitudinal_rms"] = float(np.sqrt(np.mean(terrain_arr[:, 0] ** 2)))
                summary["terrain_lateral_rms"] = float(np.sqrt(np.mean(terrain_arr[:, 1] ** 2)))
                summary["terrain_yaw_rms"] = float(np.sqrt(np.mean(terrain_arr[:, 2] ** 2)))
        if "terrain_parameters" in signal_arr:
            terrain_params = np.asarray(signal_arr["terrain_parameters"], dtype=float)
            if terrain_params.ndim == 2 and terrain_params.shape[1] == 2 and terrain_params.shape[0] > 0:
                summary["terrain_mu"] = float(terrain_params[-1, 0])
                summary["terrain_f_r"] = float(terrain_params[-1, 1])
        if "mass_hat" in diagnostic_arr:
            mass_hat = np.asarray(diagnostic_arr["mass_hat"], dtype=float).reshape(-1)
            summary["mass_hat_final"] = float(mass_hat[-1])
            summary["mass_hat_span"] = float(np.max(mass_hat) - np.min(mass_hat))
        if "jc_hat" in diagnostic_arr:
            jc_hat = np.asarray(diagnostic_arr["jc_hat"], dtype=float).reshape(-1)
            summary["jc_hat_final"] = float(jc_hat[-1])
            summary["jc_hat_span"] = float(np.max(jc_hat) - np.min(jc_hat))
        if "terrain_mu_hat" in diagnostic_arr:
            terrain_mu_hat = np.asarray(diagnostic_arr["terrain_mu_hat"], dtype=float).reshape(-1)
            summary["terrain_mu_hat_final"] = float(terrain_mu_hat[-1])
            summary["terrain_mu_hat_span"] = float(np.max(terrain_mu_hat) - np.min(terrain_mu_hat))
        if "terrain_f_r_hat" in diagnostic_arr:
            terrain_f_r_hat = np.asarray(diagnostic_arr["terrain_f_r_hat"], dtype=float).reshape(-1)
            summary["terrain_f_r_hat_final"] = float(terrain_f_r_hat[-1])
            summary["terrain_f_r_hat_span"] = float(np.max(terrain_f_r_hat) - np.min(terrain_f_r_hat))
        if "k_mu_hat" in diagnostic_arr:
            k_mu_hat = np.asarray(diagnostic_arr["k_mu_hat"], dtype=float).reshape(-1)
            summary["k_mu_hat_final"] = float(k_mu_hat[-1])
            summary["k_mu_hat_span"] = float(np.max(k_mu_hat) - np.min(k_mu_hat))
        if "k_fr_hat" in diagnostic_arr:
            k_fr_hat = np.asarray(diagnostic_arr["k_fr_hat"], dtype=float).reshape(-1)
            summary["k_fr_hat_final"] = float(k_fr_hat[-1])
            summary["k_fr_hat_span"] = float(np.max(k_fr_hat) - np.min(k_fr_hat))
        if "mass_true" in diagnostic_arr:
            summary["mass_true"] = float(np.asarray(diagnostic_arr["mass_true"], dtype=float).reshape(-1)[-1])
        if "jc_true" in diagnostic_arr:
            summary["jc_true"] = float(np.asarray(diagnostic_arr["jc_true"], dtype=float).reshape(-1)[-1])
        if "terrain_mu_true" in diagnostic_arr:
            summary["terrain_mu_true"] = float(np.asarray(diagnostic_arr["terrain_mu_true"], dtype=float).reshape(-1)[-1])
        if "terrain_f_r_true" in diagnostic_arr:
            summary["terrain_f_r_true"] = float(np.asarray(diagnostic_arr["terrain_f_r_true"], dtype=float).reshape(-1)[-1])
        if "mass_nominal" in diagnostic_arr:
            summary["mass_nominal"] = float(np.asarray(diagnostic_arr["mass_nominal"], dtype=float).reshape(-1)[-1])
        if "jc_nominal" in diagnostic_arr:
            summary["jc_nominal"] = float(np.asarray(diagnostic_arr["jc_nominal"], dtype=float).reshape(-1)[-1])
        if "terrain_mu_nominal" in diagnostic_arr:
            summary["terrain_mu_nominal"] = float(np.asarray(diagnostic_arr["terrain_mu_nominal"], dtype=float).reshape(-1)[-1])
        if "terrain_f_r_nominal" in diagnostic_arr:
            summary["terrain_f_r_nominal"] = float(np.asarray(diagnostic_arr["terrain_f_r_nominal"], dtype=float).reshape(-1)[-1])
        if "k_mu_true" in diagnostic_arr:
            summary["k_mu_true"] = float(np.asarray(diagnostic_arr["k_mu_true"], dtype=float).reshape(-1)[-1])
        if "k_fr_true" in diagnostic_arr:
            summary["k_fr_true"] = float(np.asarray(diagnostic_arr["k_fr_true"], dtype=float).reshape(-1)[-1])
        if "parameter_physical_validity" in diagnostic_arr:
            validity = np.asarray(diagnostic_arr["parameter_physical_validity"], dtype=float)
            if validity.ndim == 2 and validity.shape[1] == 4:
                summary["mass_hat_valid_fraction"] = float(np.mean(validity[:, 0]))
                summary["jc_hat_valid_fraction"] = float(np.mean(validity[:, 1]))
                summary["terrain_mu_hat_valid_fraction"] = float(np.mean(validity[:, 2]))
                summary["terrain_f_r_hat_valid_fraction"] = float(np.mean(validity[:, 3]))
                summary["parameter_physical_all_valid_fraction"] = float(np.mean(np.all(validity > 0.5, axis=1)))
        if "parameter_projection_active" in diagnostic_arr:
            projection = np.asarray(diagnostic_arr["parameter_projection_active"], dtype=float)
            if projection.ndim == 2 and projection.shape[1] == 4:
                summary["mass_hat_projection_fraction"] = float(np.mean(projection[:, 0] > 0.5))
                summary["jc_hat_projection_fraction"] = float(np.mean(projection[:, 1] > 0.5))
                summary["terrain_mu_hat_projection_fraction"] = float(np.mean(projection[:, 2] > 0.5))
                summary["terrain_f_r_hat_projection_fraction"] = float(np.mean(projection[:, 3] > 0.5))

        for estimate_key, truth_key in (
            ("mass_hat_final", "mass_true"),
            ("jc_hat_final", "jc_true"),
            ("terrain_mu_hat_final", "terrain_mu_true"),
            ("terrain_f_r_hat_final", "terrain_f_r_true"),
            ("k_mu_hat_final", "k_mu_true"),
            ("k_fr_hat_final", "k_fr_true"),
        ):
            if estimate_key in summary and truth_key in summary:
                summary[f"{estimate_key.removesuffix('_final')}_true_abs_error_final"] = float(
                    abs(float(summary[estimate_key]) - float(summary[truth_key]))
                )
        for estimate_key, nominal_key in (
            ("mass_hat_final", "mass_nominal"),
            ("jc_hat_final", "jc_nominal"),
            ("terrain_mu_hat_final", "terrain_mu_nominal"),
            ("terrain_f_r_hat_final", "terrain_f_r_nominal"),
        ):
            if estimate_key in summary and nominal_key in summary:
                summary[f"{estimate_key.removesuffix('_final')}_nominal_abs_error_final"] = float(
                    abs(float(summary[estimate_key]) - float(summary[nominal_key]))
                )

        diagnostic_arr["power"] = power[:, None]
        return SimulationResult(
            time=time_arr,
            state=state_arr,
            reference=reference_arr,
            control=control_arr,
            signals=signal_arr,
            diagnostics=diagnostic_arr,
            summary=summary,
        )


ClosedLoopSimulatorCaracciolo = ClosedLoopSimulator
SimulationResultCaracciolo = SimulationResult

__all__ = [
    "ClosedLoopSimulator",
    "ClosedLoopSimulatorCaracciolo",
    "SimulationResult",
    "SimulationResultCaracciolo",
]
