# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""High-level adapter between the Trojnacki plant and outer simulation/control code."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from scout_model_trojnacki.control_step_trojnacki import TrojnackiControlStep
from scout_model_trojnacki.model_builder import build_model, build_model_from_dict, load_parameter_dict
from scout_model_trojnacki.reference_manager_trojnacki import TrojnackiReferenceManager, TrojnackiReferenceSample
from scout_model_trojnacki.steady_state_trim_trojnacki import TrojnackiCircleTrimResult, TrojnackiCircleTrimSolver
from scout_model_trojnacki.state_trojnacki import TrojnackiState


class TrojnackiModelBridge:
    """Bridge between the Trojnacki plant and the controller/simulation layer."""

    def __init__(
        self,
        *,
        plant=None,
        config_path: str | None = None,
        parameter_data: Mapping[str, Any] | None = None,
        **rover_dynamics_kwargs: Any,
    ) -> None:
        # The bridge can either own its plant instance or wrap one provided by
        # the caller. In both cases we keep a parameter snapshot so auxiliary
        # plants can later be rebuilt from the same baseline configuration.
        self.config_path = config_path
        if parameter_data is None:
            parameter_data_map = load_parameter_dict(config_path)
        else:
            parameter_data_map = copy.deepcopy(dict(parameter_data))
        self.parameter_data = copy.deepcopy(parameter_data_map)
        self.plant = build_model_from_dict(parameter_data_map, **rover_dynamics_kwargs) if plant is None else plant
        self.reference_manager = TrojnackiReferenceManager()
        self.config = SimpleNamespace(
            wheel_base=float(self.plant.kinematics.L),
            track_width=float(self.plant.kinematics.W),
            wheel_radii=np.asarray(self.plant.kinematics.r_i, dtype=float).copy(),
        )
        self._pure_posture_reference = True
        self.circle_trim_solver = TrojnackiCircleTrimSolver(self)

    @property
    def left_radius(self) -> float:
        """Average front-left/back-left rolling radius."""
        return float(np.mean(self.plant.kinematics.r_i[[0, 2]]))

    @property
    def right_radius(self) -> float:
        """Average front-right/back-right rolling radius."""
        return float(np.mean(self.plant.kinematics.r_i[[1, 3]]))

    @staticmethod
    def _set_dotted_parameter(mapping: dict[str, Any], dotted_path: str, value: Any) -> None:
        """Write a value inside a nested parameter mapping using ``a.b.c`` syntax."""
        parts = dotted_path.split(".")
        current = mapping
        for part in parts[:-1]:
            next_value = current.get(part)
            if not isinstance(next_value, dict):
                raise ValueError(f"Cannot set '{dotted_path}': section '{part}' is missing or not a mapping")
            current = next_value
        current[parts[-1]] = value

    def make_parameter_dict(self, parameter_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Clone the stored parameter tree and apply optional dotted-path overrides."""
        parameters = copy.deepcopy(self.parameter_data)
        if parameter_overrides is None:
            return parameters
        for dotted_path, value in parameter_overrides.items():
            self._set_dotted_parameter(parameters, str(dotted_path), copy.deepcopy(value))
        return parameters

    def build_auxiliary_plant(
        self,
        *,
        parameter_overrides: Mapping[str, Any] | None = None,
        **rover_dynamics_kwargs: Any,
    ):
        """Build a temporary plant from the bridge baseline plus local overrides."""
        parameter_dict = self.make_parameter_dict(parameter_overrides)
        return build_model_from_dict(parameter_dict, **rover_dynamics_kwargs)

    def default_state(self) -> np.ndarray:
        """Expose the plant canonical default state vector."""
        return self.plant.default_state()

    def reset_runtime_state(self, state: np.ndarray | None = None) -> None:
        """Reset all mutable runtime helpers that keep integration/trim history."""
        self.reference_manager.reset()
        self.plant.reset_runtime_state(state)
        self.circle_trim_solver.reset()

    def _eq24_levers(self) -> tuple[float, float, float, float]:
        """Return the geometric lever arms used by the planar yaw balance."""
        return self.plant.default_eq24_levers()

    def state_derivative(self, state: np.ndarray, voltage: np.ndarray) -> np.ndarray:
        """Delegate state derivatives to the plant using the bridge default contact geometry."""
        l_f, l_b, w_r, w_l = self._eq24_levers()
        return np.asarray(
            self.plant.state_derivative(
                state=state,
                u_i=voltage,
                x_C=0.0,
                y_C=0.0,
                l_f=l_f,
                l_b=l_b,
                w_r=w_r,
                w_l=w_l,
            ),
            dtype=float,
        )

    @staticmethod
    def _wheel_bench_mode_active(step: TrojnackiControlStep) -> bool:
        """Check whether the controller requested the decoupled wheel-bench dynamics."""
        diagnostics = getattr(step, "diagnostics", {})
        if not isinstance(diagnostics, dict):
            return False
        flag = diagnostics.get("wheel_bench_mode_active")
        if flag is None:
            return False
        arr = np.asarray(flag, dtype=float).reshape(-1)
        return bool(np.any(arr > 0.5))

    def _wheel_bench_state_derivative(self, state: np.ndarray, voltage: np.ndarray) -> np.ndarray:
        """
        Reduced derivative used when only wheel and motor electrical dynamics
        should evolve, keeping the chassis frozen in place.
        """
        troj_state = TrojnackiState.from_vector(state)
        voltage = np.asarray(voltage, dtype=float).reshape(4)
        tau_i = self.plant.drive.eq_28_wheel_torque(troj_state.current)
        epsilon_i = self.plant.wheel.eq_26_forward_wheel_dynamics(
            tau_i=tau_i,
            F_Aix=np.zeros(4, dtype=float),
            F_Aiz=np.zeros(4, dtype=float),
            omega_i=troj_state.wheel_omega,
        )
        di_i_dt = self.plant.drive.eq_28_current_dynamics(
            u_i=voltage,
            i_i=troj_state.current,
            omega_i=troj_state.wheel_omega,
        )
        derivative = np.zeros(14, dtype=float)
        derivative[6:10] = np.asarray(epsilon_i, dtype=float)
        derivative[10:14] = np.asarray(di_i_dt, dtype=float)
        return derivative

    def integrate_control_step(self, state: np.ndarray, step: TrojnackiControlStep, dt: float) -> np.ndarray:
        """Advance the continuous plant one control interval using classical RK4."""
        x0 = np.asarray(state, dtype=float).reshape(14)
        u = np.asarray(step.voltage, dtype=float).reshape(4)
        dt = float(dt)
        if self._wheel_bench_mode_active(step):
            # In wheel-bench mode the translational/rotational body states are
            # intentionally held fixed after integration.
            k1 = self._wheel_bench_state_derivative(x0, u)
            k2 = self._wheel_bench_state_derivative(x0 + 0.5 * dt * k1, u)
            k3 = self._wheel_bench_state_derivative(x0 + 0.5 * dt * k2, u)
            k4 = self._wheel_bench_state_derivative(x0 + dt * k3, u)
            x_next = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            x_next[0:6] = x0[0:6]
            return x_next
        k1 = self.state_derivative(x0, u)
        k2 = self.state_derivative(x0 + 0.5 * dt * k1, u)
        k3 = self.state_derivative(x0 + 0.5 * dt * k2, u)
        k4 = self.state_derivative(x0 + dt * k3, u)
        return x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def pose_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract ``[x, y, yaw]`` from the canonical 14-state vector."""
        return TrojnackiState.from_vector(state).pose

    def body_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract the reduced body state ``[v_Rx, omega_z]``."""
        return TrojnackiState.from_vector(state).body

    def body_full_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract the full planar body state ``[v_Rx, v_Ry, omega_z]``."""
        return TrojnackiState.from_vector(state).body_full

    def wheel_speed_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract wheel angular speeds in the canonical wheel ordering."""
        return TrojnackiState.from_vector(state).wheel_omega.copy()

    def current_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract motor armature currents in the canonical wheel ordering."""
        return TrojnackiState.from_vector(state).current.copy()

    def body_to_wheel_reference(
        self,
        v_ref: float,
        omega_ref: float,
        a_ref: float = 0.0,
        alpha_ref: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert a differential-drive style body reference into wheel-space
        angular speed/acceleration references.
        """
        half_track = 0.5 * float(self.plant.kinematics.W)
        left_long = float(v_ref) - half_track * float(omega_ref)
        right_long = float(v_ref) + half_track * float(omega_ref)
        left_long_dot = float(a_ref) - half_track * float(alpha_ref)
        right_long_dot = float(a_ref) + half_track * float(alpha_ref)
        left = left_long / max(self.left_radius, 1.0e-9)
        right = right_long / max(self.right_radius, 1.0e-9)
        left_dot = left_long_dot / max(self.left_radius, 1.0e-9)
        right_dot = right_long_dot / max(self.right_radius, 1.0e-9)
        return (
            np.array([left, right, left, right], dtype=float),
            np.array([left_dot, right_dot, left_dot, right_dot], dtype=float),
        )

    def wheel_to_body_reference(
        self,
        wheel_omega: np.ndarray,
        wheel_alpha: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert wheel-space references back to the equivalent body linear and
        yaw motion, averaging front/back wheels on each side.
        """
        wheel_omega = np.asarray(wheel_omega, dtype=float).reshape(4)
        left_long = self.left_radius * float(np.mean(wheel_omega[[0, 2]]))
        right_long = self.right_radius * float(np.mean(wheel_omega[[1, 3]]))
        v_ref = 0.5 * (left_long + right_long)
        omega_ref = (right_long - left_long) / max(float(self.plant.kinematics.W), 1.0e-9)
        if wheel_alpha is None:
            return np.array([v_ref, omega_ref], dtype=float), np.zeros(2, dtype=float)

        wheel_alpha = np.asarray(wheel_alpha, dtype=float).reshape(4)
        left_long_dot = self.left_radius * float(np.mean(wheel_alpha[[0, 2]]))
        right_long_dot = self.right_radius * float(np.mean(wheel_alpha[[1, 3]]))
        a_ref = 0.5 * (left_long_dot + right_long_dot)
        alpha_ref = (right_long_dot - left_long_dot) / max(float(self.plant.kinematics.W), 1.0e-9)
        return np.array([v_ref, omega_ref], dtype=float), np.array([a_ref, alpha_ref], dtype=float)

    def solve_circle_trim(
        self,
        v_ref: float,
        omega_ref: float,
    ) -> TrojnackiCircleTrimResult | None:
        """Solve the steady-state circle trim associated with a body motion pair."""
        return self.circle_trim_solver.solve(v_ref, omega_ref)

    @staticmethod
    def _path_scalar(path_data: dict[str, Any], key: str, default: float = 0.0) -> float:
        """Read a scalar from ``path_data`` with a numeric default."""
        value = path_data.get(key, default)
        return float(value)

    @staticmethod
    def _path_vector(path_data: dict[str, Any], key: str) -> np.ndarray | None:
        """Read a 4-entry wheel-ordered vector from ``path_data`` if present."""
        if key not in path_data:
            return None
        value = np.asarray(path_data[key], dtype=float)
        if value.shape != (4,):
            raise ValueError(f"path_data['{key}'] must be shape (4,)")
        return value

    def initial_state_from_reference(self, reference: TrojnackiReferenceSample) -> np.ndarray:
        """
        Build a consistent initial state for a reference, optionally applying
        path-specific offsets used by scenarios and identification routines.
        """
        if str(reference.path_data.get("task_kind", "")).strip().lower() == "posture":
            return self.default_state()

        path_data = dict(reference.path_data)
        wheel_omega = np.asarray(reference.wheel_omega, dtype=float)
        if wheel_omega.shape != (4,) or not np.all(np.isfinite(wheel_omega)):
            # If the reference did not explicitly provide wheel speeds, infer
            # them from the body motion request.
            wheel_omega, _wheel_alpha = self.body_to_wheel_reference(reference.v_x, reference.omega_z)

        wheel_omega_offset = self._path_vector(path_data, "initial_offset_wheel_omega")
        if wheel_omega_offset is not None:
            wheel_omega = wheel_omega + wheel_omega_offset

        state = TrojnackiState(
            x=float(reference.x) + self._path_scalar(path_data, "initial_offset_x", 0.0),
            y=float(reference.y) + self._path_scalar(path_data, "initial_offset_y", 0.0),
            yaw=float(reference.yaw) + self._path_scalar(path_data, "initial_offset_yaw", 0.0),
            v_Rx=float(reference.v_x) + self._path_scalar(path_data, "initial_offset_v_rx", 0.0),
            v_Ry=self._path_scalar(path_data, "initial_offset_v_ry", 0.0),
            omega_z=float(reference.omega_z) + self._path_scalar(path_data, "initial_offset_omega_z", 0.0),
            wheel_omega=wheel_omega.copy(),
            current=np.zeros(4, dtype=float),
        )
        return state.as_vector()

    def _populate_reference_wheels(self, reference: TrojnackiReferenceSample) -> TrojnackiReferenceSample:
        """
        Ensure every reference carries wheel-space signals, even when it was
        originally specified only in body/output coordinates.
        """
        if str(reference.reference_mode).strip().lower() == "wheel":
            wheel_omega = np.asarray(reference.wheel_omega, dtype=float)
            wheel_alpha = np.asarray(reference.wheel_alpha, dtype=float)
            if wheel_omega.shape == (4,) and np.all(np.isfinite(wheel_omega)):
                reference.wheel_omega[:] = wheel_omega
            else:
                # Recover missing wheel references from the body-level request.
                wheel_omega, wheel_alpha = self.body_to_wheel_reference(
                    reference.v_x,
                    reference.omega_z,
                    reference.a_x,
                    reference.alpha_z,
                )
                reference.wheel_omega[:] = wheel_omega
                reference.wheel_alpha[:] = wheel_alpha
            if wheel_alpha.shape == (4,) and np.all(np.isfinite(wheel_alpha)):
                reference.wheel_alpha[:] = wheel_alpha
            return reference
        wheel_omega, wheel_alpha = self.body_to_wheel_reference(
            reference.v_x,
            reference.omega_z,
            reference.a_x,
            reference.alpha_z,
        )
        reference.wheel_omega[:] = wheel_omega
        reference.wheel_alpha[:] = wheel_alpha
        return reference

    def make_reference(
        self,
        *,
        time: float,
        reference_mode: str = "trajectory",
        x: float = 0.0,
        y: float = 0.0,
        yaw: float = 0.0,
        v_x: float = 0.0,
        omega_z: float = 0.0,
        a_x: float = 0.0,
        alpha_z: float = 0.0,
        jerk_x: float = 0.0,
        wheel_theta: np.ndarray | None = None,
        wheel_omega: np.ndarray | None = None,
        wheel_alpha: np.ndarray | None = None,
        path_data: dict[str, Any] | None = None,
    ) -> TrojnackiReferenceSample:
        """Create a reference sample from explicit pose/body motion quantities."""
        reference = self.reference_manager.from_explicit_body_motion(
            time=time,
            reference_mode=reference_mode,
            x=x,
            y=y,
            yaw=yaw,
            v_x=v_x,
            omega_z=omega_z,
            a_x=a_x,
            alpha_z=alpha_z,
            jerk_x=jerk_x,
            wheel_theta=wheel_theta,
            wheel_omega=wheel_omega,
            wheel_alpha=wheel_alpha,
            path_data=path_data,
        )
        return self._populate_reference_wheels(reference)

    def make_output_reference(
        self,
        *,
        time: float,
        reference_mode: str = "trajectory",
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
        z_dddot: np.ndarray,
        path_data: dict[str, Any] | None = None,
        x: float | None = None,
        y: float | None = None,
        yaw: float | None = None,
        v_x: float | None = None,
        omega_z: float | None = None,
        a_x: float | None = None,
        alpha_z: float | None = None,
    ) -> TrojnackiReferenceSample:
        """Create a reference from output-space trajectories and fill wheel signals."""
        reference = self.reference_manager.from_output_trajectory(
            time=time,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            reference_mode=reference_mode,
            path_data=path_data,
            x=x,
            y=y,
            yaw=yaw,
            v_x=v_x,
            omega_z=omega_z,
            a_x=a_x,
            alpha_z=alpha_z,
        )
        return self._populate_reference_wheels(reference)

    def compute_signals(
        self,
        state: np.ndarray,
        reference: TrojnackiReferenceSample | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Assemble the diagnostic signal bundle consumed by controllers, loggers
        and analysis code.
        """
        troj_state = TrojnackiState.from_vector(state)
        if (
            reference is not None
            and str(reference.reference_mode).strip().lower() == "wheel"
            and str(reference.path_data.get("task_kind", "")).strip().lower() == "identification_excitation"
        ):
            # Identification wheel-bench experiments bypass contact/slip logic,
            # so the unavailable contact quantities are reported as zeros.
            tau_i = self.plant.drive.eq_28_wheel_torque(troj_state.current)
            zeros4 = np.zeros(4, dtype=float)
            return {
                "pose": troj_state.pose.copy(),
                "body": troj_state.body_full.copy(),
                "state_pose": troj_state.pose.copy(),
                "state_body": troj_state.body.copy(),
                "state_body_full": troj_state.body_full.copy(),
                "state_wheel_omega": troj_state.wheel_omega.copy(),
                "state_current": troj_state.current.copy(),
                "lookahead_output": np.array([troj_state.x, troj_state.y], dtype=float),
                "lookahead_velocity": np.zeros(2, dtype=float),
                "lambda_i": zeros4.copy(),
                "lambda_i_raw": zeros4.copy(),
                "alpha_i": zeros4.copy(),
                "alpha_i_raw": zeros4.copy(),
                "F_Aix": zeros4.copy(),
                "F_Aiy": zeros4.copy(),
                "F_Aiz": zeros4.copy(),
                "tau_i": np.asarray(tau_i, dtype=float).copy(),
                "p_i": np.zeros(4, dtype=float),
                "solver_residual": zeros4.copy(),
                "solver_iterations": np.array([0.0], dtype=float),
                "solver_converged": np.array([1.0], dtype=float),
                "slip_activity": zeros4.copy(),
                "z_error": np.asarray(reference.z, dtype=float) - np.array([troj_state.x, troj_state.y], dtype=float),
                "body_error": np.array(
                    [
                        float(reference.v_x) - troj_state.v_Rx,
                        float(reference.omega_z) - troj_state.omega_z,
                    ],
                    dtype=float,
                ),
            }
        l_f, l_b, w_r, w_l = self._eq24_levers()
        snapshot = self.plant.audit_snapshot(
            state=state,
            u_i=np.zeros(4, dtype=float),
            x_C=0.0,
            y_C=0.0,
            l_f=l_f,
            l_b=l_b,
            w_r=w_r,
            w_l=w_l,
        )
        c = float(np.cos(troj_state.yaw))
        s = float(np.sin(troj_state.yaw))
        # Convert body-frame linear velocity into world coordinates for the
        # lookahead/output channels expected by outer tracking code.
        world_velocity = np.array(
            [
                troj_state.v_Rx * c - troj_state.v_Ry * s,
                troj_state.v_Rx * s + troj_state.v_Ry * c,
            ],
            dtype=float,
        )
        signals = {
            "pose": troj_state.pose.copy(),
            "body": troj_state.body_full.copy(),
            "state_pose": troj_state.pose.copy(),
            "state_body": troj_state.body.copy(),
            "state_body_full": troj_state.body_full.copy(),
            "state_wheel_omega": troj_state.wheel_omega.copy(),
            "state_current": troj_state.current.copy(),
            "lookahead_output": np.array([troj_state.x, troj_state.y], dtype=float),
            "lookahead_velocity": world_velocity,
            "lambda_i": np.asarray(snapshot["lambda_i_eff"], dtype=float).copy(),
            "lambda_i_raw": np.asarray(snapshot["lambda_i"], dtype=float).copy(),
            "alpha_i": np.asarray(snapshot["alpha_i_eff"], dtype=float).copy(),
            "alpha_i_raw": np.asarray(snapshot["alpha_i"], dtype=float).copy(),
            "F_Aix": np.asarray(snapshot["F_Aix"], dtype=float).copy(),
            "F_Aiy": np.asarray(snapshot["F_Aiy"], dtype=float).copy(),
            "F_Aiz": np.asarray(snapshot["F_Aiz"], dtype=float).copy(),
            "tau_i": np.asarray(snapshot["tau_i"], dtype=float).copy(),
            "p_i": np.asarray(snapshot["p_i"], dtype=float).copy(),
            "solver_residual": np.asarray(snapshot["solver_residual"], dtype=float).copy(),
            "solver_iterations": np.array([float(snapshot["solver_iterations"])], dtype=float),
            "solver_converged": np.array([1.0 if bool(snapshot["solver_converged"]) else 0.0], dtype=float),
            "slip_activity": np.asarray(snapshot["slip_activity"], dtype=float).copy(),
        }
        if reference is not None:
            signals["z_error"] = np.asarray(reference.z, dtype=float) - signals["lookahead_output"]
            signals["body_error"] = np.array(
                [
                    float(reference.v_x) - troj_state.v_Rx,
                    float(reference.omega_z) - troj_state.omega_z,
                ],
                dtype=float,
            )
        return signals


__all__ = ["TrojnackiModelBridge"]
