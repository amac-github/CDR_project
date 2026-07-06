# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Bridge for the reduced torque-level Caracciolo model.

This module provides the orchestration layer for the five-state Caracciolo
plant that lives below the dynamic-extension / FL branch. Its responsibilities
mirror those of the extended bridge, but with torque commands as the physical
input and without FL-specific diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.outputs import lookahead_output, lookahead_velocity
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    reduced_dynamics,
    terrain_disturbance_from_state,
)
from scout_model_caracciolo.state import CaraccioloReducedState


class CaraccioloReducedTorqueModelBridge:
    """Bridge for the reduced torque-level Caracciolo model.

    This bridge corresponds to the paper layer before the dynamic extension used
    by feedback linearization. The state is `[X, Y, theta, eta1, eta2]` and the
    physical command is `[tau1, tau2]`.
    """

    def __init__(
        self,
        config: CaraccioloConfig | None = None,
        *,
        plant_config: CaraccioloConfig | None = None,
        terrain_mu: float = 0.0,
        terrain_f_r: float = 0.0,
    ) -> None:
        """Create the reduced bridge with optional plant/controller mismatch.

        `config` is the controller/reference-side configuration.
        `plant_config` is the actual reduced plant used for propagation.
        `terrain_mu` and `terrain_f_r` inject optional reduced disturbance
        effects into the propagated dynamics.
        """
        self.config = load_config() if config is None else config
        self.plant_config = self.config if plant_config is None else plant_config
        self.reference_manager = CaraccioloReferenceManager(self.config)
        self.terrain_mu = float(terrain_mu)
        self.terrain_f_r = float(terrain_f_r)
        if self.terrain_mu < 0.0:
            raise ValueError("terrain_mu must be nonnegative for Caracciolo reduced plant")
        if self.terrain_f_r < 0.0:
            raise ValueError("terrain_f_r must be nonnegative for Caracciolo reduced plant")

    def _plant_disturbance(self, state: CaraccioloReducedState | np.ndarray) -> TerrainDisturbance:
        """Return the reduced terrain disturbance acting on the actual plant."""
        reduced = state if isinstance(state, CaraccioloReducedState) else CaraccioloReducedState.from_vector(state)
        if self.terrain_mu <= 0.0 and self.terrain_f_r <= 0.0:
            return TerrainDisturbance()
        return terrain_disturbance_from_state(
            reduced,
            mu=self.terrain_mu,
            f_r=self.terrain_f_r,
            config=self.plant_config,
        )

    @staticmethod
    def _path_value(path_data: dict[str, Any], key: str) -> Any:
        """Fetch a required path-metadata field with a clear error message."""
        if key not in path_data:
            raise KeyError(f"Caracciolo reduced reference is missing required path_data['{key}']")
        return path_data[key]

    def default_state(self) -> np.ndarray:
        """Return the default reduced state in canonical vector form."""
        return CaraccioloReducedState().as_vector()

    def initial_state_from_reference(self, reference: CaraccioloReferenceSample) -> np.ndarray:
        """Build an initial reduced state consistent with a reference sample."""
        if "task_kind" in reference.path_data and reference.path_data["task_kind"] == "posture":
            # Static posture references start from the neutral reduced state.
            return self.default_state()
        path_data = dict(reference.path_data)
        return CaraccioloReducedState(
            X=float(reference.x) + float(self._path_value(path_data, "initial_offset_x")),
            Y=float(reference.y) + float(self._path_value(path_data, "initial_offset_y")),
            theta=float(reference.yaw) + float(self._path_value(path_data, "initial_offset_yaw")),
            eta1=float(reference.v_x) + float(self._path_value(path_data, "initial_offset_eta1")),
            eta2=-self.plant_config.physical.d0 * float(reference.omega_z)
            + float(self._path_value(path_data, "initial_offset_eta2")),
        ).as_vector()

    def reset_runtime_state(self, state: np.ndarray | None = None) -> None:
        """Reset bridge-side runtime memory.

        As in the extended bridge, the relevant stateful element here is the
        heading continuity cache maintained by the reference manager.
        """
        self.reference_manager.reset()

    def state_derivative(self, state: np.ndarray, torque_cmd: np.ndarray) -> np.ndarray:
        """Return the derivative of the reduced 5-state plant under wheel torques."""
        reduced = CaraccioloReducedState.from_vector(state)
        tau = np.asarray(torque_cmd, dtype=float).reshape(-1)
        if tau.shape[0] != 2:
            raise ValueError("torque_cmd must contain exactly two elements [tau1, tau2]")
        eta_dot = np.asarray(
            reduced_dynamics(
                reduced,
                tau,
                disturbance=self._plant_disturbance(reduced),
                config=self.plant_config,
            ),
            dtype=float,
        )
        # The first three equations reconstruct the chassis pose evolution from
        # the reduced pseudo-velocities, while the last two are the actual
        # reduced accelerations produced by the wheel torques.
        return np.array(
            [
                np.cos(reduced.theta) * reduced.eta1 - np.sin(reduced.theta) * reduced.eta2,
                np.sin(reduced.theta) * reduced.eta1 + np.cos(reduced.theta) * reduced.eta2,
                -reduced.eta2 / self.plant_config.physical.d0,
                eta_dot[0],
                eta_dot[1],
            ],
            dtype=float,
        )

    def integrate_control_step(self, state: np.ndarray, step: CaraccioloTorqueControlStep, dt: float) -> np.ndarray:
        """Advance the reduced plant by one RK4 step using wheel torques."""
        tau = getattr(step, "torque_cmd", None)
        if tau is None:
            raise ValueError("Caracciolo torque step must expose torque_cmd explicitly")
        x0 = np.asarray(state, dtype=float).reshape(-1)
        dt = float(dt)
        k1 = self.state_derivative(x0, tau)
        k2 = self.state_derivative(x0 + 0.5 * dt * k1, tau)
        k3 = self.state_derivative(x0 + 0.5 * dt * k2, tau)
        k4 = self.state_derivative(x0 + dt * k3, tau)
        return x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def pose_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract `[X, Y, theta]` from the reduced state vector."""
        reduced = CaraccioloReducedState.from_vector(state)
        return reduced.pose.copy()

    def body_from_state(self, state: np.ndarray) -> np.ndarray:
        """Return the bridge body view `[v_x, omega_z]`.

        Internally the reduced Caracciolo state stores `eta2 = -d0 * omega_z`,
        so the yaw rate is reconstructed from that pseudo-velocity coordinate.
        """
        reduced = CaraccioloReducedState.from_vector(state)
        omega_z = -reduced.eta2 / self.plant_config.physical.d0
        return np.array([reduced.eta1, omega_z], dtype=float)

    def body_to_wheel_reference(
        self,
        v_ref: float,
        omega_ref: float,
        a_ref: float = 0.0,
        alpha_ref: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert body-level references into 4-wheel angular references.

        In the planar skid-steer model, front and rear wheels on the same side
        share the same kinematic reference.
        """
        half_track = self.config.physical.t
        radius = self.config.physical.r
        left = (v_ref - half_track * omega_ref) / max(radius, 1.0e-9)
        right = (v_ref + half_track * omega_ref) / max(radius, 1.0e-9)
        left_dot = (a_ref - half_track * alpha_ref) / max(radius, 1.0e-9)
        right_dot = (a_ref + half_track * alpha_ref) / max(radius, 1.0e-9)
        return (
            np.array([left, right, left, right], dtype=float),
            np.array([left_dot, right_dot, left_dot, right_dot], dtype=float),
        )

    def wheel_to_body_reference(
        self,
        wheel_omega: np.ndarray,
        wheel_alpha: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert wheel angular references back into `[v_x, omega_z]` form."""
        wheel_omega = np.asarray(wheel_omega, dtype=float)
        left = float(0.5 * (wheel_omega[0] + wheel_omega[2]))
        right = float(0.5 * (wheel_omega[1] + wheel_omega[3]))
        v_ref = 0.5 * self.config.physical.r * (left + right)
        omega_ref = self.config.physical.r * (right - left) / max(2.0 * self.config.physical.t, 1.0e-9)
        if wheel_alpha is None:
            return np.array([v_ref, omega_ref], dtype=float), np.zeros(2, dtype=float)
        wheel_alpha = np.asarray(wheel_alpha, dtype=float)
        left_dot = float(0.5 * (wheel_alpha[0] + wheel_alpha[2]))
        right_dot = float(0.5 * (wheel_alpha[1] + wheel_alpha[3]))
        a_ref = 0.5 * self.config.physical.r * (left_dot + right_dot)
        alpha_ref = self.config.physical.r * (right_dot - left_dot) / max(2.0 * self.config.physical.t, 1.0e-9)
        return np.array([v_ref, omega_ref], dtype=float), np.array([a_ref, alpha_ref], dtype=float)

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
        path_data: dict[str, Any],
    ) -> CaraccioloReferenceSample:
        """Build a reference starting from explicit chassis kinematics.

        This helper first computes the corresponding look-ahead output chain and
        then delegates to `make_output_reference()`.
        """
        d0 = float(self.config.physical.d0)
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        # Forward-map the body kinematics into the Caracciolo output
        # coordinates used by the reduced branch tooling.
        z = np.array([x + d0 * np.cos(yaw), y + d0 * np.sin(yaw)], dtype=float)
        z_dot = np.array([v_x * c, v_x * s], dtype=float)
        z_ddot = np.array(
            [
                a_x * c - v_x * omega_z * s,
                a_x * s + v_x * omega_z * c,
            ],
            dtype=float,
        )
        z_dddot = np.array(
            [
                jerk_x * c
                - 2.0 * a_x * omega_z * s
                - v_x * alpha_z * s
                - v_x * omega_z * omega_z * c,
                jerk_x * s
                + 2.0 * a_x * omega_z * c
                + v_x * alpha_z * c
                - v_x * omega_z * omega_z * s,
            ],
            dtype=float,
        )
        return self.make_output_reference(
            time=time,
            reference_mode=reference_mode,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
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

    def make_output_reference(
        self,
        *,
        time: float,
        reference_mode: str = "trajectory",
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
        z_dddot: np.ndarray,
        path_data: dict[str, Any],
        x: float | None = None,
        y: float | None = None,
        yaw: float | None = None,
        v_x: float | None = None,
        omega_z: float | None = None,
        a_x: float | None = None,
        alpha_z: float | None = None,
        jerk_x: float | None = None,
        wheel_theta: np.ndarray | None = None,
        wheel_omega: np.ndarray | None = None,
        wheel_alpha: np.ndarray | None = None,
    ) -> CaraccioloReferenceSample:
        """Build a reference directly from the output-space derivative chain."""
        reference = self.reference_manager.from_output_trajectory(
            time=time,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            reference_mode=reference_mode,
            path_data=dict(path_data),
            x=x,
            y=y,
            yaw=yaw,
            v_x=v_x,
            omega_z=omega_z,
            a_x=a_x,
            alpha_z=alpha_z,
            jerk_x=jerk_x,
        )
        # Optional wheel overrides let callers inject wheel-level references
        # explicitly instead of using the ones synthesized by the reference
        # manager from planar motion.
        if wheel_theta is not None:
            reference.wheel_theta[:] = np.asarray(wheel_theta, dtype=float)
        if wheel_omega is not None:
            reference.wheel_omega[:] = np.asarray(wheel_omega, dtype=float)
        if wheel_alpha is not None:
            reference.wheel_alpha[:] = np.asarray(wheel_alpha, dtype=float)
        return reference

    def wheel_speed_from_state(self, state: np.ndarray) -> np.ndarray:
        """Recover nominal wheel angular speeds from the current body motion."""
        body = self.body_from_state(state)
        wheel_omega, _ = self.body_to_wheel_reference(body[0], body[1])
        return wheel_omega

    def current_from_state(self, state: np.ndarray) -> np.ndarray:
        """Return electrical-current state view.

        The reduced torque-level Caracciolo plant has no motor-current states,
        so this returns an empty vector for API compatibility with other model
        branches.
        """
        return np.zeros(0, dtype=float)

    def compute_signals(self, state: np.ndarray, reference: CaraccioloReferenceSample | None = None) -> dict[str, np.ndarray]:
        """Export native reduced-branch signals for logging and analysis.

        This bridge exposes look-ahead geometry and terrain disturbance, but
        intentionally omits FL-only health indicators such as decoupling
        determinant/conditioning.
        """
        reduced = CaraccioloReducedState.from_vector(state)
        body = self.body_from_state(state)
        wheel_omega = self.wheel_speed_from_state(state)
        disturbance = self._plant_disturbance(reduced)
        signals = {
            "pose": reduced.pose,
            "body": np.array([body[0], reduced.eta2, body[1]], dtype=float),
            "state_pose": reduced.pose.copy(),
            "state_body": body.copy(),
            "state_wheel_omega": wheel_omega.copy(),
            "lookahead_output": lookahead_output(reduced, self.plant_config),
            "lookahead_velocity": lookahead_velocity(reduced),
            "terrain_disturbance": np.array(
                [disturbance.R_x, disturbance.F_y, disturbance.M_r],
                dtype=float,
            ),
            "terrain_parameters": np.array([self.terrain_mu, self.terrain_f_r], dtype=float),
        }
        if reference is not None and hasattr(reference, "z"):
            # With a reference available, add only the output-space tracking
            # errors that are meaningful for the reduced torque branch.
            z = signals["lookahead_output"]
            z_dot = signals["lookahead_velocity"]
            signals.update(
                {
                    "z_error": np.asarray(reference.z, dtype=float) - z,
                    "z_dot_error": np.asarray(reference.z_dot, dtype=float) - z_dot,
                }
            )
        return signals

    def straight_reference(self, time: float, **kwargs: Any) -> CaraccioloReferenceSample:
        """Forward to the reference manager straight-line generator."""
        return self.reference_manager.straight(time, **kwargs)

    def circle_reference(self, time: float, **kwargs: Any) -> CaraccioloReferenceSample:
        """Forward to the reference manager circle generator."""
        return self.reference_manager.circle(time, **kwargs)

    def track_circle_reference(self, time: float, **kwargs: Any) -> CaraccioloReferenceSample:
        """Forward to the reference manager circle path-tracking generator."""
        return self.reference_manager.track_circle(time, **kwargs)

    def figure8_reference(self, time: float, **kwargs: Any) -> CaraccioloReferenceSample:
        """Forward to the reference manager figure-eight generator."""
        return self.reference_manager.figure8(time, **kwargs)
