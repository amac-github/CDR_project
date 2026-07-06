# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Torque-level PD baseline for the reduced Caracciolo model.

This controller combines:
- the shared geometric outer loop from the Caracciolo branch
- a simple inner law acting directly on the reduced channels
  `(eta1, eta2)`
- a constant actuator allocation from reduced efforts to left/right wheel
  torques

The design is intentionally simpler than exact feedback linearization or exact
computed torque: it is a baseline that keeps the reduced geometry but avoids
full model cancellation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.controllers.caracciolo_geometric_outer_loop import CaraccioloGeometricOuterLoopBase
from scout_controllers.gains import require_gain
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.outputs import lookahead_output, lookahead_velocity
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.reference_manager import CaraccioloReferenceSample
from scout_model_caracciolo.reduction import reduced_dynamics
from scout_model_caracciolo.state import CaraccioloReducedState


class JointPDCaraccioloController(CaraccioloGeometricOuterLoopBase):
    """Torque-level joint-PD baseline on the reduced Caracciolo model.

    The outer loop is geometric and works on the look-ahead/task variables.
    The inner loop stays at the physical torque layer: it maps the desired
    reduced-motion channels to wheel-side equivalent torques without using the
    dynamic extension or the FL virtual inputs.
    """

    def __init__(self, model: CaraccioloReducedTorqueModelBridge, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        d0 = float(model.config.physical.d0)
        controller_name = self.__class__.__name__
        self.k_eta1 = require_gain(self.gains, "k_eta1", controller_name)
        self.k_eta2 = require_gain(self.gains, "k_eta2", controller_name)
        # Fixed feedforward inertias used by the baseline inner loop.
        # They approximate the longitudinal and yaw-like reduced channels with
        # constant masses instead of using the full state-dependent inversion.
        self.ff_eta1_mass = float(model.config.physical.mass)
        self.ff_eta2_mass = float(
            model.config.physical.mass + model.config.physical.inertia_z / max(d0 * d0, 1.0e-9),
        )
        self.max_torque = require_gain(self.gains, "max_torque", controller_name)

    def _torque_level_joint_pd(
        self,
        car_state: CaraccioloReducedState,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert body commands into torque commands with a reduced-space PD law.

        The outer loop works in body coordinates `[v_x, omega_z]`, while the
        reduced Caracciolo model is naturally written in `[eta1, eta2]`. This
        helper performs:
        1. body-to-reduced reference conversion
        2. PD shaping on the reduced channels
        3. constant left/right torque allocation
        """
        d0 = float(self.model.config.physical.d0)
        mass_eta1 = max(self.ff_eta1_mass, 1.0e-9)
        mass_eta2 = max(self.ff_eta2_mass, 1.0e-9)
        r = float(self.model.config.physical.wheel_radius)
        t = max(float(self.model.config.physical.track_half_width), 1.0e-9)

        # In the reduced Caracciolo coordinates:
        # eta1 = longitudinal look-ahead speed
        # eta2 = -d0 * omega_z
        eta1_des = float(body_cmd[0])
        eta2_des = -d0 * float(body_cmd[1])
        eta1_des_dot = float(body_cmd_dot[0])
        eta2_des_dot = -d0 * float(body_cmd_dot[1])

        e_eta1 = eta1_des - float(car_state.eta1)
        e_eta2 = eta2_des - float(car_state.eta2)

        # For the joint-PD baseline we stay at the physical torque layer.
        # The paper's static-feedback map tau(q, eta, u) is not used here as
        # the control law itself, because that would already turn the inner
        # loop into a model-inversion/static-linearization step. Instead we use
        # fixed channel inertias to shape longitudinal and yaw efforts and only
        # the constant actuator allocation from channel efforts to wheel torques.
        u_cmd = np.array(
            [
                eta1_des_dot + self.k_eta1 * e_eta1,
                eta2_des_dot + self.k_eta2 * e_eta2,
            ],
            dtype=float,
        )
        # Reduced channel efforts -> left/right wheel torques.
        # `torque_common` drives the common longitudinal part, while
        # `torque_diff` creates the differential moment associated with yaw.
        longitudinal_effort = mass_eta1 * float(u_cmd[0])
        yaw_effort = mass_eta2 * float(u_cmd[1])
        torque_common = 0.5 * r * longitudinal_effort
        torque_diff = (r * d0 / (2.0 * t)) * yaw_effort
        tau_cmd = np.array(
            [
                torque_common - torque_diff,
                torque_common + torque_diff,
            ],
            dtype=float,
        )
        tau_cmd = np.clip(tau_cmd, -self.max_torque, self.max_torque)
        eta_reference = np.array([eta1_des, eta2_des, eta1_des_dot, eta2_des_dot], dtype=float)
        eta_error = np.array([e_eta1, e_eta2], dtype=float)
        return tau_cmd, u_cmd, eta_reference, eta_error

    def _nominal_eta_dot_from_torque(
        self,
        car_state: CaraccioloReducedState,
        tau_cmd: np.ndarray,
    ) -> np.ndarray:
        """Reduced dynamics prediction under the nominal reduced model."""
        return np.asarray(reduced_dynamics(car_state, tau_cmd, config=self.model.config), dtype=float)

    def _actual_eta_dot_from_torque(
        self,
        state: np.ndarray,
        tau_cmd: np.ndarray,
    ) -> np.ndarray:
        """Actual reduced acceleration extracted from the plant derivative.

        This can differ from `_nominal_eta_dot_from_torque()` because the plant
        wrapper may include effects not captured by the simple inner baseline.
        """
        state_dot = np.asarray(self.model.state_derivative(state, tau_cmd), dtype=float)
        return np.asarray(state_dot[3:5], dtype=float)

    def _lookahead_acceleration_from_eta_dot(
        self,
        car_state: CaraccioloReducedState,
        eta_dot: np.ndarray,
    ) -> np.ndarray:
        """Map reduced-channel accelerations to look-ahead output acceleration."""
        eta_dot = np.asarray(eta_dot, dtype=float).reshape(2)
        d0 = float(self.model.config.physical.d0)
        # Kinematic coupling term coming from the Caracciolo output dynamics.
        coupling = (float(car_state.eta1) * float(car_state.eta2)) / max(d0, 1.0e-9)
        return np.array(
            [
                np.cos(car_state.theta) * eta_dot[0] + np.sin(car_state.theta) * coupling,
                np.sin(car_state.theta) * eta_dot[0] - np.cos(car_state.theta) * coupling,
            ],
            dtype=float,
        )

    def _path_body_command(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Path branch using the projected path-consistent tracking reference."""
        tracking_reference = self._projected_path_tracking_reference(car_state, reference)
        body_cmd, body_cmd_dot, pose_error = self._trajectory_body_command_from_signals(
            car_state,
            z_ref=np.asarray(tracking_reference["z"], dtype=float),
            yaw_ref=float(tracking_reference["pose"][2]),
            body_ref=np.asarray(tracking_reference["body"], dtype=float),
            body_dot_ref=np.asarray(tracking_reference["body_dot"], dtype=float),
        )
        return body_cmd, body_cmd_dot, pose_error, "path_generic"

    def _posture_body_command(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Terminal posture regulation branch with explicit command derivatives."""
        rho, beta, alpha, _xy_error = self._posture_coordinates(car_state, reference)
        yaw_error = normalize_angle(float(reference.yaw - car_state.theta))
        pose_error = self._lookahead_body_error(car_state, reference.z, reference.yaw)
        if rho <= self.posture_hold_radius and abs(yaw_error) <= self.posture_hold_yaw:
            return np.zeros(2, dtype=float), np.zeros(2, dtype=float), pose_error, "posture_hold"

        _z, v, omega = self._lookahead_state(car_state)
        rho_safe = max(rho, 1.0e-9)

        rho_dot = -v * np.cos(alpha)
        alpha_dot = (v / rho_safe) * np.sin(alpha) - omega
        beta_dot = -(v / rho_safe) * np.sin(alpha)

        # Classical polar posture regulation on the look-ahead output.
        v_cmd = self.posture_k1 * rho * np.cos(alpha)
        v_cmd_dot = self.posture_k1 * (rho_dot * np.cos(alpha) - rho * np.sin(alpha) * alpha_dot)

        omega_geom = self.posture_k_yaw * alpha - self.posture_lambda * beta
        omega_geom_dot = self.posture_k_yaw * alpha_dot - self.posture_lambda * beta_dot

        blend_radius = max(self.posture_yaw_blend_radius, 1.0e-9)
        blend_raw = 1.0 - rho / blend_radius
        blend = float(np.clip(blend_raw, 0.0, 1.0))
        blend_dot = 0.0
        if 0.0 < blend_raw < 1.0:
            # Inside the blend annulus, smoothly shift from "point to target"
            # geometry to pure terminal-yaw regulation.
            blend_dot = -rho_dot / blend_radius
        yaw_error_dot = -omega

        omega_cmd = (1.0 - blend) * omega_geom + blend * self.posture_k_yaw * yaw_error
        omega_cmd_dot = (
            (1.0 - blend) * omega_geom_dot
            - blend_dot * omega_geom
            + blend_dot * self.posture_k_yaw * yaw_error
            + blend * self.posture_k_yaw * yaw_error_dot
        )

        body_cmd = np.array([v_cmd, omega_cmd], dtype=float)
        body_cmd_dot = np.array([v_cmd_dot, omega_cmd_dot], dtype=float)
        return body_cmd, body_cmd_dot, pose_error, "posture_regulation"

    def update(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> CaraccioloTorqueControlStep:
        """Run one controller step and return a torque-level control packet."""
        del t
        dt = max(float(dt), 1.0e-6)
        car_state = CaraccioloReducedState.from_vector(state)
        car_ref = self._require_caracciolo_reference(reference)
        body_cmd, body_cmd_dot, pose_error, outer_mode = self._outer_loop_command(car_state, car_ref)

        # Inner baseline torque synthesis in reduced coordinates.
        tau_cmd, u_cmd, eta_reference, eta_error = self._torque_level_joint_pd(car_state, body_cmd, body_cmd_dot)
        # Compare the nominal reduced model prediction with the actual plant
        # derivative under the same torque command.
        u_cmd_nominal_prediction = self._nominal_eta_dot_from_torque(car_state, tau_cmd)
        u_cmd_applied = self._actual_eta_dot_from_torque(state, tau_cmd)

        # The bridge converts body references into per-wheel kinematic
        # references so downstream logging / wheel-level analysis stays uniform.
        wheel_omega_ref, wheel_alpha_ref = self.model.body_to_wheel_reference(
            float(body_cmd[0]),
            float(body_cmd[1]),
            float(body_cmd_dot[0]),
            float(body_cmd_dot[1]),
        )
        wheel_speed_state = self.model.wheel_speed_from_state(state)
        theta_i = self._update_actual_wheel_positions(wheel_speed_state, dt)
        theta_ref = self._update_reference_wheel_positions(wheel_omega_ref, dt)
        e_theta = theta_i - theta_ref
        e_omega = wheel_speed_state - wheel_omega_ref

        tracking_reference = self._tracking_reference_signals(car_state, car_ref, outer_mode)
        z = lookahead_output(car_state, self.model.config)
        z_dot = lookahead_velocity(car_state)
        z_ddot = self._lookahead_acceleration_from_eta_dot(car_state, u_cmd_applied)
        z_ddot_nominal_prediction = self._lookahead_acceleration_from_eta_dot(car_state, u_cmd_nominal_prediction)
        # Diagnostics are logged in the look-ahead output space because that is
        # the task space of the Caracciolo outer loop.
        e = np.asarray(tracking_reference["z"], dtype=float) - z
        e_dot = np.asarray(tracking_reference["z_dot"], dtype=float) - z_dot
        e_ddot = np.asarray(tracking_reference["z_ddot"], dtype=float) - z_ddot
        e_ddot_nominal_prediction = np.asarray(tracking_reference["z_ddot"], dtype=float) - z_ddot_nominal_prediction

        diagnostics: dict[str, np.ndarray | str] = {
            "controller": "joint_pd_caracciolo",
            "outer_mode": outer_mode,
            "pose_error": pose_error.copy(),
            "joint_error": eta_error.copy(),
            "tracking_error": eta_error.copy(),
            "joint_reference": eta_reference.copy(),
            "body_cmd": body_cmd.copy(),
            "body_cmd_dot": body_cmd_dot.copy(),
            "torque_cmd": tau_cmd.copy(),
            "u_cmd": u_cmd.copy(),
            "u_cmd_applied": u_cmd_applied.copy(),
            "u_cmd_nominal_prediction": u_cmd_nominal_prediction.copy(),
            "tracking_reference_pose": tracking_reference["pose"].copy(),
            "tracking_reference_body": tracking_reference["body"].copy(),
            "tracking_reference_body_dot": tracking_reference["body_dot"].copy(),
            "tracking_reference_z": tracking_reference["z"].copy(),
            "tracking_reference_z_dot": tracking_reference["z_dot"].copy(),
            "tracking_reference_z_ddot": tracking_reference["z_ddot"].copy(),
            "e_theta": e_theta.copy(),
            "e_omega": e_omega.copy(),
            "theta_i": theta_i.copy(),
            "theta_ref": theta_ref.copy(),
            "z1": np.array([eta_error[0]], dtype=float),
            "z2": np.array([eta_error[1]], dtype=float),
            "lookahead_error_0": e.copy(),
            "lookahead_error_1": e_dot.copy(),
            "lookahead_error_2": e_ddot.copy(),
            "lookahead_error_2_nominal_prediction": e_ddot_nominal_prediction.copy(),
            "path_progress_hint": np.array(
                [float(self._path_progress_hint) if self._path_progress_hint is not None else np.nan],
                dtype=float,
            ),
        }
        if outer_mode.startswith("posture"):
            # Extra posture diagnostics: polar coordinates around the goal and
            # terminal yaw mismatch.
            rho, phi, alpha, xy_error = self._posture_coordinates(car_state, car_ref)
            diagnostics["posture_rho"] = np.array([rho], dtype=float)
            diagnostics["posture_phi"] = np.array([phi], dtype=float)
            diagnostics["posture_alpha"] = np.array([alpha], dtype=float)
            diagnostics["posture_yaw_error"] = np.array(
                [normalize_angle(float(car_ref.yaw - car_state.theta))],
                dtype=float,
            )
            diagnostics["posture_xy_error"] = xy_error.copy()
        if outer_mode == "path_generic":
            # Extra path diagnostics in the local tangent/normal frame.
            projected_point, d1, _d2, _projected_progress = self._project_path_geometry(z, car_ref)
            tangent_norm = float(np.linalg.norm(d1))
            path_direction = self._path_direction(car_ref, context="Caracciolo joint-pd diagnostics")
            tangent = (
                path_direction * np.asarray(d1, dtype=float) / tangent_norm
                if tangent_norm > 1.0e-9
                else np.array([np.cos(car_ref.yaw), np.sin(car_ref.yaw)], dtype=float)
            )
            normal = np.array([-tangent[1], tangent[0]], dtype=float)
            delta = np.asarray(projected_point, dtype=float) - z
            diagnostics["path_tangential_error"] = np.array([float(np.dot(tangent, delta))], dtype=float)
            diagnostics["path_lateral_error"] = np.array([float(np.dot(normal, delta))], dtype=float)
            diagnostics["path_heading_error"] = np.array(
                [normalize_angle(float(np.arctan2(tangent[1], tangent[0]) - car_state.theta))],
                dtype=float,
            )

        return CaraccioloTorqueControlStep(
            torque_cmd=tau_cmd.copy(),
            u_cmd=u_cmd.copy(),
            wheel_theta_ref=theta_ref.copy(),
            wheel_omega_ref=wheel_omega_ref.copy(),
            wheel_alpha_ref=wheel_alpha_ref.copy(),
            body_reference=body_cmd.copy(),
            body_reference_dot=body_cmd_dot.copy(),
            diagnostics=diagnostics,
        )
