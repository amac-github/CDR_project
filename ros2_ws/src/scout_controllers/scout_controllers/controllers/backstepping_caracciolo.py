# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Backstepping controller for the reduced Caracciolo model.

This file combines:
- the shared geometric outer loop of the Caracciolo branch
- a backstepping design on the reduced constrained dynamics
- torque-level actuation through the exact reduced model inversion

Compared with the computed-torque controller, the inner law here is shaped
explicitly around a Lyapunov construction: the outer loop provides the
stabilizing virtual reference `Gamma(e)`, and the reduced pseudovelocity
dynamics are then coupled to the error coordinates through the backstepping
gradient term.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_controllers.controllers.caracciolo_geometric_outer_loop import CaraccioloGeometricOuterLoopBase
from scout_controllers.common_math import normalize_angle
from scout_controllers.gains import require_gain
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.outputs import lookahead_output, lookahead_velocity
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.reference_manager import CaraccioloReferenceSample
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    constrained_dynamics_components,
    reduced_dynamics,
)
from scout_model_caracciolo.state import CaraccioloReducedState


class BacksteppingCaraccioloController(CaraccioloGeometricOuterLoopBase):
    """Backstepping on the reduced constrained Caracciolo dynamics.

    The controller is built on the five-state constrained model

        q_dot = S(q) nu
        Mc(q) nu_dot + h_c(q, nu) = Bc(q) tau ,

    using the general backstepping construction of rob2. The geometric
    outer-loop provides the kinematic stabilizing law `nu = Gamma(e)` and its
    derivative. The inner loop then shapes the pseudovelocity dynamics with the
    Lyapunov coupling term `-g(e)^T V_e`, and solves the exact reduced
    constrained dynamics for the physical wheel-side equivalent torques.
    """

    def __init__(self, model: CaraccioloReducedTorqueModelBridge, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        controller_name = self.__class__.__name__
        # Backstepping gains on the reduced pseudovelocity channels.
        self.k_bs_eta1 = require_gain(self.gains, "k_bs_eta1", controller_name)
        self.k_bs_eta2 = require_gain(self.gains, "k_bs_eta2", controller_name)
        # Diagonal scaling matrix `P` used in the Lyapunov/backstepping design.
        self.p_bs_eta1 = require_gain(self.gains, "p_bs_eta1", controller_name)
        self.p_bs_eta2 = require_gain(self.gains, "p_bs_eta2", controller_name)
        self.max_torque = require_gain(self.gains, "max_torque", controller_name)

    def _yaw_potential_scale(self, outer_mode: str) -> float:
        """Select the yaw-potential scaling used by the generic Lyapunov term."""
        if outer_mode.startswith("posture"):
            return 1.0 / max(self.posture_k_yaw, 1.0e-9)
        return 1.0 / max(self.lambda_track_y, 1.0e-9)

    def _generic_lyapunov_gradient_term(self, pose_error: np.ndarray, outer_mode: str) -> np.ndarray:
        """Gradient contribution `g(e)^T V_e` for trajectory/path modes."""
        e1, _e2, e3 = np.asarray(pose_error, dtype=float)
        d0 = float(self.model.config.physical.d0)
        yaw_scale = self._yaw_potential_scale(outer_mode)
        # With the standard body-error kinematics driven by nu = [eta1, eta2],
        # choosing V = 1/2(e1^2 + e2^2) + c(1 - cos(e3)) yields
        # g(e)^T V_e = [-e1, c * sin(e3) / d0]^T.
        return np.array(
            [
                -e1,
                yaw_scale * np.sin(e3) / max(d0, 1.0e-9),
            ],
            dtype=float,
        )

    @staticmethod
    def _sinc(angle: float) -> float:
        """Numerically stable `sin(angle) / angle` for the posture branch."""
        if abs(angle) < 1.0e-4:
            angle2 = angle * angle
            return 1.0 - angle2 / 6.0 + (angle2 * angle2) / 120.0
        return float(np.sin(angle) / angle)

    @staticmethod
    def _sinc_derivative(angle: float) -> float:
        """Derivative of `sinc(angle)` with a small-angle expansion near zero."""
        if abs(angle) < 1.0e-4:
            angle2 = angle * angle
            return -angle / 3.0 + (angle * angle2) / 30.0
        return float((angle * np.cos(angle) - np.sin(angle)) / (angle * angle))

    def _posture_backstepping_coordinates(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[float, float, float, np.ndarray]:
        """Posture-error polar coordinates used by the theorem-level branch.

        The internal convention follows the branch derivation:
        - `rho`: distance to the look-ahead goal
        - `beta`: heading-to-target term
        - `phi`: terminal-heading mismatch term
        """
        # Polar coordinates of the lookahead-point posture error.
        # We keep the internal convention (phi, beta) used by the theorem-level
        # branch and expose standard aliases in diagnostics later on.
        z = lookahead_output(car_state, self.model.config)
        dx = float(reference.z[0] - z[0])
        dy = float(reference.z[1] - z[1])
        rho = float(np.hypot(dx, dy))
        gamma = float(np.arctan2(dy, dx)) if rho > 1.0e-9 else float(reference.yaw)
        beta = normalize_angle(gamma - float(car_state.theta))
        phi = normalize_angle(gamma - float(reference.yaw))
        pose_error = self._lookahead_body_error(car_state, reference.z, reference.yaw)
        return rho, phi, beta, pose_error

    def _trajectory_backstepping_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Backstepping outer design for ordinary moving references."""
        body_cmd, body_cmd_dot, pose_error, _ = self._trajectory_body_command(car_state, reference)
        return body_cmd, body_cmd_dot, pose_error, "trajectory", "trajectory_lyapunov", {}

    def _posture_regulation_backstepping_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Theorem-level posture backstepping design in polar look-ahead coordinates.

        This branch does not merely reuse the generic trajectory law. Instead,
        it builds the posture-specific virtual references and Lyapunov terms
        that appear in the dedicated backstepping derivation.
        """
        rho, phi, beta, pose_error = self._posture_backstepping_coordinates(car_state, reference)
        rho_safe = max(rho, 1.0e-9)
        d0 = float(self.model.config.physical.d0)
        lambda_posture = max(float(self.posture_lambda), 1.0e-9)
        eta1 = float(car_state.eta1)
        omega = -float(car_state.eta2) / max(d0, 1.0e-9)
        vbar = eta1 / rho_safe

        # Kinematics of the polar posture coordinates.
        rho_dot = -eta1 * np.cos(beta)
        phi_dot = np.sin(beta) * vbar
        beta_dot = np.sin(beta) * vbar - omega

        sinc_beta = self._sinc(beta)
        sinc_beta_prime = self._sinc_derivative(beta)
        gamma_vbar = float(np.cos(beta))
        gamma_vbar_dot = float(-np.sin(beta) * beta_dot)

        # `gamma_omega` is the theorem-level stabilizing yaw/curvature-like
        # virtual control law associated with the posture manifold.
        sigma = float(sinc_beta * np.cos(beta))
        sigma_prime = float(sinc_beta_prime * np.cos(beta) - sinc_beta * np.sin(beta))
        aux = float(phi / lambda_posture + beta)
        aux_dot = float(phi_dot / lambda_posture + beta_dot)
        gamma_omega = float(aux * sigma + beta)
        gamma_omega_dot = float(aux_dot * sigma + aux * sigma_prime * beta_dot + beta_dot)

        eta1_des = float(rho * gamma_vbar)
        eta1_des_dot = float(rho_dot * gamma_vbar + rho * gamma_vbar_dot)
        # `dynamic_error` compares the actual normalized motion to the
        # theorem-level virtual reference.
        dynamic_error = np.array(
            [
                gamma_vbar - vbar,
                gamma_omega - omega,
            ],
            dtype=float,
        )
        # Lyapunov gradient term expressed directly in the reduced coordinates
        # `nu = [eta1, eta2]`.
        lyapunov_gradient_nu = np.array(
            [
                -rho * gamma_vbar + (phi + lambda_posture * beta) * np.sin(beta) / rho_safe,
                lambda_posture * beta / max(d0, 1.0e-9),
            ],
            dtype=float,
        )

        return (
            np.array([eta1_des, gamma_omega], dtype=float),
            np.array([eta1_des_dot, gamma_omega_dot], dtype=float),
            pose_error,
            "posture_regulation",
            "posture_lyapunov",
            {
                "rho": rho,
                "phi": phi,
                "beta": beta,
                "rho_dot": rho_dot,
                "phi_dot": phi_dot,
                "beta_dot": beta_dot,
                "vbar": vbar,
                "omega": omega,
                "gamma_vbar": gamma_vbar,
                "gamma_omega": gamma_omega,
                "gamma_vbar_dot": gamma_vbar_dot,
                "gamma_omega_dot": gamma_omega_dot,
                "nu_reference": np.array([eta1_des, -d0 * gamma_omega], dtype=float),
                "dynamic_error": dynamic_error,
                "lyapunov_gradient_nu": lyapunov_gradient_nu,
                "lyapunov_gradient": np.array(
                    [
                        -(phi + lambda_posture * beta) * np.sin(beta),
                        lambda_posture * beta,
                    ],
                    dtype=float,
                ),
                "lyapunov_terms": np.array(
                    [
                        0.5 * rho * rho,
                        0.5 * phi * phi,
                        0.5 * lambda_posture * beta * beta,
                    ],
                    dtype=float,
                ),
            },
        )

    def _path_backstepping_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Backstepping outer design for path following via projected references."""
        tracking_reference = self._tracking_reference_signals(car_state, reference, "path_generic")
        body_cmd, body_cmd_dot, pose_error = self._trajectory_body_command_from_signals(
            car_state,
            z_ref=np.asarray(tracking_reference["z"], dtype=float),
            yaw_ref=float(tracking_reference["pose"][2]),
            body_ref=np.asarray(tracking_reference["body"], dtype=float),
            body_dot_ref=np.asarray(tracking_reference["body_dot"], dtype=float),
        )
        return body_cmd, body_cmd_dot, pose_error, "path_generic", "trajectory_lyapunov", {
            "path_tracking_reference": tracking_reference,
        }

    def _gamma_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Select the backstepping outer design appropriate to the current task."""
        if "task_kind" in reference.path_data and reference.path_data["task_kind"] == "posture":
            if self._posture_reference_is_dynamic(reference):
                body_cmd, body_cmd_dot, pose_error, _mode, _lyap, design_data = self._trajectory_backstepping_design(car_state, reference)
                return body_cmd, body_cmd_dot, pose_error, "posture_tracking", "trajectory_lyapunov", design_data
            return self._posture_regulation_backstepping_design(car_state, reference)
        if str(reference.reference_mode) == "path":
            return self._path_backstepping_design(car_state, reference)
        return self._trajectory_backstepping_design(car_state, reference)

    @staticmethod
    def _lyapunov_mode_code(lyapunov_mode: str) -> float:
        """Compact numeric code used in diagnostics/logging."""
        codes = {
            "trajectory_lyapunov": 1.0,
            "posture_lyapunov": 2.0,
        }
        return float(codes[lyapunov_mode])

    def _backstepping_inner_loop(
        self,
        car_state: CaraccioloReducedState,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
        pose_error: np.ndarray,
        outer_mode: str,
        lyapunov_mode: str,
        design_data: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Inner reduced-dynamics backstepping step.

        The outer design gives the desired reduced motion `nu_des`. This inner
        step adds the Lyapunov gradient coupling, shapes the `nu` dynamics, and
        solves the reduced constrained model for the physical torque command.
        """
        d0 = float(self.model.config.physical.d0)
        nu_des = np.array(
            [
                float(body_cmd[0]),
                -d0 * float(body_cmd[1]),
            ],
            dtype=float,
        )
        nu_des_dot = np.array(
            [
                float(body_cmd_dot[0]),
                -d0 * float(body_cmd_dot[1]),
            ],
            dtype=float,
        )
        nu = np.array([float(car_state.eta1), float(car_state.eta2)], dtype=float)
        nu_error = nu_des - nu

        # `P^-1 K nu_error` is the stabilizing linear part; the Lyapunov
        # gradient term injects the geometric coupling required by backstepping.
        P_inv = np.diag(
            [
                1.0 / max(self.p_bs_eta1, 1.0e-9),
                1.0 / max(self.p_bs_eta2, 1.0e-9),
            ]
        )
        K = np.diag([self.k_bs_eta1, self.k_bs_eta2])
        if lyapunov_mode == "posture_lyapunov":
            lyapunov_gradient = np.asarray(design_data["lyapunov_gradient_nu"], dtype=float)
        else:
            lyapunov_gradient = self._generic_lyapunov_gradient_term(pose_error, outer_mode)
        u_cmd = nu_des_dot + P_inv @ (K @ nu_error - lyapunov_gradient)

        # Exact reduced-model inversion:
        # Mc * u_cmd + h_c = Bc * tau_cmd
        Mc, Bc, h_c = constrained_dynamics_components(
            car_state,
            disturbance=TerrainDisturbance(),
            config=self.model.config,
        )
        tau_cmd = np.linalg.solve(Bc, h_c + Mc @ u_cmd)
        if np.isfinite(self.max_torque):
            tau_cmd = np.clip(tau_cmd, -self.max_torque, self.max_torque)

        u_cmd_applied = np.asarray(
            reduced_dynamics(
                car_state,
                tau_cmd,
                disturbance=TerrainDisturbance(),
                config=self.model.config,
            ),
            dtype=float,
        )
        return tau_cmd, u_cmd, u_cmd_applied, nu_des, lyapunov_gradient, -nu_error

    def _lookahead_acceleration_from_nu_dot(
        self,
        car_state: CaraccioloReducedState,
        nu_dot: np.ndarray,
    ) -> np.ndarray:
        """Map reduced-channel accelerations to look-ahead output acceleration."""
        d0 = float(self.model.config.physical.d0)
        coupling = (float(car_state.eta1) * float(car_state.eta2)) / max(d0, 1.0e-9)
        return np.array(
            [
                np.cos(car_state.theta) * float(nu_dot[0]) + np.sin(car_state.theta) * coupling,
                np.sin(car_state.theta) * float(nu_dot[0]) - np.cos(car_state.theta) * coupling,
            ],
            dtype=float,
        )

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
        # Outer geometric/backstepping design: choose the right `Gamma(e)` law
        # and its derivative for the current task.
        body_cmd, body_cmd_dot, pose_error, outer_mode, lyapunov_mode, design_data = self._gamma_design(car_state, car_ref)

        # Inner backstepping step on the reduced constrained dynamics.
        tau_cmd, u_cmd, u_cmd_applied, nu_reference, lyapunov_gradient, backstepping_surface = self._backstepping_inner_loop(
            car_state,
            body_cmd,
            body_cmd_dot,
            pose_error,
            outer_mode,
            lyapunov_mode,
            design_data,
        )
        nu_error = nu_reference - np.array([float(car_state.eta1), float(car_state.eta2)], dtype=float)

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

        # Diagnostics are logged in the look-ahead output space because that is
        # the task space stabilized by the outer loop.
        tracking_reference = self._tracking_reference_signals(car_state, car_ref, outer_mode)
        z = lookahead_output(car_state, self.model.config)
        z_dot = lookahead_velocity(car_state)
        z_ddot = self._lookahead_acceleration_from_nu_dot(car_state, u_cmd_applied)
        e = np.asarray(tracking_reference["z"], dtype=float) - z
        e_dot = np.asarray(tracking_reference["z_dot"], dtype=float) - z_dot
        e_ddot = np.asarray(tracking_reference["z_ddot"], dtype=float) - z_ddot

        diagnostics: dict[str, np.ndarray | str] = {
            "controller": "backstepping_caracciolo",
            "outer_mode": outer_mode,
            "pose_error": pose_error.copy(),
            "joint_error": nu_error.copy(),
            "tracking_error": nu_error.copy(),
            "joint_reference": np.concatenate([nu_reference, u_cmd], dtype=float),
            "body_cmd": body_cmd.copy(),
            "body_cmd_dot": body_cmd_dot.copy(),
            "torque_cmd": tau_cmd.copy(),
            "u_cmd": u_cmd.copy(),
            "u_cmd_applied": u_cmd_applied.copy(),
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
            "nu_reference": nu_reference.copy(),
            "nu_error": nu_error.copy(),
            "lyapunov_gradient_term": lyapunov_gradient.copy(),
            "lyapunov_mode_code": np.array([self._lyapunov_mode_code(lyapunov_mode)], dtype=float),
            "backstepping_surface": np.asarray(backstepping_surface, dtype=float).copy(),
            "lookahead_error_0": e.copy(),
            "lookahead_error_1": e_dot.copy(),
            "lookahead_error_2": e_ddot.copy(),
            "path_progress_hint": np.array(
                [float(self._path_progress_hint) if self._path_progress_hint is not None else np.nan],
                dtype=float,
            ),
        }
        diagnostics["lyapunov_mode_name"] = lyapunov_mode
        if lyapunov_mode == "posture_lyapunov":
            # The posture branch exposes theorem-level variables and aliases so
            # the logs can be interpreted both mathematically and geometrically.
            diagnostics["posture_rho"] = np.array([float(design_data["rho"])], dtype=float)
            diagnostics["posture_phi"] = np.array([float(design_data["phi"])], dtype=float)
            diagnostics["posture_alpha"] = np.array([float(design_data["beta"])], dtype=float)
            diagnostics["posture_beta"] = np.array([-float(design_data["phi"])], dtype=float)
            diagnostics["posture_heading_to_target"] = np.array([float(design_data["beta"])], dtype=float)
            diagnostics["posture_terminal_heading_error"] = np.array([-float(design_data["phi"])], dtype=float)
            diagnostics["posture_vbar"] = np.array([float(design_data["vbar"])], dtype=float)
            diagnostics["posture_omega"] = np.array([float(design_data["omega"])], dtype=float)
            diagnostics["posture_gamma_vbar"] = np.array([float(design_data["gamma_vbar"])], dtype=float)
            diagnostics["posture_gamma_omega"] = np.array([float(design_data["gamma_omega"])], dtype=float)
            diagnostics["posture_gamma_vbar_dot"] = np.array([float(design_data["gamma_vbar_dot"])], dtype=float)
            diagnostics["posture_gamma_omega_dot"] = np.array([float(design_data["gamma_omega_dot"])], dtype=float)
            diagnostics["posture_lyapunov_terms"] = np.asarray(design_data["lyapunov_terms"], dtype=float).copy()
            diagnostics["posture_dynamic_error"] = np.asarray(design_data["dynamic_error"], dtype=float).copy()
            diagnostics["posture_yaw_error"] = np.array(
                [normalize_angle(float(car_ref.yaw - car_state.theta))],
                dtype=float,
            )
        elif outer_mode.startswith("posture"):
            # Dynamic posture-tracking still reuses the generic trajectory
            # Lyapunov design, but we log the posture geometry for clarity.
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
            path_direction = self._path_direction(car_ref, context="Caracciolo backstepping diagnostics")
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
