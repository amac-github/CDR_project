# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Backstepping controller for the Trojnacki full-order wheel/drive chain.

This file combines:
- the shared Trojnacki geometric outer loop
- a backstepping design on the body pseudovelocity subsystem
- a first recursive extension to wheel speeds
- a second recursive extension to motor currents
- exact voltage reconstruction through the drive inverse map

It is therefore the Trojnacki counterpart of the layered dynamic-extension
examples: the Lyapunov design starts in task/body space and is then extended
step by step down to the electrical actuation layer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.controllers.geometric_outer_loop_trojnacki import TrojnackiWheelVoltageControllerBase
from scout_controllers.gains import require_gain
from scout_model_trojnacki.control_step_trojnacki import TrojnackiControlStep


class BacksteppingTrojnackiController(TrojnackiWheelVoltageControllerBase):
    """Backstepping on the Trojnacki kinematic-wheel-current chain.

    The controller follows the recursive construction of rob2 in three layers:

        1. design a kinematic stabilizer `nu = Gamma(e)` for the body
           pseudovelocity subsystem;
        2. map the body pseudovelocity to the skid-steer wheel-speed virtual
           input and apply a first backstepping step on `omega_i`;
        3. apply a second backstepping step on the drive currents `i_i`, then
           realize the demanded current dynamics exactly through Eq. (29).

    This is the Trojnacki counterpart of the dynamic-extension examples of
    rob2: the Lyapunov function of the kinematic subsystem is extended first
    with the wheel-speed tracking error and then with the current tracking
    error. The wheel-side virtual control is realized exactly through the
    paper-faithful wheel inverse (Eq. 27), while the motor voltage is obtained
    from the exact drive inverse (Eq. 29).

    We use the pseudovelocity convention

        nu = [v_Rx, -omega_z]^T

    so the sign structure matches the rob2 backstepping formulas and the
    existing Caracciolo theorem-level branch.
    """

    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        controller_name = self.__class__.__name__

        # Legacy gains kept for compatibility with the adaptive scaffold.
        self.k_bs_theta = require_gain(self.gains, "k_bs_theta", controller_name)
        self.k_bs_omega = require_gain(self.gains, "k_bs_omega", controller_name)
        self.k_bs_cross = require_gain(self.gains, "k_bs_cross", controller_name)
        self.k_bs_theta_speed_epsilon = require_gain(self.gains, "k_bs_theta_speed_epsilon", controller_name)
        self.k_bs_theta_trajectory_scale = require_gain(self.gains, "k_bs_theta_trajectory_scale", controller_name)
        self.k_bs_theta_path_scale = require_gain(self.gains, "k_bs_theta_path_scale", controller_name)
        self.k_bs_omega_motion_scale = require_gain(self.gains, "k_bs_omega_motion_scale", controller_name)
        self.k_bs_current_tracking_motion_scale = require_gain(
            self.gains,
            "k_bs_current_tracking_motion_scale",
            controller_name,
        )

        # True backstepping gains on the pseudovelocity / wheel / current layers.
        self.k_bs_nu_v = require_gain(self.gains, "k_bs_nu_v", controller_name)
        self.k_bs_nu_omega = require_gain(self.gains, "k_bs_nu_omega", controller_name)
        self.p_bs_nu_v = require_gain(self.gains, "p_bs_nu_v", controller_name)
        self.p_bs_nu_omega = require_gain(self.gains, "p_bs_nu_omega", controller_name)
        self.k_bs_current_reference = require_gain(self.gains, "k_bs_current_reference", controller_name)
        self.k_bs_wheel = require_gain(self.gains, "k_bs_wheel", controller_name)
        self.p_bs_wheel = require_gain(self.gains, "p_bs_wheel", controller_name)
        self.k_bs_current = require_gain(self.gains, "k_bs_current", controller_name)
        self.p_bs_current = require_gain(self.gains, "p_bs_current", controller_name)
        self.k_bs_wheel_posture_scale = require_gain(self.gains, "k_bs_wheel_posture_scale", controller_name)
        self.k_bs_wheel_trajectory_scale = require_gain(self.gains, "k_bs_wheel_trajectory_scale", controller_name)
        self.k_bs_wheel_path_scale = require_gain(self.gains, "k_bs_wheel_path_scale", controller_name)
        self.k_bs_current_posture_scale = require_gain(self.gains, "k_bs_current_posture_scale", controller_name)
        self.k_bs_current_trajectory_scale = require_gain(
            self.gains,
            "k_bs_current_trajectory_scale",
            controller_name,
        )
        self.k_bs_current_path_scale = require_gain(self.gains, "k_bs_current_path_scale", controller_name)
        self.bs_posture_max_vx = require_gain(self.gains, "bs_posture_max_vx", controller_name)
        self.bs_posture_max_omega = require_gain(self.gains, "bs_posture_max_omega", controller_name)

        self.bs_posture_hold_torque_damping = require_gain(
            self.gains,
            "bs_posture_hold_torque_damping",
            controller_name,
        )
        self.bs_posture_terminal_hold_radius = require_gain(
            self.gains,
            "bs_posture_terminal_hold_radius",
            controller_name,
        )
        self.bs_posture_terminal_hold_yaw = require_gain(
            self.gains,
            "bs_posture_terminal_hold_yaw",
            controller_name,
        )
        self.bs_posture_idle_wheel_speed = require_gain(
            self.gains,
            "bs_posture_idle_wheel_speed",
            controller_name,
        )
        self.bs_posture_idle_current = require_gain(
            self.gains,
            "bs_posture_idle_current",
            controller_name,
        )

        self._current_ref_filter_state: np.ndarray | None = None
        self._terminal_posture_hold_active = False
        self._prev_trim_wheel_omega_ref: np.ndarray | None = None

    def reset(self) -> None:
        """Reset outer-loop state and internal supervisor/filter memory."""
        super().reset()
        self._current_ref_filter_state = None
        self._terminal_posture_hold_active = False
        self._prev_trim_wheel_omega_ref = None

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

    def _yaw_potential_scale(self, outer_mode: str) -> float:
        """Select the yaw-potential scaling used by the generic Lyapunov term."""
        if outer_mode.startswith("posture"):
            return max(float(self.posture_lambda), 1.0e-9)
        return 1.0 / max(float(self.lambda_track_y), 1.0e-9)

    def _generic_lyapunov_gradient_term(self, pose_error: np.ndarray, outer_mode: str) -> np.ndarray:
        """Gradient contribution `g(e)^T V_e` for trajectory/path modes."""
        e1, _e2, e3 = np.asarray(pose_error, dtype=float)
        yaw_scale = self._yaw_potential_scale(outer_mode)
        return np.array(
            [
                -e1,
                yaw_scale * np.sin(e3),
            ],
            dtype=float,
        )

    def _trajectory_backstepping_design_from_signals(
        self,
        troj_state,
        *,
        z_ref: np.ndarray,
        yaw_ref: float,
        body_ref: np.ndarray,
        body_dot_ref: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trajectory/path outer design written in backstepping-friendly coordinates.

        Compared with the simpler geometric law, the lateral term uses
        `sinc(e3) * e2`, which keeps the design smooth and better aligned with
        the small-angle structure used in the Lyapunov derivation.
        """
        pose_error = self._lookahead_body_error(troj_state, z_ref, yaw_ref)
        e1_dot, e2_dot, e3_dot = self._tracking_error_rates_from_signals(troj_state, pose_error, body_ref)

        e1, e2, e3 = pose_error
        body_ref = np.asarray(body_ref, dtype=float).reshape(2)
        body_dot_ref = np.asarray(body_dot_ref, dtype=float).reshape(2)
        v_ref = float(body_ref[0])
        omega_ref = float(body_ref[1])
        a_ref = float(body_dot_ref[0])
        alpha_ref = float(body_dot_ref[1])

        sinc_e3 = self._sinc(float(e3))
        sinc_e3_dot = self._sinc_derivative(float(e3)) * float(e3_dot)

        body_cmd = np.array(
            [
                v_ref * np.cos(e3) + self.lambda_track_x * e1,
                omega_ref + self.lambda_track_y * v_ref * sinc_e3 * e2 + self.lambda_track_yaw * np.sin(e3),
            ],
            dtype=float,
        )
        body_cmd_dot = np.array(
            [
                a_ref * np.cos(e3) - v_ref * np.sin(e3) * e3_dot + self.lambda_track_x * e1_dot,
                alpha_ref
                + self.lambda_track_y * (a_ref * sinc_e3 * e2 + v_ref * sinc_e3_dot * e2 + v_ref * sinc_e3 * e2_dot)
                + self.lambda_track_yaw * np.cos(e3) * e3_dot,
            ],
            dtype=float,
        )
        return self._saturate_body_command(body_cmd, body_cmd_dot) + (pose_error,)

    def _trajectory_backstepping_design(
        self,
        troj_state,
        reference,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Outer backstepping design for ordinary moving references."""
        body_cmd, body_cmd_dot, pose_error = self._trajectory_backstepping_design_from_signals(
            troj_state,
            z_ref=np.asarray(reference.z, dtype=float),
            yaw_ref=float(reference.yaw),
            body_ref=np.array([reference.v_x, reference.omega_z], dtype=float),
            body_dot_ref=np.array([reference.a_x, reference.alpha_z], dtype=float),
        )
        return body_cmd, body_cmd_dot, pose_error, "trajectory", "trajectory_lyapunov", {}

    @staticmethod
    def _clip_with_frozen_derivative(value: float, value_dot: float, limit: float) -> tuple[float, float]:
        """Clip a scalar command and zero its derivative if saturation occurs."""
        clipped = float(np.clip(value, -limit, limit))
        if abs(clipped - float(value)) > 1.0e-12:
            return clipped, 0.0
        return clipped, float(value_dot)

    def _apply_posture_body_limits(
        self,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply additional posture-specific body-command limits."""
        body_cmd = np.asarray(body_cmd, dtype=float).reshape(2).copy()
        body_cmd_dot = np.asarray(body_cmd_dot, dtype=float).reshape(2).copy()
        body_cmd[0], body_cmd_dot[0] = self._clip_with_frozen_derivative(
            float(body_cmd[0]),
            float(body_cmd_dot[0]),
            max(float(self.bs_posture_max_vx), 1.0e-9),
        )
        body_cmd[1], body_cmd_dot[1] = self._clip_with_frozen_derivative(
            float(body_cmd[1]),
            float(body_cmd_dot[1]),
            max(float(self.bs_posture_max_omega), 1.0e-9),
        )
        return body_cmd, body_cmd_dot

    def _posture_backstepping_coordinates(
        self,
        troj_state,
        reference,
    ) -> tuple[float, float, float, np.ndarray]:
        """Posture-error polar coordinates around the chassis center.

        The internal convention follows the theorem-level branch:
        - `rho`: distance to goal
        - `beta`: heading-to-target term
        - `phi`: terminal-heading mismatch term
        """
        dx = float(reference.x - troj_state.x)
        dy = float(reference.y - troj_state.y)
        rho = float(np.hypot(dx, dy))
        gamma = float(np.arctan2(dy, dx)) if rho > 1.0e-9 else float(reference.yaw)
        beta = normalize_angle(gamma - float(troj_state.yaw))
        phi = normalize_angle(gamma - float(reference.yaw))
        pose_error = self._body_frame_pose_error(troj_state, reference.x, reference.y, reference.yaw)
        return rho, phi, beta, pose_error

    def _posture_regulation_backstepping_design(
        self,
        troj_state,
        reference,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Theorem-level posture backstepping design in polar coordinates."""
        rho, phi, beta, pose_error = self._posture_backstepping_coordinates(troj_state, reference)
        yaw_error = normalize_angle(float(reference.yaw - troj_state.yaw))
        if rho <= self.posture_hold_radius and abs(yaw_error) <= self.posture_hold_yaw:
            return (
                np.zeros(2, dtype=float),
                np.zeros(2, dtype=float),
                pose_error,
                "posture_hold",
                "posture_lyapunov",
                {
                    "rho": rho,
                    "phi": phi,
                    "beta": beta,
                    "lyapunov_gradient_nu": np.zeros(2, dtype=float),
                    "dynamic_error": np.zeros(2, dtype=float),
                    "lyapunov_terms": np.zeros(3, dtype=float),
                },
            )

        rho_safe = max(float(rho), 1.0e-9)
        v = float(troj_state.v_Rx)
        omega = float(troj_state.omega_z)
        lambda_posture = max(float(self.posture_lambda), 1.0e-9)

        vbar = v / rho_safe
        rho_dot = -v * np.cos(beta)
        phi_dot = np.sin(beta) * vbar
        beta_dot = np.sin(beta) * vbar - omega

        # Small-angle-safe theorem terms.
        sinc_beta = self._sinc(beta)
        sinc_beta_prime = self._sinc_derivative(beta)
        gamma_vbar = float(np.cos(beta))
        gamma_vbar_dot = float(-np.sin(beta) * beta_dot)

        # `gamma_omega` is the theorem-level stabilizing yaw virtual control.
        sigma = float(sinc_beta * np.cos(beta))
        sigma_prime = float(sinc_beta_prime * np.cos(beta) - sinc_beta * np.sin(beta))
        aux = float(phi / lambda_posture + beta)
        aux_dot = float(phi_dot / lambda_posture + beta_dot)
        gamma_omega = float(aux * sigma + beta)
        gamma_omega_dot = float(aux_dot * sigma + aux * sigma_prime * beta_dot + beta_dot)

        v_des = float(rho * gamma_vbar)
        v_des_dot = float(rho_dot * gamma_vbar + rho * gamma_vbar_dot)
        body_cmd, body_cmd_dot = self._saturate_body_command(
            np.array([v_des, gamma_omega], dtype=float),
            np.array([v_des_dot, gamma_omega_dot], dtype=float),
        )
        body_cmd, body_cmd_dot = self._apply_posture_body_limits(body_cmd, body_cmd_dot)
        lyapunov_gradient_nu = np.array(
            [
                -rho * gamma_vbar + (phi + lambda_posture * beta) * np.sin(beta) / rho_safe,
                lambda_posture * beta,
            ],
            dtype=float,
        )
        return (
            body_cmd,
            body_cmd_dot,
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
                "gamma_vbar": gamma_vbar,
                "gamma_omega": gamma_omega,
                "gamma_vbar_dot": gamma_vbar_dot,
                "gamma_omega_dot": gamma_omega_dot,
                "dynamic_error": np.array([gamma_vbar - vbar, gamma_omega - omega], dtype=float),
                "lyapunov_gradient_nu": lyapunov_gradient_nu,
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
        troj_state,
        reference,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Outer backstepping design for path following via projected references."""
        body_cmd, body_cmd_dot, pose_error, outer_mode = self._path_body_command(troj_state, reference, dt)
        tracking_reference = self._tracking_reference_signals(troj_state, reference, outer_mode)
        return body_cmd, body_cmd_dot, pose_error, outer_mode, "trajectory_lyapunov", {
            "path_tracking_reference": tracking_reference,
        }

    def _wheel_reference_design(
        self,
        troj_state,
        reference,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Direct wheel-reference design used by bench/identification scenarios."""
        pose_error = self._body_frame_pose_error(troj_state, reference.x, reference.y, reference.yaw)
        return (
            np.array([reference.v_x, reference.omega_z], dtype=float),
            np.array([reference.a_x, reference.alpha_z], dtype=float),
            pose_error,
            "wheel_reference",
            "wheel_reference_lyapunov",
            {},
        )

    def _gamma_design(
        self,
        troj_state,
        reference,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Select the backstepping outer design appropriate to the current task."""
        task_kind = str(reference.path_data.get("task_kind", "")).strip().lower()
        if task_kind == "posture":
            return self._posture_regulation_backstepping_design(troj_state, reference)
        if str(reference.reference_mode).strip().lower() == "wheel":
            self._prev_path_body_cmd = None
            return self._wheel_reference_design(troj_state, reference)
        if str(reference.reference_mode).strip().lower() == "path":
            return self._path_backstepping_design(troj_state, reference, dt)
        self._prev_path_body_cmd = None
        return self._trajectory_backstepping_design(troj_state, reference)

    def _body_pseudovelocity_reference(
        self,
        body_cmd: np.ndarray,
        troj_state,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert body commands into the pseudovelocity coordinates used by backstepping.

        The convention is `nu = [v_Rx, -omega_z]`, which matches the sign
        structure used by the recursive derivation.
        """
        nu_reference = np.array(
            [
                float(body_cmd[0]),
                -float(body_cmd[1]),
            ],
            dtype=float,
        )
        nu = np.array(
            [
                float(troj_state.v_Rx),
                -float(troj_state.omega_z),
            ],
            dtype=float,
        )
        return nu_reference, nu_reference - nu

    def _body_lyapunov_gradient(
        self,
        pose_error: np.ndarray,
        outer_mode: str,
        lyapunov_mode: str,
        design_data: dict[str, Any],
    ) -> np.ndarray:
        """Select the body-level Lyapunov gradient term for the current mode."""
        if lyapunov_mode == "posture_lyapunov":
            return np.asarray(design_data["lyapunov_gradient_nu"], dtype=float)
        if lyapunov_mode == "wheel_reference_lyapunov":
            return np.zeros(2, dtype=float)
        return self._generic_lyapunov_gradient_term(pose_error, outer_mode)

    def _wheel_to_body_pseudovelocity_jacobian(self) -> np.ndarray:
        """Jacobian of the skid-steer wheel map toward body pseudovelocities."""
        left_radius = float(self.model.left_radius)
        right_radius = float(self.model.right_radius)
        half_track = 0.5 * float(self.model.plant.kinematics.W)
        return np.array(
            [
                [
                    left_radius / 4.0,
                    right_radius / 4.0,
                    left_radius / 4.0,
                    right_radius / 4.0,
                ],
                [
                    left_radius / max(2.0 * half_track, 1.0e-9),
                    -right_radius / max(2.0 * half_track, 1.0e-9),
                    left_radius / max(2.0 * half_track, 1.0e-9),
                    -right_radius / max(2.0 * half_track, 1.0e-9),
                ],
            ],
            dtype=float,
        )

    def _wheel_speed_backstepping_virtual_control(
        self,
        troj_state,
        *,
        wheel_omega_ref: np.ndarray,
        wheel_alpha_ref: np.ndarray,
        lyapunov_gradient_body: np.ndarray,
        outer_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First recursive backstepping step on the wheel-speed layer.

        Starting from the body-level Lyapunov gradient, this step builds the
        wheel-speed virtual control `epsilon_cmd` and the wheel-level surface
        `z1 = omega_ref - omega`.
        """
        wheel_omega_ref = np.asarray(wheel_omega_ref, dtype=float).reshape(4)
        wheel_alpha_ref = np.asarray(wheel_alpha_ref, dtype=float).reshape(4)
        lyapunov_gradient_body = np.asarray(lyapunov_gradient_body, dtype=float).reshape(2)

        z1 = wheel_omega_ref - np.asarray(troj_state.wheel_omega, dtype=float).reshape(4)
        jacobian = self._wheel_to_body_pseudovelocity_jacobian()
        # Pull the body-level Lyapunov gradient back into wheel coordinates.
        wheel_coupling = jacobian.T @ lyapunov_gradient_body
        k_bs_wheel = float(self.k_bs_wheel) * self._mode_scaled_gain(
            outer_mode,
            posture_scale=float(self.k_bs_wheel_posture_scale),
            trajectory_scale=float(self.k_bs_wheel_trajectory_scale),
            path_scale=float(self.k_bs_wheel_path_scale),
        )
        epsilon_cmd = wheel_alpha_ref + (
            k_bs_wheel * z1 - wheel_coupling
        ) / max(float(self.p_bs_wheel), 1.0e-9)
        return epsilon_cmd, z1, wheel_coupling

    def _discrete_current_reference_derivative(
        self,
        current_reference: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Discrete derivative of the current reference used by the second recursive step."""
        current_reference = np.asarray(current_reference, dtype=float).reshape(4)
        dt = max(float(dt), 1.0e-6)
        if self._current_ref_filter_state is None:
            self._current_ref_filter_state = current_reference.copy()
            return np.zeros(4, dtype=float)

        derivative = self.k_bs_current_reference * (current_reference - self._current_ref_filter_state)
        self._current_ref_filter_state = self._current_ref_filter_state + dt * derivative
        return derivative

    def _current_backstepping_voltage(
        self,
        troj_state,
        *,
        current_reference: np.ndarray,
        current_reference_dot: np.ndarray,
        wheel_speed_surface: np.ndarray,
        outer_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Second recursive backstepping step on the drive-current layer.

        This step closes the current error dynamics and reconstructs the motor
        voltage through the exact drive inverse map.
        """
        current_reference = np.asarray(current_reference, dtype=float).reshape(4)
        current_reference_dot = np.asarray(current_reference_dot, dtype=float).reshape(4)
        wheel_speed_surface = np.asarray(wheel_speed_surface, dtype=float).reshape(4)

        current_error = current_reference - np.asarray(troj_state.current, dtype=float).reshape(4)
        wheel_inertia = max(float(self._wheel_inertia_for_current_backstepping()), 1.0e-9)
        actuation_gain = (
            float(self.model.plant.drive.eta_d)
            * float(self.model.plant.drive.n_d)
            * float(self.model.plant.drive.k_m)
            / wheel_inertia
        )
        k_bs_current = float(self.k_bs_current) * self._mode_scaled_gain(
            outer_mode,
            posture_scale=float(self.k_bs_current_posture_scale),
            trajectory_scale=float(self.k_bs_current_trajectory_scale),
            path_scale=float(self.k_bs_current_path_scale),
        )
        current_rate_cmd = current_reference_dot + (
            k_bs_current * current_error
            + float(self.p_bs_wheel) * actuation_gain * wheel_speed_surface
        ) / max(float(self.p_bs_current), 1.0e-9)
        voltage_cmd_raw = self.model.plant.drive.eq_29_inverse_voltage(
            di_i_dt=current_rate_cmd,
            i_i=troj_state.current,
            omega_id=troj_state.wheel_omega,
        )
        voltage_cmd = np.clip(np.asarray(voltage_cmd_raw, dtype=float), -self.max_voltage, self.max_voltage)
        return current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd

    def _wheel_inertia_for_current_backstepping(self) -> float:
        """Wheel inertia seen by the current-layer backstepping design."""
        return float(self.model.plant.wheel.I_Wy)

    @staticmethod
    def _mode_scaled_gain(
        outer_mode: str,
        *,
        posture_scale: float,
        trajectory_scale: float,
        path_scale: float,
    ) -> float:
        """Select mode-dependent gain scaling for wheel/current recursive steps."""
        if outer_mode.startswith("posture"):
            return float(posture_scale)
        if outer_mode == "path_generic":
            return float(path_scale)
        return float(trajectory_scale)

    def _regularized_inverse_wheel_dynamics(
        self,
        epsilon_i: np.ndarray,
        F_Aix: np.ndarray,
        F_Aiz: np.ndarray,
        omega_i: np.ndarray,
    ) -> np.ndarray:
        """Invert the regularized wheel rotational dynamics."""
        plant = self.model.plant
        epsilon_i = np.asarray(epsilon_i, dtype=float).reshape(4)
        F_Aix = np.asarray(F_Aix, dtype=float).reshape(4)
        F_Aiz = np.asarray(F_Aiz, dtype=float).reshape(4)
        omega_i = np.asarray(omega_i, dtype=float).reshape(4)
        # `tanh` replaces a hard sign function in the rolling-resistance term,
        # keeping the inverse map smooth near zero wheel speed.
        smooth_sign = np.tanh(float(plant.smooth_sign_gain_wheel) * omega_i)
        return (
            plant.wheel.I_Wy * epsilon_i
            + F_Aix * plant.wheel.r_i
            + F_Aiz * plant.wheel.r_i * plant.wheel.f_r * smooth_sign
        )

    def _predict_regularized_wheel_acceleration(
        self,
        torque_cmd: np.ndarray,
        F_Aix: np.ndarray,
        F_Aiz: np.ndarray,
        omega_i: np.ndarray,
    ) -> np.ndarray:
        """Forward wheel-dynamics prediction used for nominal diagnostics."""
        plant = self.model.plant
        torque_cmd = np.asarray(torque_cmd, dtype=float).reshape(4)
        F_Aix = np.asarray(F_Aix, dtype=float).reshape(4)
        F_Aiz = np.asarray(F_Aiz, dtype=float).reshape(4)
        omega_i = np.asarray(omega_i, dtype=float).reshape(4)
        smooth_sign = np.tanh(float(plant.smooth_sign_gain_wheel) * omega_i)
        rhs = torque_cmd - F_Aix * plant.wheel.r_i - F_Aiz * plant.wheel.r_i * plant.wheel.f_r * smooth_sign
        return rhs / plant.wheel.I_Wy

    def _maybe_apply_terminal_posture_hold(
        self,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
        pose_error: np.ndarray,
        outer_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Supervise posture tasks and switch to a zero-body-command hold near the goal."""
        if not outer_mode.startswith("posture"):
            self._terminal_posture_hold_active = False
            return body_cmd, body_cmd_dot, outer_mode

        pose_error = np.asarray(pose_error, dtype=float).reshape(3)
        terminal_xy_error = float(np.linalg.norm(pose_error[0:2]))
        terminal_yaw_error = abs(float(pose_error[2]))
        hold_radius = max(float(self.bs_posture_terminal_hold_radius), 1.0e-9)
        hold_yaw = max(float(self.bs_posture_terminal_hold_yaw), 1.0e-9)
        release_radius = 1.5 * hold_radius
        release_yaw = 1.5 * hold_yaw

        if self._terminal_posture_hold_active:
            if terminal_xy_error > release_radius or terminal_yaw_error > release_yaw:
                self._terminal_posture_hold_active = False
            else:
                return np.zeros(2, dtype=float), np.zeros(2, dtype=float), "posture_terminal_hold"

        if terminal_xy_error <= hold_radius and terminal_yaw_error <= hold_yaw:
            self._terminal_posture_hold_active = True
            return np.zeros(2, dtype=float), np.zeros(2, dtype=float), "posture_terminal_hold"

        return body_cmd, body_cmd_dot, outer_mode

    def _posture_terminal_hold_actuation(
        self,
        troj_state,
    ) -> dict[str, np.ndarray]:
        """Actuation law used once terminal posture hold is active."""
        wheel_speed = np.asarray(troj_state.wheel_omega, dtype=float).reshape(4)
        current_state = np.asarray(troj_state.current, dtype=float).reshape(4)
        idle_active = bool(
            np.max(np.abs(wheel_speed)) <= float(self.bs_posture_idle_wheel_speed)
            and np.max(np.abs(current_state)) <= float(self.bs_posture_idle_current)
        )
        if idle_active:
            torque_cmd = np.zeros(4, dtype=float)
        else:
            torque_cmd = -float(self.bs_posture_hold_torque_damping) * wheel_speed
            torque_cmd = np.clip(torque_cmd, -self.max_torque, self.max_torque)

        current_cmd = self.model.plant.drive.eq_29_inverse_current(torque_cmd)
        self._current_ref_filter_state = current_cmd.copy()
        current_rate_cmd = self.k_current_tracking * (current_cmd - current_state)
        voltage_cmd_raw = self.model.plant.drive.eq_29_inverse_voltage(
            di_i_dt=current_rate_cmd,
            i_i=current_state,
            omega_id=wheel_speed,
        )
        voltage_cmd = np.clip(np.asarray(voltage_cmd_raw, dtype=float), -self.max_voltage, self.max_voltage)
        return {
            "idle_active": np.array([1.0 if idle_active else 0.0], dtype=float),
            "torque_cmd_raw": np.asarray(torque_cmd, dtype=float).copy(),
            "torque_cmd": np.asarray(torque_cmd, dtype=float).copy(),
            "current_cmd_raw": np.asarray(current_cmd, dtype=float).copy(),
            "current_cmd": np.asarray(current_cmd, dtype=float).copy(),
            "current_ref_dot": np.zeros(4, dtype=float),
            "current_rate_cmd": np.asarray(current_rate_cmd, dtype=float).copy(),
            "voltage_cmd_raw": np.asarray(voltage_cmd_raw, dtype=float).copy(),
            "voltage_cmd": np.asarray(voltage_cmd, dtype=float).copy(),
            "body_dynamic_cmd": np.zeros(2, dtype=float),
            "nu_reference": np.zeros(2, dtype=float),
            "nu_error": np.zeros(2, dtype=float),
            "lyapunov_gradient": np.zeros(2, dtype=float),
            "backstepping_surface": np.zeros(4, dtype=float),
        }

    def _maybe_apply_circle_trim_reference(
        self,
        *,
        troj_ref,
        outer_mode: str,
        body_cmd: np.ndarray,
        body_dynamic_cmd: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Optionally replace the kinematic wheel reference with a steady circle trim.

        In circular path mode, if a converged trim exists, the controller uses
        the trim wheel speeds instead of the raw kinematic body-to-wheel map.
        """
        wheel_omega_ref_kin, wheel_alpha_ref_kin = self.model.body_to_wheel_reference(
            float(body_cmd[0]),
            float(body_cmd[1]),
            float(body_dynamic_cmd[0]),
            float(body_dynamic_cmd[1]),
        )
        trim_diagnostics: dict[str, np.ndarray] = {
            "circle_trim_used": np.zeros(1, dtype=float),
            "circle_trim_converged": np.zeros(1, dtype=float),
            "circle_trim_body_residual": np.full(3, np.nan, dtype=float),
            "circle_trim_wheel_accel_residual": np.full(4, np.nan, dtype=float),
            "circle_trim_current_rate_residual": np.full(4, np.nan, dtype=float),
            "circle_trim_wheel_omega_ref": wheel_omega_ref_kin.copy(),
            "circle_trim_current": np.full(4, np.nan, dtype=float),
            "circle_trim_voltage": np.full(4, np.nan, dtype=float),
            "circle_trim_v_ry": np.full(1, np.nan, dtype=float),
        }
        if str(troj_ref.reference_mode).strip().lower() == "wheel":
            self._prev_trim_wheel_omega_ref = None
            return (
                np.asarray(troj_ref.wheel_omega, dtype=float).copy(),
                np.asarray(troj_ref.wheel_alpha, dtype=float).copy(),
                trim_diagnostics,
            )
        if outer_mode != "path_generic" or str(troj_ref.path_data.get("path_kind", "")).strip().lower() != "circle":
            self._prev_trim_wheel_omega_ref = None
            return wheel_omega_ref_kin, wheel_alpha_ref_kin, trim_diagnostics

        trim = self.model.solve_circle_trim(float(body_cmd[0]), float(body_cmd[1]))
        if trim is None or not trim.converged:
            self._prev_trim_wheel_omega_ref = None
            return wheel_omega_ref_kin, wheel_alpha_ref_kin, trim_diagnostics

        wheel_omega_ref = np.asarray(trim.wheel_omega, dtype=float).copy()
        # Wheel acceleration is reconstructed from the trim-reference history
        # so the recursive controller still receives a coherent alpha target.
        if self._prev_trim_wheel_omega_ref is None:
            wheel_alpha_ref = wheel_alpha_ref_kin.copy()
        else:
            wheel_alpha_ref = (wheel_omega_ref - self._prev_trim_wheel_omega_ref) / max(float(dt), 1.0e-6)
        self._prev_trim_wheel_omega_ref = wheel_omega_ref.copy()

        trim_diagnostics["circle_trim_used"] = np.ones(1, dtype=float)
        trim_diagnostics["circle_trim_converged"] = np.ones(1, dtype=float)
        trim_diagnostics["circle_trim_body_residual"] = np.asarray(trim.body_residual, dtype=float).copy()
        trim_diagnostics["circle_trim_wheel_accel_residual"] = np.asarray(trim.wheel_accel_residual, dtype=float).copy()
        trim_diagnostics["circle_trim_current_rate_residual"] = np.asarray(trim.current_rate_residual, dtype=float).copy()
        trim_diagnostics["circle_trim_wheel_omega_ref"] = wheel_omega_ref.copy()
        trim_diagnostics["circle_trim_current"] = np.asarray(trim.current, dtype=float).copy()
        trim_diagnostics["circle_trim_voltage"] = np.asarray(trim.voltage, dtype=float).copy()
        trim_diagnostics["circle_trim_v_ry"] = np.array([float(trim.v_Ry)], dtype=float)
        return wheel_omega_ref, wheel_alpha_ref, trim_diagnostics

    @staticmethod
    def _lyapunov_mode_code(lyapunov_mode: str) -> float:
        """Compact numeric code used in diagnostics/logging."""
        codes = {
            "trajectory_lyapunov": 1.0,
            "posture_lyapunov": 2.0,
        }
        return float(codes.get(lyapunov_mode, 0.0))

    def update(
        self,
        state: np.ndarray,
        reference,
        dt: float,
        t: float,
    ) -> TrojnackiControlStep:
        """Run one controller step through the full recursive backstepping chain."""
        del t
        dt = max(float(dt), 1.0e-6)
        troj_state = self._state_from_input(state)
        troj_ref = self._require_reference(reference)

        # Outer geometric/backstepping design: choose the right task-space
        # stabilizer and its derivative.
        body_cmd, body_cmd_dot, pose_error, outer_mode, lyapunov_mode, design_data = self._gamma_design(
            troj_state,
            troj_ref,
            dt,
        )
        body_cmd, body_cmd_dot, outer_mode = self._maybe_apply_terminal_posture_hold(
            body_cmd,
            body_cmd_dot,
            pose_error,
            outer_mode,
        )

        hold_diagnostics: dict[str, np.ndarray] = {
            "terminal_hold_idle_active": np.zeros(1, dtype=float),
        }
        if outer_mode == "posture_terminal_hold":
            # In terminal hold the ordinary recursive chain is bypassed and the
            # controller applies damping/idle logic directly.
            body_dynamic_cmd = np.zeros(2, dtype=float)
            nu_reference = np.zeros(2, dtype=float)
            nu_error = np.zeros(2, dtype=float)
            lyapunov_gradient = np.zeros(2, dtype=float)
            backstepping_surface = np.zeros(4, dtype=float)
            wheel_coupling = np.zeros(4, dtype=float)
            wheel_omega_ref, wheel_alpha_ref, trim_diagnostics = self._maybe_apply_circle_trim_reference(
                troj_ref=troj_ref,
                outer_mode=outer_mode,
                body_cmd=body_cmd,
                body_dynamic_cmd=body_dynamic_cmd,
                dt=dt,
            )
            theta_i = self._update_actual_wheel_positions(troj_state.wheel_omega, dt)
            theta_ref = self._update_reference_wheel_positions(wheel_omega_ref, dt)
            e_theta = theta_ref - theta_i
            e_omega = wheel_omega_ref - troj_state.wheel_omega
            runtime_signals = self._runtime_signals(state, troj_ref)
            hold_actuation = self._posture_terminal_hold_actuation(troj_state)
            hold_diagnostics["terminal_hold_idle_active"] = hold_actuation["idle_active"].copy()
            torque_cmd_raw = hold_actuation["torque_cmd_raw"].copy()
            torque_cmd = hold_actuation["torque_cmd"].copy()
            current_cmd_raw = hold_actuation["current_cmd_raw"].copy()
            current_cmd = hold_actuation["current_cmd"].copy()
            current_ref_dot = hold_actuation["current_ref_dot"].copy()
            current_rate_cmd = hold_actuation["current_rate_cmd"].copy()
            voltage_cmd_raw = hold_actuation["voltage_cmd_raw"].copy()
            voltage_cmd = hold_actuation["voltage_cmd"].copy()
            epsilon_nominal_prediction = np.zeros(4, dtype=float)
            current_rate_nominal_prediction = self.model.plant.drive.eq_28_current_dynamics(
                u_i=voltage_cmd_raw,
                i_i=troj_state.current,
                omega_i=troj_state.wheel_omega,
            )
            current_rate_applied = self.model.plant.drive.eq_28_current_dynamics(
                u_i=voltage_cmd,
                i_i=troj_state.current,
                omega_i=troj_state.wheel_omega,
            )
        else:
            # Body-level backstepping coordinates.
            nu_reference, nu_error = self._body_pseudovelocity_reference(body_cmd, troj_state)
            lyapunov_gradient = self._body_lyapunov_gradient(
                pose_error,
                outer_mode,
                lyapunov_mode,
                design_data,
            )
            wheel_omega_ref, wheel_alpha_ref, trim_diagnostics = self._maybe_apply_circle_trim_reference(
                troj_ref=troj_ref,
                outer_mode=outer_mode,
                body_cmd=body_cmd,
                body_dynamic_cmd=body_cmd_dot,
                dt=dt,
            )
            theta_i = self._update_actual_wheel_positions(troj_state.wheel_omega, dt)
            theta_ref = self._update_reference_wheel_positions(wheel_omega_ref, dt)
            e_theta = theta_ref - theta_i
            e_omega = wheel_omega_ref - troj_state.wheel_omega

            runtime_signals = self._runtime_signals(state, troj_ref)
            F_Aix = np.asarray(runtime_signals["F_Aix"], dtype=float)
            F_Aiz = np.asarray(runtime_signals["F_Aiz"], dtype=float)
            # First recursive step: wheel-speed virtual control.
            epsilon_cmd, wheel_speed_surface, wheel_coupling = self._wheel_speed_backstepping_virtual_control(
                troj_state,
                wheel_omega_ref=wheel_omega_ref,
                wheel_alpha_ref=wheel_alpha_ref,
                lyapunov_gradient_body=lyapunov_gradient,
                outer_mode=outer_mode,
            )
            torque_cmd_raw = self._regularized_inverse_wheel_dynamics(
                epsilon_i=epsilon_cmd,
                F_Aix=F_Aix,
                F_Aiz=F_Aiz,
                omega_i=troj_state.wheel_omega,
            )
            torque_cmd = np.clip(np.asarray(torque_cmd_raw, dtype=float), -self.max_torque, self.max_torque)
            current_cmd_raw = self.model.plant.drive.eq_29_inverse_current(torque_cmd_raw)
            current_cmd = self.model.plant.drive.eq_29_inverse_current(torque_cmd)
            current_ref_dot = self._discrete_current_reference_derivative(current_cmd, dt)
            # Second recursive step: current dynamics and voltage command.
            current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd = self._current_backstepping_voltage(
                troj_state,
                current_reference=current_cmd,
                current_reference_dot=current_ref_dot,
                wheel_speed_surface=wheel_speed_surface,
                outer_mode=outer_mode,
            )

            epsilon_nominal_prediction = self._predict_regularized_wheel_acceleration(
                torque_cmd=torque_cmd,
                F_Aix=F_Aix,
                F_Aiz=F_Aiz,
                omega_i=troj_state.wheel_omega,
            )
            current_rate_nominal_prediction = self.model.plant.drive.eq_28_current_dynamics(
                u_i=voltage_cmd_raw,
                i_i=troj_state.current,
                omega_i=troj_state.wheel_omega,
            )
            current_rate_applied = self.model.plant.drive.eq_28_current_dynamics(
                u_i=voltage_cmd,
                i_i=troj_state.current,
                omega_i=troj_state.wheel_omega,
            )
            # Recover the body-space dynamic command induced by the actual wheel
            # acceleration command for diagnostics and comparison.
            _body_dynamic_cmd, body_dynamic_cmd = self.model.wheel_to_body_reference(
                wheel_omega_ref,
                epsilon_cmd,
            )
            backstepping_surface = wheel_speed_surface.copy()

        # Diagnostics are assembled in the same shared format used by the other
        # Trojnacki controllers, with extra recursive backstepping terms added.
        tracking_reference = self._tracking_reference_signals(troj_state, troj_ref, outer_mode)
        diagnostics = self._common_step_diagnostics(
            controller_name="backstepping_trojnacki",
            outer_mode=outer_mode,
            pose_error=pose_error,
            body_cmd=body_cmd,
            body_cmd_dot=body_cmd_dot,
            tracking_reference=tracking_reference,
            theta_i=theta_i,
            theta_ref=theta_ref,
            e_theta=e_theta,
            e_omega=e_omega,
            wheel_omega_ref=wheel_omega_ref,
            wheel_alpha_ref=wheel_alpha_ref,
            runtime_signals=runtime_signals,
        )
        diagnostics["nu_reference"] = np.asarray(nu_reference, dtype=float).copy()
        diagnostics["nu_error"] = np.asarray(nu_error, dtype=float).copy()
        diagnostics["lyapunov_gradient_term"] = np.asarray(lyapunov_gradient, dtype=float).copy()
        diagnostics["backstepping_surface"] = np.asarray(backstepping_surface, dtype=float).copy()
        diagnostics["body_dynamic_cmd"] = np.asarray(body_dynamic_cmd, dtype=float).copy()
        diagnostics["lyapunov_mode_code"] = np.array([self._lyapunov_mode_code(lyapunov_mode)], dtype=float)
        # In this controller `u_cmd` denotes the wheel angular-acceleration
        # command `epsilon_cmd`, not the electrical current derivative.
        u_cmd = np.asarray(
            epsilon_cmd if outer_mode != "posture_terminal_hold" else np.zeros(4, dtype=float),
            dtype=float,
        ).copy()
        diagnostics["u_cmd"] = u_cmd.copy()
        diagnostics["u_cmd_nominal_prediction"] = np.asarray(epsilon_nominal_prediction, dtype=float).copy()
        diagnostics["torque_cmd_raw"] = np.asarray(torque_cmd_raw, dtype=float).copy()
        diagnostics["torque_cmd"] = np.asarray(torque_cmd, dtype=float).copy()
        diagnostics["current_cmd_raw"] = np.asarray(current_cmd_raw, dtype=float).copy()
        diagnostics["current_cmd"] = np.asarray(current_cmd, dtype=float).copy()
        diagnostics["current_ref_dot"] = np.asarray(current_ref_dot, dtype=float).copy()
        diagnostics["current_error"] = np.asarray(current_cmd - troj_state.current, dtype=float).copy()
        diagnostics["current_rate_cmd"] = np.asarray(current_rate_cmd, dtype=float).copy()
        diagnostics["current_rate_nominal_prediction"] = np.asarray(current_rate_nominal_prediction, dtype=float).copy()
        diagnostics["current_rate_applied"] = np.asarray(current_rate_applied, dtype=float).copy()
        diagnostics["voltage_cmd_raw"] = np.asarray(voltage_cmd_raw, dtype=float).copy()
        diagnostics["wheel_coupling_term"] = (
            np.zeros(4, dtype=float)
            if outer_mode == "posture_terminal_hold"
            else np.asarray(wheel_coupling, dtype=float).copy()
        )
        diagnostics.update(trim_diagnostics)
        diagnostics.update(hold_diagnostics)
        diagnostics["lyapunov_mode_name"] = lyapunov_mode

        if lyapunov_mode == "posture_lyapunov":
            # The posture branch exposes theorem-level variables so the logs can
            # be interpreted directly against the analytical derivation.
            diagnostics["posture_rho"] = np.array([float(design_data["rho"])], dtype=float)
            diagnostics["posture_phi"] = np.array([float(design_data["phi"])], dtype=float)
            diagnostics["posture_beta"] = np.array([float(design_data["beta"])], dtype=float)
            diagnostics["posture_gamma_vbar"] = np.array([float(design_data.get("gamma_vbar", 0.0))], dtype=float)
            diagnostics["posture_gamma_omega"] = np.array([float(design_data.get("gamma_omega", 0.0))], dtype=float)
            diagnostics["posture_gamma_vbar_dot"] = np.array(
                [float(design_data.get("gamma_vbar_dot", 0.0))],
                dtype=float,
            )
            diagnostics["posture_gamma_omega_dot"] = np.array(
                [float(design_data.get("gamma_omega_dot", 0.0))],
                dtype=float,
            )
            diagnostics["posture_dynamic_error"] = np.asarray(design_data["dynamic_error"], dtype=float).copy()
            diagnostics["posture_lyapunov_terms"] = np.asarray(design_data["lyapunov_terms"], dtype=float).copy()
        if outer_mode == "path_generic" and "path_tracking_reference" in design_data:
            # Extra path-tracking reference snapshot for projected-path analysis.
            diagnostics["path_tracking_reference_pose"] = np.asarray(
                design_data["path_tracking_reference"]["pose"],
                dtype=float,
            ).copy()
            diagnostics["path_tracking_reference_body"] = np.asarray(
                design_data["path_tracking_reference"]["body"],
                dtype=float,
            ).copy()

        return TrojnackiControlStep(
            voltage=np.asarray(voltage_cmd, dtype=float).copy(),
            wheel_theta_ref=np.asarray(theta_ref, dtype=float).copy(),
            wheel_omega_ref=np.asarray(wheel_omega_ref, dtype=float).copy(),
            wheel_alpha_ref=np.asarray(wheel_alpha_ref, dtype=float).copy(),
            torque_cmd=np.asarray(torque_cmd, dtype=float).copy(),
            current_cmd=np.asarray(current_cmd, dtype=float).copy(),
            body_reference=np.asarray(body_cmd, dtype=float).copy(),
            body_reference_dot=np.asarray(body_cmd_dot, dtype=float).copy(),
            u_cmd=u_cmd.copy(),
            diagnostics=diagnostics,
        )


__all__ = ["BacksteppingTrojnackiController"]
