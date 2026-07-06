# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Wheel/drive computed-torque controller for the Trojnacki branch.

This controller reuses the Trojnacki geometric outer loop to generate body
references, but the inner layer is no longer a simple wheel-space PD. Instead,
it uses the wheel/drive model to:
- prescribe wheel angular accelerations,
- invert the regularized wheel dynamics to obtain torque references,
- map those torques to current and voltage commands.

The file also contains two practical supervisory mechanisms:
- a terminal posture-hold mode near the final pose
- a circle-trim reference mode for steady circular path tracking
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_controllers.controllers.geometric_outer_loop_trojnacki import TrojnackiWheelVoltageControllerBase
from scout_controllers.gains import require_gain
from scout_model_trojnacki.control_step_trojnacki import TrojnackiControlStep


class ComputedTorqueTrojnackiController(TrojnackiWheelVoltageControllerBase):
    """Wheel/drive computed torque on top of the Trojnacki full-order plant."""

    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        controller_name = self.__class__.__name__
        # Wheel-space computed-torque gains on phase/speed tracking.
        self.k_ct_theta = require_gain(self.gains, "k_ct_theta", controller_name)
        self.k_ct_omega = require_gain(self.gains, "k_ct_omega", controller_name)
        # Low-speed / path-mode shaping of the wheel-phase feedback term.
        self.k_ct_theta_speed_epsilon = require_gain(self.gains, "k_ct_theta_speed_epsilon", controller_name)
        self.k_ct_theta_path_scale = require_gain(self.gains, "k_ct_theta_path_scale", controller_name)
        # Posture terminal-hold supervisor parameters.
        self.ct_posture_hold_torque_damping = require_gain(
            self.gains,
            "ct_posture_hold_torque_damping",
            controller_name,
        )
        self.ct_posture_terminal_hold_radius = require_gain(
            self.gains,
            "ct_posture_terminal_hold_radius",
            controller_name,
        )
        self.ct_posture_terminal_hold_yaw = require_gain(
            self.gains,
            "ct_posture_terminal_hold_yaw",
            controller_name,
        )
        self.ct_posture_idle_wheel_speed = require_gain(
            self.gains,
            "ct_posture_idle_wheel_speed",
            controller_name,
        )
        self.ct_posture_idle_current = require_gain(
            self.gains,
            "ct_posture_idle_current",
            controller_name,
        )
        self.k_current_reference = require_gain(self.gains, "k_current_reference", controller_name)
        # Internal controller states used by filtered current-reference shaping
        # and by the trim / hold supervisors.
        self._current_ref_filter_state: np.ndarray | None = None
        self._terminal_posture_hold_active = False
        self._prev_trim_wheel_omega_ref: np.ndarray | None = None

    def reset(self) -> None:
        """Reset outer-loop state and internal supervisor/filter memory."""
        super().reset()
        self._current_ref_filter_state = None
        self._terminal_posture_hold_active = False
        self._prev_trim_wheel_omega_ref = None

    def _regularized_inverse_wheel_dynamics(
        self,
        epsilon_i: np.ndarray,
        F_Aix: np.ndarray,
        F_Aiz: np.ndarray,
        omega_i: np.ndarray,
    ) -> np.ndarray:
        """Invert the regularized wheel rotational dynamics.

        This is the wheel-level computed-torque step:
        desired wheel angular acceleration `epsilon_i` plus tire/contact terms
        and rolling resistance are converted into the required drive torque.
        """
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

    def _filtered_current_reference_derivative(
        self,
        current_cmd_raw: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Low-pass the current reference through a first-order filter.

        The controller exposes both a raw current target and a filtered
        derivative command. This avoids abrupt reference steps at the
        electrical layer.
        """
        current_cmd_raw = np.asarray(current_cmd_raw, dtype=float).reshape(4)
        dt = max(float(dt), 1.0e-6)
        if self._current_ref_filter_state is None:
            self._current_ref_filter_state = current_cmd_raw.copy()
            return np.zeros(4, dtype=float)

        current_ref_dot = self.k_current_reference * (current_cmd_raw - self._current_ref_filter_state)
        self._current_ref_filter_state = self._current_ref_filter_state + dt * current_ref_dot
        return current_ref_dot.copy()

    def _maybe_apply_terminal_posture_hold(
        self,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
        pose_error: np.ndarray,
        outer_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Supervise posture tasks and switch to a zero-body-command hold near the goal.

        The hysteresis (`hold` vs `release`) prevents chattering when the robot
        oscillates near the terminal posture thresholds.
        """
        if not outer_mode.startswith("posture"):
            self._terminal_posture_hold_active = False
            return body_cmd, body_cmd_dot, outer_mode

        pose_error = np.asarray(pose_error, dtype=float).reshape(3)
        terminal_xy_error = float(np.linalg.norm(pose_error[0:2]))
        terminal_yaw_error = abs(float(pose_error[2]))
        hold_radius = max(float(self.ct_posture_terminal_hold_radius), 1.0e-9)
        hold_yaw = max(float(self.ct_posture_terminal_hold_yaw), 1.0e-9)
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

    def _maybe_apply_circle_trim_reference(
        self,
        *,
        troj_ref,
        outer_mode: str,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Optionally replace the kinematic wheel reference with a steady circle trim.

        In circular path mode, if a converged trim exists, the controller uses
        the trim wheel speeds instead of the raw kinematic body-to-wheel map.
        That makes the path reference more consistent with the full Trojnacki
        plant at steady state.
        """
        wheel_omega_ref_kin, wheel_alpha_ref_kin = self.model.body_to_wheel_reference(
            float(body_cmd[0]),
            float(body_cmd[1]),
            float(body_cmd_dot[0]),
            float(body_cmd_dot[1]),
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
        if outer_mode != "path_generic" or str(troj_ref.path_data.get("path_kind", "")).strip().lower() != "circle":
            self._prev_trim_wheel_omega_ref = None
            return wheel_omega_ref_kin, wheel_alpha_ref_kin, trim_diagnostics

        trim = self.model.solve_circle_trim(float(body_cmd[0]), float(body_cmd[1]))
        if trim is None or not trim.converged:
            self._prev_trim_wheel_omega_ref = None
            return wheel_omega_ref_kin, wheel_alpha_ref_kin, trim_diagnostics

        wheel_omega_ref = np.asarray(trim.wheel_omega, dtype=float).copy()
        # Wheel acceleration is reconstructed from the history of the trim
        # reference so the downstream computed-torque law still receives a
        # coherent acceleration target.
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

    def _posture_terminal_hold_actuation(
        self,
        troj_state,
    ) -> dict[str, np.ndarray]:
        """Actuation law used once terminal posture hold is active.

        If the rover is already nearly still, the controller idles with zero
        torque; otherwise it applies simple damping on wheel speed.
        """
        wheel_speed = np.asarray(troj_state.wheel_omega, dtype=float).reshape(4)
        current_state = np.asarray(troj_state.current, dtype=float).reshape(4)
        idle_active = bool(
            np.max(np.abs(wheel_speed)) <= float(self.ct_posture_idle_wheel_speed)
            and np.max(np.abs(current_state)) <= float(self.ct_posture_idle_current)
        )
        if idle_active:
            torque_cmd = np.zeros(4, dtype=float)
        else:
            torque_cmd = -float(self.ct_posture_hold_torque_damping) * wheel_speed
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
            "epsilon_cmd": np.zeros(4, dtype=float),
        }

    def update(
        self,
        state: np.ndarray,
        reference,
        dt: float,
        t: float,
    ) -> TrojnackiControlStep:
        """Run one controller step and return the resulting voltage-level control packet."""
        del t
        dt = max(float(dt), 1.0e-6)
        troj_state = self._state_from_input(state)
        troj_ref = self._require_reference(reference)

        # Shared geometric outer loop:
        # task reference -> body command `[v_x, omega_z]` and derivative.
        body_cmd, body_cmd_dot, pose_error, outer_mode = self._outer_loop_command(troj_state, troj_ref, dt)

        # Optional supervisor that switches posture tasks into a terminal hold.
        body_cmd, body_cmd_dot, outer_mode = self._maybe_apply_terminal_posture_hold(
            body_cmd,
            body_cmd_dot,
            pose_error,
            outer_mode,
        )

        # Optional replacement of the wheel reference with a steady-state trim
        # for circular path following.
        wheel_omega_ref, wheel_alpha_ref, trim_diagnostics = self._maybe_apply_circle_trim_reference(
            troj_ref=troj_ref,
            outer_mode=outer_mode,
            body_cmd=body_cmd,
            body_cmd_dot=body_cmd_dot,
            dt=dt,
        )
        theta_i = self._update_actual_wheel_positions(troj_state.wheel_omega, dt)
        theta_ref = self._update_reference_wheel_positions(wheel_omega_ref, dt)
        e_theta = theta_ref - theta_i
        e_omega = wheel_omega_ref - troj_state.wheel_omega
        # Phase feedback fades out at very low wheel speed and can be
        # deliberately reduced in path mode.
        wheel_speed_scale = float(
            np.max(np.abs(wheel_omega_ref))
            / (np.max(np.abs(wheel_omega_ref)) + max(self.k_ct_theta_speed_epsilon, 1.0e-9))
        )
        theta_feedback_mode_scale = 1.0
        if outer_mode == "path_generic":
            theta_feedback_mode_scale = float(self.k_ct_theta_path_scale)
        theta_feedback_weight = wheel_speed_scale * theta_feedback_mode_scale

        runtime_signals = self._runtime_signals(state, troj_ref)
        F_Aix = np.asarray(runtime_signals["F_Aix"], dtype=float)
        F_Aiz = np.asarray(runtime_signals["F_Aiz"], dtype=float)
        hold_diagnostics: dict[str, np.ndarray] = {
            "terminal_hold_idle_active": np.zeros(1, dtype=float),
        }
        if outer_mode == "posture_terminal_hold":
            # In terminal hold the controller bypasses the ordinary inverse
            # wheel-dynamics law and applies damping/idle logic directly.
            hold_actuation = self._posture_terminal_hold_actuation(troj_state)
            hold_diagnostics["terminal_hold_idle_active"] = hold_actuation["idle_active"].copy()
            epsilon_cmd = hold_actuation["epsilon_cmd"].copy()
            torque_cmd_raw = hold_actuation["torque_cmd_raw"].copy()
            torque_cmd = hold_actuation["torque_cmd"].copy()
            current_cmd_raw = hold_actuation["current_cmd_raw"].copy()
            current_cmd = hold_actuation["current_cmd"].copy()
            current_ref_dot = hold_actuation["current_ref_dot"].copy()
            current_rate_cmd = hold_actuation["current_rate_cmd"].copy()
            voltage_cmd_raw = hold_actuation["voltage_cmd_raw"].copy()
            voltage_cmd = hold_actuation["voltage_cmd"].copy()
        else:
            # Wheel-space computed torque:
            # desired wheel acceleration + phase/speed feedback.
            epsilon_cmd = wheel_alpha_ref + theta_feedback_weight * self.k_ct_theta * e_theta + self.k_ct_omega * e_omega
            torque_cmd_raw = self._regularized_inverse_wheel_dynamics(
                epsilon_i=epsilon_cmd,
                F_Aix=F_Aix,
                F_Aiz=F_Aiz,
                omega_i=troj_state.wheel_omega,
            )
            torque_cmd = np.clip(np.asarray(torque_cmd_raw, dtype=float), -self.max_torque, self.max_torque)
            current_cmd_raw = self.model.plant.drive.eq_29_inverse_current(torque_cmd)
            # Filtered current-reference dynamics plus tracking correction at
            # the electrical layer.
            current_ref_dot = self._filtered_current_reference_derivative(current_cmd_raw, dt)
            current_cmd = current_cmd_raw.copy()
            current_error = current_cmd_raw - troj_state.current
            current_rate_cmd = current_ref_dot + self.k_current_tracking * current_error
            voltage_cmd_raw = self.model.plant.drive.eq_29_inverse_voltage(
                di_i_dt=current_rate_cmd,
                i_i=current_cmd,
                omega_id=wheel_omega_ref,
            )
            voltage_cmd = np.clip(np.asarray(voltage_cmd_raw, dtype=float), -self.max_voltage, self.max_voltage)

        # Nominal diagnostics used to compare the intended inverse model with
        # the actually applied torque/voltage command after saturation.
        epsilon_nominal_prediction = self._predict_regularized_wheel_acceleration(
            torque_cmd=torque_cmd,
            F_Aix=F_Aix,
            F_Aiz=F_Aiz,
            omega_i=troj_state.wheel_omega,
        )
        if outer_mode == "posture_terminal_hold":
            current_rate_nominal_prediction = self.model.plant.drive.eq_28_current_dynamics(
                u_i=voltage_cmd_raw,
                i_i=troj_state.current,
                omega_i=troj_state.wheel_omega,
            )
        else:
            current_rate_nominal_prediction = self.model.plant.drive.eq_28_current_dynamics(
                u_i=voltage_cmd_raw,
                i_i=current_cmd,
                omega_i=wheel_omega_ref,
            )
        current_rate_applied = self.model.plant.drive.eq_28_current_dynamics(
            u_i=voltage_cmd,
            i_i=troj_state.current,
            omega_i=troj_state.wheel_omega,
        )

        tracking_reference = self._tracking_reference_signals(troj_state, troj_ref, outer_mode)
        diagnostics = self._common_step_diagnostics(
            controller_name="computed_torque_trojnacki",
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
        # In this controller `u_cmd` denotes the commanded wheel angular
        # acceleration `epsilon_cmd`, not the electrical current derivative.
        diagnostics["u_cmd"] = epsilon_cmd.copy()
        diagnostics["theta_feedback_weight"] = np.array([theta_feedback_weight], dtype=float)
        diagnostics["theta_feedback_mode_scale"] = np.array([theta_feedback_mode_scale], dtype=float)
        diagnostics["u_cmd_nominal_prediction"] = epsilon_nominal_prediction.copy()
        diagnostics["torque_cmd_raw"] = np.asarray(torque_cmd_raw, dtype=float).copy()
        diagnostics["current_rate_cmd"] = current_rate_cmd.copy()
        diagnostics["current_ref_dot"] = current_ref_dot.copy()
        diagnostics["current_rate_nominal_prediction"] = current_rate_nominal_prediction.copy()
        diagnostics["current_rate_applied"] = current_rate_applied.copy()
        diagnostics["torque_cmd"] = torque_cmd.copy()
        diagnostics["current_cmd_raw"] = current_cmd_raw.copy()
        diagnostics["current_cmd"] = current_cmd.copy()
        diagnostics["voltage_cmd_raw"] = voltage_cmd_raw.copy()
        diagnostics.update(trim_diagnostics)
        diagnostics.update(hold_diagnostics)

        return TrojnackiControlStep(
            voltage=voltage_cmd.copy(),
            wheel_theta_ref=theta_ref.copy(),
            wheel_omega_ref=wheel_omega_ref.copy(),
            wheel_alpha_ref=wheel_alpha_ref.copy(),
            torque_cmd=torque_cmd.copy(),
            current_cmd=current_cmd.copy(),
            body_reference=body_cmd.copy(),
            body_reference_dot=body_cmd_dot.copy(),
            u_cmd=epsilon_cmd.copy(),
            diagnostics=diagnostics,
        )


__all__ = ["ComputedTorqueTrojnackiController"]
