# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Adaptive backstepping controllers for the Trojnacki rover branch.

This file contains two related adaptive viewpoints:

- a wheel-torque regressor branch tied to the paper-faithful mechanical wheel
  dynamics
- a wheel-drive identification branch that moves estimation to the electrical
  current layer, where the on-ground system is more cleanly identifiable

The public controller exported at the end of the file uses the second option,
so ordinary tracking tasks and dedicated identification scenarios share the
same adaptive parameter vector on the drive side.
"""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from scout_controllers.controllers.backstepping_trojnacki import BacksteppingTrojnackiController
from scout_controllers.gains import require_gain
from scout_model_trojnacki.control_step_trojnacki import TrojnackiControlStep
from scout_model_trojnacki.state_trojnacki import TrojnackiState


ProjectTrojnackiParameterHatFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class TrojnackiAdaptationStep:
    """Container for one discrete adaptive update."""

    parameter_hat_next: np.ndarray
    parameter_dot: np.ndarray
    drive: np.ndarray
    normalizer: np.ndarray
    projection_active: np.ndarray
    gate_scale: np.ndarray
    leakage: np.ndarray


class BaseTrojnackiAdaptationPolicy:
    """Base interface for Trojnacki adaptive update policies."""

    _EPS = 1.0e-6

    def __init__(
        self,
        gains: dict[str, object],
        *,
        parameter_hat0: np.ndarray,
        controller_name: str,
    ) -> None:
        self._parameter_hat0 = np.asarray(parameter_hat0, dtype=float).reshape(3).copy()
        self._adaptation_gain = np.array(
            [
                require_gain(gains, "gamma_wheel_inertia", controller_name),
                require_gain(gains, "gamma_longitudinal_gain", controller_name),
                require_gain(gains, "gamma_rolling_friction", controller_name),
            ],
            dtype=float,
        )

    @property
    def parameter_hat0(self) -> np.ndarray:
        return self._parameter_hat0.copy()

    def reset_parameter_hat(self) -> np.ndarray:
        return self.parameter_hat0

    def _resolve_channel_mask(self, channel_mask: np.ndarray | None) -> np.ndarray:
        """Convert optional per-parameter weights into a safe mask vector."""
        if channel_mask is None:
            return np.ones(3, dtype=float)
        mask = np.asarray(channel_mask, dtype=float).reshape(3)
        return np.clip(mask, 0.0, 1.0)

    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        outer_mode_gain_scale: float,
        actuation_gate: float,
        project_parameter_hat: ProjectTrojnackiParameterHatFn,
    ) -> TrojnackiAdaptationStep:
        raise NotImplementedError


class TrackingRegularizedTrojnackiAdaptationPolicy(BaseTrojnackiAdaptationPolicy):
    """Tracking-oriented policy with dead-zone, normalization, and leakage."""

    def __init__(
        self,
        gains: dict[str, object],
        *,
        parameter_hat0: np.ndarray,
        controller_name: str,
    ) -> None:
        super().__init__(gains, parameter_hat0=parameter_hat0, controller_name=controller_name)
        self._adaptation_surface_deadzone = max(
            float(gains.get("adaptive_surface_deadzone", 0.05)),
            0.0,
        )
        self._adaptation_leakage = np.array(
            [
                require_gain(gains, "sigma_wheel_inertia", controller_name),
                require_gain(gains, "sigma_longitudinal_gain", controller_name),
                require_gain(gains, "sigma_rolling_friction", controller_name),
            ],
            dtype=float,
        )

    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        outer_mode_gain_scale: float,
        actuation_gate: float,
        project_parameter_hat: ProjectTrojnackiParameterHatFn,
    ) -> TrojnackiAdaptationStep:
        dt = max(float(dt), self._EPS)
        # The mechanical Trojnacki adaptive law uses a 4x3 regressor:
        # 4 wheel equations, 3 shared parameters.
        regressor = np.asarray(adaptation_regressor, dtype=float).reshape(4, 3)
        surface = np.asarray(adaptation_surface, dtype=float).reshape(4)
        parameter_hat_arr = np.asarray(parameter_hat, dtype=float).reshape(3)
        mask = self._resolve_channel_mask(channel_mask)
        surface_norm = float(np.linalg.norm(surface))
        raw_drive = regressor.T @ surface
        normalizer_scalar = 1.0 + float(np.sum(regressor * regressor))

        if surface_norm <= self._adaptation_surface_deadzone:
            gate_scale_scalar = 0.0
        else:
            gate_scale_scalar = (surface_norm - self._adaptation_surface_deadzone) / max(surface_norm, self._EPS)
        drive = mask * (float(actuation_gate) * gate_scale_scalar * raw_drive / normalizer_scalar)

        if self._adaptation_surface_deadzone > self._EPS:
            leakage_scale = min(1.0, self._adaptation_surface_deadzone / max(surface_norm, self._EPS))
        else:
            leakage_scale = 0.0
        leakage = mask * leakage_scale * self._adaptation_leakage * (parameter_hat_arr - self._parameter_hat0)

        parameter_dot = mask * (float(outer_mode_gain_scale) * self._adaptation_gain * drive - leakage)
        parameter_candidate = parameter_hat_arr + dt * parameter_dot
        parameter_hat_next, projection_active = project_parameter_hat(parameter_candidate)
        return TrojnackiAdaptationStep(
            parameter_hat_next=np.asarray(parameter_hat_next, dtype=float).reshape(3).copy(),
            parameter_dot=np.asarray(parameter_dot, dtype=float).reshape(3).copy(),
            drive=np.asarray(drive, dtype=float).reshape(3).copy(),
            normalizer=np.full(3, normalizer_scalar, dtype=float),
            projection_active=np.asarray(projection_active, dtype=float).reshape(3).copy(),
            gate_scale=np.full(3, float(actuation_gate) * gate_scale_scalar, dtype=float),
            leakage=np.asarray(leakage, dtype=float).reshape(3).copy(),
        )


class IdentificationOrientedTrojnackiAdaptationPolicy(BaseTrojnackiAdaptationPolicy):
    """Identification-oriented policy closer to raw `Gamma Y^T s` updates."""

    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        outer_mode_gain_scale: float,
        actuation_gate: float,
        project_parameter_hat: ProjectTrojnackiParameterHatFn,
    ) -> TrojnackiAdaptationStep:
        del outer_mode_gain_scale
        del actuation_gate
        dt = max(float(dt), self._EPS)
        regressor = np.asarray(adaptation_regressor, dtype=float).reshape(4, 3)
        surface = np.asarray(adaptation_surface, dtype=float).reshape(4)
        parameter_hat_arr = np.asarray(parameter_hat, dtype=float).reshape(3)
        mask = self._resolve_channel_mask(channel_mask)

        channel_normalizer = 1.0 + np.sum(regressor * regressor, axis=0)
        drive = mask * ((regressor.T @ surface) / channel_normalizer)
        parameter_dot = mask * (self._adaptation_gain * drive)
        parameter_candidate = parameter_hat_arr + dt * parameter_dot
        parameter_hat_next, projection_active = project_parameter_hat(parameter_candidate)
        return TrojnackiAdaptationStep(
            parameter_hat_next=np.asarray(parameter_hat_next, dtype=float).reshape(3).copy(),
            parameter_dot=np.asarray(parameter_dot, dtype=float).reshape(3).copy(),
            drive=np.asarray(drive, dtype=float).reshape(3).copy(),
            normalizer=np.asarray(channel_normalizer, dtype=float).reshape(3).copy(),
            projection_active=np.asarray(projection_active, dtype=float).reshape(3).copy(),
            gate_scale=np.ones(3, dtype=float),
            leakage=np.zeros(3, dtype=float),
        )


class _BaseAdaptiveBacksteppingTrojnackiController(BacksteppingTrojnackiController):
    """Adaptive backstepping on the Trojnacki wheel dynamics.

    The adaptive layer follows the regressor-based construction of rob2,
    specialized to the paper-faithful Trojnacki wheel dynamics

        tau_i = I_Wy * epsilon_i + F_Aix * r_i + F_Aiz * r_i * f_r * sgn(omega_i).

    We use the regularized sign already employed by the Trojnacki closed-loop
    branch, and write the commanded wheel torque in the linear regressor form

        tau = Y_tau(epsilon, F_Aix, F_Aiz, omega) * pi_hat

    with shared parameter vector

        pi = [I_Wy, c_x, f_r]

    where `c_x` multiplies the longitudinal contact contribution and is
    nominally equal to one. This keeps the adaptive law linear in the
    estimated parameters exactly as required by rob2:

        pi_hat_dot = Gamma Y_tau^T s

    with `s` equal to the wheel-speed backstepping surface. The electrical
    current and voltage layers are then realized through the exact Trojnacki
    drive inverse, so the adaptive branch remains fully grounded in the
    original model instead of collapsing to a lumped disturbance bias.
    """

    _EPS = 1.0e-6
    controller_diagnostics_name = "adaptive_backstepping_trojnacki"
    adaptation_mode_code_value = 1.0
    adaptation_policy_cls: type[BaseTrojnackiAdaptationPolicy] = TrackingRegularizedTrojnackiAdaptationPolicy

    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        controller_name = self.__class__.__name__
        plant = self.model.plant

        # These gains parameterize the practical adaptive law used by the
        # wheel-torque branch. The policy class decides how they are combined
        # with gating, dead-zones, leakage, and normalization.
        self.gamma_wheel_inertia = require_gain(self.gains, "gamma_wheel_inertia", controller_name)
        self.gamma_longitudinal_gain = require_gain(self.gains, "gamma_longitudinal_gain", controller_name)
        self.gamma_rolling_friction = require_gain(self.gains, "gamma_rolling_friction", controller_name)
        self.sigma_wheel_inertia = require_gain(self.gains, "sigma_wheel_inertia", controller_name)
        self.sigma_longitudinal_gain = require_gain(self.gains, "sigma_longitudinal_gain", controller_name)
        self.sigma_rolling_friction = require_gain(self.gains, "sigma_rolling_friction", controller_name)
        self.adaptive_surface_deadzone = max(
            require_gain(self.gains, "adaptive_surface_deadzone", controller_name),
            0.0,
        )
        self.adaptive_gamma_posture_scale = max(
            float(self.gains.get("adaptive_gamma_posture_scale", 0.25)),
            0.0,
        )
        self.adaptive_gamma_trajectory_scale = max(
            float(self.gains.get("adaptive_gamma_trajectory_scale", 1.0)),
            0.0,
        )
        self.adaptive_gamma_path_scale = max(
            float(self.gains.get("adaptive_gamma_path_scale", 0.75)),
            0.0,
        )

        self._parameter_true = self._parameter_vector_from_plant(plant)
        self._parameter_nominal = self._build_parameter_nominal_from_true(self._parameter_true)
        self._parameter_hat0 = self._build_parameter_hat0_from_nominal(self._parameter_nominal)
        self._parameter_hat = self._parameter_hat0.copy()

        # Projection bounds keep the estimate inside a physically meaningful and
        # numerically safe region around the nominal wheel model.
        inertia_min_scale = max(float(self.gains.get("adaptive_wheel_inertia_min_scale", 0.25)), self._EPS)
        inertia_max_scale = max(float(self.gains.get("adaptive_wheel_inertia_max_scale", 4.0)), inertia_min_scale)
        friction_max_scale = max(float(self.gains.get("adaptive_rolling_friction_max_scale", 4.0)), 0.0)
        self._wheel_inertia_bounds = (
            inertia_min_scale * self._parameter_nominal[0],
            inertia_max_scale * self._parameter_nominal[0],
        )
        self._longitudinal_gain_bounds = (
            max(float(self.gains.get("adaptive_longitudinal_gain_min", 0.25)), 0.0),
            max(float(self.gains.get("adaptive_longitudinal_gain_max", 2.5)), 0.25),
        )
        self._rolling_friction_bounds = (
            0.0,
            friction_max_scale * self._parameter_nominal[2],
        )
        self._parameter_hat0, _projection_active0 = self._project_parameter_hat(self._parameter_hat0)
        self._adaptation_policy = self.adaptation_policy_cls(
            self.gains,
            parameter_hat0=self._parameter_hat0,
            controller_name=self.controller_diagnostics_name,
        )
        self._parameter_hat = self._adaptation_policy.reset_parameter_hat()
        self._contact_estimator = self._build_contact_estimator()
        self._contact_estimator.reset_runtime_state()

    def reset(self) -> None:
        super().reset()
        self._parameter_hat = self._adaptation_policy.reset_parameter_hat()
        self._contact_estimator.reset_runtime_state()

    @property
    def parameter_hat(self) -> np.ndarray:
        return self._parameter_hat.copy()

    @property
    def wheel_inertia_hat(self) -> float:
        return float(self._parameter_hat[0])

    @property
    def longitudinal_gain_hat(self) -> float:
        return float(self._parameter_hat[1])

    @property
    def rolling_friction_hat(self) -> float:
        return float(self._parameter_hat[2])

    def _wheel_inertia_for_current_backstepping(self) -> float:
        return float(self._parameter_hat[0])

    @staticmethod
    def _parameter_vector_from_plant(plant) -> np.ndarray:
        return np.array(
            [
                float(plant.wheel.I_Wy),
                1.0,
                float(plant.wheel.f_r),
            ],
            dtype=float,
        )

    def _build_parameter_nominal_from_true(self, parameter_true: np.ndarray) -> np.ndarray:
        return np.asarray(parameter_true, dtype=float).reshape(3).copy()

    def _build_parameter_hat0_from_nominal(self, parameter_nominal: np.ndarray) -> np.ndarray:
        nominal = np.asarray(parameter_nominal, dtype=float).reshape(3)
        return np.array(
            [
                float(self.gains.get("adaptive_init_wheel_inertia_scale", 1.0)) * nominal[0],
                float(self.gains.get("adaptive_init_longitudinal_gain_scale", 1.0)) * nominal[1],
                float(self.gains.get("adaptive_init_rolling_friction_scale", 1.0)) * nominal[2],
            ],
            dtype=float,
        )

    def _nominal_contact_parameter_overrides(self, parameter_nominal: np.ndarray) -> dict[str, float]:
        nominal = np.asarray(parameter_nominal, dtype=float).reshape(3)
        return {
            "wheel.I_Wy_kg_m2": float(nominal[0]),
            "wheel.f_r": float(nominal[2]),
        }

    def _build_contact_estimator(self):
        return self.model.build_auxiliary_plant(
            parameter_overrides=self._nominal_contact_parameter_overrides(self._parameter_nominal),
        )

    def _torque_regressor(
        self,
        epsilon_cmd: np.ndarray,
        F_Aix: np.ndarray,
        F_Aiz: np.ndarray,
        omega_i: np.ndarray,
    ) -> np.ndarray:
        """Build the linear wheel-torque regressor `Y_tau`.

        Each row corresponds to one wheel and each column multiplies one of the
        shared parameters `[I_Wy, c_x, f_r]`.
        """
        plant = self.model.plant
        epsilon_cmd = np.asarray(epsilon_cmd, dtype=float).reshape(4)
        F_Aix = np.asarray(F_Aix, dtype=float).reshape(4)
        F_Aiz = np.asarray(F_Aiz, dtype=float).reshape(4)
        omega_i = np.asarray(omega_i, dtype=float).reshape(4)
        smooth_sign = np.tanh(float(plant.smooth_sign_gain_wheel) * omega_i)
        traction_term = F_Aix * plant.wheel.r_i
        rolling_term = F_Aiz * plant.wheel.r_i * smooth_sign
        return np.column_stack([epsilon_cmd, traction_term, rolling_term])

    def _project_parameter_hat(self, parameter_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project the mechanical estimate into its admissible box."""
        projected = np.asarray(parameter_hat, dtype=float).reshape(3).copy()
        projection_active = np.zeros(3, dtype=float)

        wheel_inertia_min, wheel_inertia_max = self._wheel_inertia_bounds
        if projected[0] < wheel_inertia_min:
            projected[0] = wheel_inertia_min
            projection_active[0] = 1.0
        elif projected[0] > wheel_inertia_max:
            projected[0] = wheel_inertia_max
            projection_active[0] = 1.0

        longitudinal_gain_min, longitudinal_gain_max = self._longitudinal_gain_bounds
        if projected[1] < longitudinal_gain_min:
            projected[1] = longitudinal_gain_min
            projection_active[1] = 1.0
        elif projected[1] > longitudinal_gain_max:
            projected[1] = longitudinal_gain_max
            projection_active[1] = 1.0

        rolling_friction_min, rolling_friction_max = self._rolling_friction_bounds
        if projected[2] < rolling_friction_min:
            projected[2] = rolling_friction_min
            projection_active[2] = 1.0
        elif projected[2] > rolling_friction_max:
            projected[2] = rolling_friction_max
            projection_active[2] = 1.0

        return projected, projection_active

    def _update_parameters(
        self,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        *,
        outer_mode: str,
        actuation_gate: float,
        channel_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply one policy update with extra scaling tied to the outer mode."""
        gain_scale = self._mode_scaled_gain(
            outer_mode,
            posture_scale=float(self.adaptive_gamma_posture_scale),
            trajectory_scale=float(self.adaptive_gamma_trajectory_scale),
            path_scale=float(self.adaptive_gamma_path_scale),
        )
        step = self._adaptation_policy.update(
            parameter_hat=self._parameter_hat,
            adaptation_regressor=adaptation_regressor,
            adaptation_surface=adaptation_surface,
            dt=dt,
            channel_mask=channel_mask,
            outer_mode_gain_scale=gain_scale,
            actuation_gate=actuation_gate,
            project_parameter_hat=self._project_parameter_hat,
        )
        self._parameter_hat = step.parameter_hat_next.copy()
        return (
            step.drive.copy(),
            step.parameter_dot.copy(),
            step.normalizer.copy(),
            step.projection_active.copy(),
            step.gate_scale.copy(),
            step.leakage.copy(),
        )

    @staticmethod
    def _adaptation_policy_name() -> str:
        return "tracking_regularized"

    @staticmethod
    def _identification_channel_mask_and_code(reference) -> tuple[np.ndarray, float]:
        del reference
        return np.ones(3, dtype=float), 0.0

    @staticmethod
    def _contact_regressor_mode_name() -> str:
        return "runtime_true"

    @staticmethod
    def _contact_regressor_mode_code() -> float:
        return 0.0

    def _uses_internal_contact_estimator(self) -> bool:
        return False

    def _use_internal_contact_estimator_for_control(self) -> bool:
        return False

    def _nominal_contact_estimate(self, troj_state: TrojnackiState) -> dict[str, np.ndarray] | None:
        """Estimate contact forces with an auxiliary nominal Trojnacki plant."""
        estimator = self._contact_estimator
        R_qdot = np.array([troj_state.v_Rx, troj_state.v_Ry, troj_state.omega_z], dtype=float)
        R_v_Ai = estimator.kinematics.R_v_Ai(R_qdot)
        lambda_i = estimator.kinematics.lambda_i(R_v_Ai, troj_state.wheel_omega)
        alpha_i = estimator.kinematics.alpha_i(R_v_Ai)
        v_Aix = np.asarray(R_v_Ai[:, 0], dtype=float)
        try:
            contact = estimator.solve_planar_contact(
                lambda_i=lambda_i,
                alpha_i=alpha_i,
                v_Aix=v_Aix,
                R_v_Ai=R_v_Ai,
                omega_i=troj_state.wheel_omega,
            )
        except Exception:
            estimator.reset_runtime_state()
            try:
                contact = estimator.solve_planar_contact(
                    lambda_i=lambda_i,
                    alpha_i=alpha_i,
                    v_Aix=v_Aix,
                    initial_guess=np.zeros(2, dtype=float),
                    R_v_Ai=R_v_Ai,
                    omega_i=troj_state.wheel_omega,
                )
            except Exception:
                return None

        return {
            "R_v_Ai": np.asarray(R_v_Ai, dtype=float).copy(),
            "lambda_i": np.asarray(contact.lambda_i_eff, dtype=float).copy(),
            "alpha_i": np.asarray(contact.alpha_i_eff, dtype=float).copy(),
            "F_Aix": np.asarray(contact.F_Aix, dtype=float).copy(),
            "F_Aiz": np.asarray(contact.F_Aiz, dtype=float).copy(),
            "solver_residual": np.asarray(contact.residual, dtype=float).copy(),
            "solver_iterations": np.array([float(contact.iterations)], dtype=float),
            "solver_converged": np.array([1.0 if bool(contact.converged) else 0.0], dtype=float),
        }

    def _contact_regressor_signals(
        self,
        troj_state: TrojnackiState,
        runtime_signals: dict[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | str]]:
        """Choose which contact quantities feed the adaptive regressor."""
        if self._uses_internal_contact_estimator():
            estimated = self._nominal_contact_estimate(troj_state)
            if estimated is not None:
                diagnostics: dict[str, np.ndarray | str] = {
                    "contact_regressor_mode_name": self._contact_regressor_mode_name(),
                    "contact_regressor_mode_code": np.array([self._contact_regressor_mode_code()], dtype=float),
                    "estimated_contact_F_Aix": estimated["F_Aix"].copy(),
                    "estimated_contact_F_Aiz": estimated["F_Aiz"].copy(),
                    "estimated_contact_lambda_i": estimated["lambda_i"].copy(),
                    "estimated_contact_alpha_i": estimated["alpha_i"].copy(),
                    "estimated_contact_solver_residual": estimated["solver_residual"].copy(),
                    "estimated_contact_solver_iterations": estimated["solver_iterations"].copy(),
                    "estimated_contact_solver_converged": estimated["solver_converged"].copy(),
                }
                return estimated, diagnostics

        diagnostics = {
            "contact_regressor_mode_name": "runtime_true",
            "contact_regressor_mode_code": np.array([0.0], dtype=float),
        }
        return (
            {
                "F_Aix": np.asarray(runtime_signals["F_Aix"], dtype=float).copy(),
                "F_Aiz": np.asarray(runtime_signals["F_Aiz"], dtype=float).copy(),
                "lambda_i": np.asarray(runtime_signals["lambda_i"], dtype=float).copy(),
                "alpha_i": np.asarray(runtime_signals["alpha_i"], dtype=float).copy(),
            },
            diagnostics,
        )

    def _adaptation_mode_code(self) -> float:
        return float(self.adaptation_mode_code_value)

    def update(
        self,
        state: np.ndarray,
        reference,
        dt: float,
        t: float,
    ) -> TrojnackiControlStep:
        del t
        dt = max(float(dt), 1.0e-6)
        troj_state = self._state_from_input(state)
        troj_ref = self._require_reference(reference)

        # Outer-loop geometric / posture design inherited from the Trojnacki
        # backstepping controller.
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
        adaptation_regressor = np.zeros((4, 3), dtype=float)
        adaptation_surface = np.zeros(4, dtype=float)
        adaptation_drive = np.zeros(3, dtype=float)
        parameter_dot = np.zeros(3, dtype=float)
        adaptation_normalizer = np.ones(3, dtype=float)
        parameter_projection_active = np.zeros(3, dtype=float)
        adaptation_gate_scale = np.zeros(3, dtype=float)
        adaptation_leakage_term = np.zeros(3, dtype=float)
        adaptation_actuation_gate = np.zeros(1, dtype=float)
        adaptation_channel_mask = np.ones(3, dtype=float)
        adaptation_channel_code = np.zeros(1, dtype=float)
        parameter_hat_control = self._parameter_hat.copy()

        if outer_mode == "posture_terminal_hold":
            # Terminal hold bypasses the adaptive branch and simply keeps the
            # rover at rest around the final posture.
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
            epsilon_cmd = np.zeros(4, dtype=float)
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
            contact_regressor_signals, contact_regressor_diagnostics = self._contact_regressor_signals(
                troj_state,
                runtime_signals,
            )
            adaptation_F_Aix = np.asarray(contact_regressor_signals["F_Aix"], dtype=float)
            adaptation_F_Aiz = np.asarray(contact_regressor_signals["F_Aiz"], dtype=float)
            if self._use_internal_contact_estimator_for_control():
                control_F_Aix = adaptation_F_Aix.copy()
                control_F_Aiz = adaptation_F_Aiz.copy()
                control_contact_mode_name = str(contact_regressor_diagnostics["contact_regressor_mode_name"])
                control_contact_mode_code = np.array(
                    [float(contact_regressor_diagnostics["contact_regressor_mode_code"][0])],
                    dtype=float,
                )
            else:
                control_F_Aix = np.asarray(runtime_signals["F_Aix"], dtype=float)
                control_F_Aiz = np.asarray(runtime_signals["F_Aiz"], dtype=float)
                control_contact_mode_name = "runtime_true"
                control_contact_mode_code = np.array([0.0], dtype=float)
            # The adaptive regressor may use different contact signals from the
            # actual command synthesis, depending on the subclass policy.
            epsilon_cmd, wheel_speed_surface, wheel_coupling = self._wheel_speed_backstepping_virtual_control(
                troj_state,
                wheel_omega_ref=wheel_omega_ref,
                wheel_alpha_ref=wheel_alpha_ref,
                lyapunov_gradient_body=lyapunov_gradient,
                outer_mode=outer_mode,
            )
            adaptation_regressor = self._torque_regressor(
                epsilon_cmd=epsilon_cmd,
                F_Aix=adaptation_F_Aix,
                F_Aiz=adaptation_F_Aiz,
                omega_i=troj_state.wheel_omega,
            )
            control_regressor = self._torque_regressor(
                epsilon_cmd=epsilon_cmd,
                F_Aix=control_F_Aix,
                F_Aiz=control_F_Aiz,
                omega_i=troj_state.wheel_omega,
            )
            torque_cmd_raw = control_regressor @ parameter_hat_control
            torque_cmd = np.clip(np.asarray(torque_cmd_raw, dtype=float), -self.max_torque, self.max_torque)
            current_cmd_raw = self.model.plant.drive.eq_29_inverse_current(torque_cmd_raw)
            current_cmd = self.model.plant.drive.eq_29_inverse_current(torque_cmd)
            current_ref_dot = self._discrete_current_reference_derivative(current_cmd, dt)
            current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd = self._current_backstepping_voltage(
                troj_state,
                current_reference=current_cmd,
                current_reference_dot=current_ref_dot,
                wheel_speed_surface=wheel_speed_surface,
                outer_mode=outer_mode,
            )

            epsilon_nominal_prediction = self._predict_regularized_wheel_acceleration(
                torque_cmd=torque_cmd,
                F_Aix=control_F_Aix,
                F_Aiz=control_F_Aiz,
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
            _body_dynamic_cmd, body_dynamic_cmd = self.model.wheel_to_body_reference(
                wheel_omega_ref,
                epsilon_cmd,
            )
            backstepping_surface = wheel_speed_surface.copy()
            adaptation_surface = wheel_speed_surface.copy()
            torque_saturated = bool(np.max(np.abs(torque_cmd_raw)) > float(self.max_torque) + 1.0e-9)
            voltage_saturated = bool(np.max(np.abs(voltage_cmd_raw)) > float(self.max_voltage) + 1.0e-9)
            # Freeze adaptation under saturation so the estimator does not learn
            # from clipped actuation.
            actuation_gate = 0.0 if torque_saturated or voltage_saturated else 1.0
            adaptation_actuation_gate = np.array([actuation_gate], dtype=float)
            adaptation_channel_mask, channel_code = self._identification_channel_mask_and_code(troj_ref)
            adaptation_channel_code = np.array([channel_code], dtype=float)
            (
                adaptation_drive,
                parameter_dot,
                adaptation_normalizer,
                parameter_projection_active,
                adaptation_gate_scale,
                adaptation_leakage_term,
            ) = self._update_parameters(
                adaptation_regressor,
                adaptation_surface,
                dt,
                outer_mode=outer_mode,
                actuation_gate=actuation_gate,
                channel_mask=adaptation_channel_mask,
            )

        tracking_reference = self._tracking_reference_signals(troj_state, troj_ref, outer_mode)
        # Diagnostics expose both adaptive internals and the usual Trojnacki
        # wheel/current/voltage signals.
        diagnostics = self._common_step_diagnostics(
            controller_name=self.controller_diagnostics_name,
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
        diagnostics["adaptation_mode_code"] = np.array([self._adaptation_mode_code()], dtype=float)
        diagnostics["adaptation_policy_name"] = self._adaptation_policy_name()
        diagnostics["adaptation_channel_mask"] = np.asarray(adaptation_channel_mask, dtype=float).copy()
        diagnostics["adaptation_channel_code"] = np.asarray(adaptation_channel_code, dtype=float).copy()
        diagnostics["u_cmd"] = np.asarray(body_dynamic_cmd, dtype=float).copy()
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
        diagnostics["adaptation_surface"] = np.asarray(adaptation_surface, dtype=float).copy()
        diagnostics["adaptation_regressor"] = np.asarray(adaptation_regressor, dtype=float).copy()
        diagnostics["control_regressor"] = (
            np.asarray(control_regressor, dtype=float).copy()
            if outer_mode != "posture_terminal_hold"
            else np.zeros((4, 3), dtype=float)
        )
        diagnostics["adaptation_channel_drive"] = np.asarray(adaptation_drive, dtype=float).copy()
        diagnostics["adaptation_normalizer"] = np.asarray(adaptation_normalizer, dtype=float).copy()
        diagnostics["parameter_projection_active"] = np.asarray(parameter_projection_active, dtype=float).copy()
        diagnostics["adaptation_gate_scale"] = np.asarray(adaptation_gate_scale, dtype=float).copy()
        diagnostics["adaptation_actuation_gate"] = np.asarray(adaptation_actuation_gate, dtype=float).copy()
        diagnostics["adaptation_leakage_term"] = np.asarray(adaptation_leakage_term, dtype=float).copy()
        diagnostics["parameter_hat_internal"] = np.asarray(parameter_hat_control, dtype=float).copy()
        diagnostics["parameter_hat0_internal"] = np.asarray(self._parameter_hat0, dtype=float).copy()
        diagnostics["parameter_dot_internal"] = np.asarray(parameter_dot, dtype=float).copy()
        diagnostics["parameter_hat_next_internal"] = np.asarray(self._parameter_hat, dtype=float).copy()
        diagnostics["parameter_true_internal"] = np.asarray(self._parameter_true, dtype=float).copy()
        diagnostics["parameter_nominal_internal"] = np.asarray(self._parameter_nominal, dtype=float).copy()
        diagnostics["wheel_inertia_hat"] = np.array([float(parameter_hat_control[0])], dtype=float)
        diagnostics["wheel_inertia_hat_dot"] = np.array([float(parameter_dot[0])], dtype=float)
        diagnostics["wheel_inertia_true"] = np.array([float(self._parameter_true[0])], dtype=float)
        diagnostics["wheel_inertia_nominal"] = np.array([float(self._parameter_nominal[0])], dtype=float)
        diagnostics["longitudinal_gain_hat"] = np.array([float(parameter_hat_control[1])], dtype=float)
        diagnostics["longitudinal_gain_hat_dot"] = np.array([float(parameter_dot[1])], dtype=float)
        diagnostics["longitudinal_gain_true"] = np.array([float(self._parameter_true[1])], dtype=float)
        diagnostics["longitudinal_gain_nominal"] = np.array([float(self._parameter_nominal[1])], dtype=float)
        diagnostics["rolling_friction_hat"] = np.array([float(parameter_hat_control[2])], dtype=float)
        diagnostics["rolling_friction_hat_dot"] = np.array([float(parameter_dot[2])], dtype=float)
        diagnostics["rolling_friction_true"] = np.array([float(self._parameter_true[2])], dtype=float)
        diagnostics["rolling_friction_nominal"] = np.array([float(self._parameter_nominal[2])], dtype=float)
        diagnostics["parameter_physical_validity"] = np.array(
            [
                float(parameter_hat_control[0] > self._EPS),
                float(parameter_hat_control[1] >= 0.0),
                float(parameter_hat_control[2] >= 0.0),
            ],
            dtype=float,
        )
        if outer_mode != "posture_terminal_hold":
            diagnostics.update(contact_regressor_diagnostics)
            diagnostics["control_contact_regressor_mode_name"] = control_contact_mode_name
            diagnostics["control_contact_regressor_mode_code"] = control_contact_mode_code.copy()
        diagnostics.update(trim_diagnostics)
        diagnostics.update(hold_diagnostics)
        diagnostics["lyapunov_mode_name"] = lyapunov_mode

        if lyapunov_mode == "posture_lyapunov":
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
            u_cmd=np.asarray(
                epsilon_cmd if outer_mode != "posture_terminal_hold" else np.zeros(4, dtype=float),
                dtype=float,
            ).copy(),
            diagnostics=diagnostics,
        )


class _TrackingRegularizedTrojnackiController(_BaseAdaptiveBacksteppingTrojnackiController):
    """Tracking-oriented adaptive branch with conservative regularization."""

    controller_diagnostics_name = "adaptive_backstepping_trojnacki_tracking_variant"
    adaptation_mode_code_value = 1.0
    adaptation_policy_cls = TrackingRegularizedTrojnackiAdaptationPolicy

    @staticmethod
    def _adaptation_policy_name() -> str:
        return "tracking_regularized"


class _WheelDriveAdaptiveBacksteppingTrojnackiController(_BaseAdaptiveBacksteppingTrojnackiController):
    """Identification-oriented adaptive branch on the drive electrical layer.

    For the on-ground Trojnacki rover, the wheel-speed layer is strongly
    contaminated by contact/body load redistribution. The parameters that are
    cleanly visible from the strict-feedback wheel-drive subsystem are the
    electrical drive parameters entering Eq. (28):

        L_d * dI/dt = U - R_d I - k_e n_d omega

    Therefore the identification branch estimates the two raw drive
    parameters that appear linearly in the voltage-level backstepping step:

        theta = [R_d, k_e n_d]

    while the mechanical wheel inverse remains the nominal paper-faithful
    Trojnacki inverse. This keeps the controller fully adaptive backstepping,
    but moves parameter estimation to the part of the subsystem that is
    actually identifiable in the full on-ground plant.
    """

    controller_diagnostics_name = "adaptive_backstepping_trojnacki_wheel_drive_variant"
    adaptation_mode_code_value = 2.0
    adaptation_policy_cls = IdentificationOrientedTrojnackiAdaptationPolicy

    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        BacksteppingTrojnackiController.__init__(self, model, gains)
        # This branch changes the adaptive coordinates completely: instead of
        # mechanical wheel parameters it estimates the electrical pair
        # `[R_d, k_e n_d]` entering Eq. (28) linearly.
        self.adaptive_surface_deadzone = max(float(self.gains.get("adaptive_surface_deadzone", 0.0)), 0.0)
        self._parameter_labels = ("R_d", "k_e n_d")
        self._parameter_plot_labels = ("R_d hat [ohm]", "k_e n_d hat [V s/rad]")
        self._identification_voltage_headroom = float(
            np.clip(self.gains.get("identification_voltage_headroom", 0.92), 0.5, 1.0)
        )
        self._identification_current_gain_pc1_scale = float(
            np.clip(self.gains.get("identification_current_gain_pc1_scale", 0.70), 0.1, 2.0)
        )
        self._identification_current_gain_pc2_scale = float(
            np.clip(self.gains.get("identification_current_gain_pc2_scale", 0.90), 0.1, 2.0)
        )
        self._identification_wheel_surface_pc1_scale = float(
            np.clip(self.gains.get("identification_wheel_surface_pc1_scale", 0.55), 0.0, 1.0)
        )
        self._identification_wheel_surface_pc1_direct_scale = float(
            np.clip(self.gains.get("identification_wheel_surface_pc1_direct_scale", 0.05), 0.0, 0.25)
        )
        self._identification_wheel_surface_pc2_scale = float(
            np.clip(self.gains.get("identification_wheel_surface_pc2_scale", 0.85), 0.0, 1.0)
        )
        secondary_channel_scale_default = float(
            np.clip(self.gains.get("identification_secondary_channel_scale", 0.20), 0.0, 1.0)
        )
        self._identification_secondary_channel_scale_pc1 = float(
            np.clip(
                self.gains.get("identification_secondary_channel_scale_pc1", secondary_channel_scale_default),
                0.0,
                1.0,
            )
        )
        self._identification_secondary_channel_scale_pc2 = float(
            np.clip(
                self.gains.get("identification_secondary_channel_scale_pc2", secondary_channel_scale_default),
                0.0,
                1.0,
            )
        )
        self._identification_wheel_integral_pc1_scale = float(
            np.clip(self.gains.get("identification_wheel_integral_pc1_scale", 0.12), 0.0, 1.0)
        )
        self._identification_wheel_integral_pc2_scale = float(
            np.clip(self.gains.get("identification_wheel_integral_pc2_scale", 0.20), 0.0, 1.0)
        )
        self._identification_wheel_integral_limit = float(
            max(self.gains.get("identification_wheel_integral_limit", 10.0), 0.0)
        )
        self._prev_identification_current: np.ndarray | None = None
        self._prev_identification_wheel_omega: np.ndarray | None = None
        self._prev_identification_voltage: np.ndarray | None = None
        self._wheel_bench_error_integral = np.zeros(4, dtype=float)

        drive = self.model.plant.drive
        staged_seed_drive_resistance = self.gains.get("staged_seed_drive_resistance_absolute", None)
        staged_seed_back_emf_gain = self.gains.get("staged_seed_back_emf_gain_absolute", None)
        self._parameter_true = np.array(
            [
                float(drive.R_d),
                float(drive.k_e * drive.n_d),
            ],
            dtype=float,
        )
        nominal_drive_resistance = (
            float(staged_seed_drive_resistance)
            if staged_seed_drive_resistance is not None
            else float(
                self.gains.get(
                    "nominal_model_drive_resistance_scale",
                    self.gains.get("adaptive_init_drive_resistance_scale", 1.0),
                )
            )
            * self._parameter_true[0]
        )
        nominal_back_emf_gain = (
            float(staged_seed_back_emf_gain)
            if staged_seed_back_emf_gain is not None
            else float(
                self.gains.get(
                    "nominal_model_back_emf_gain_scale",
                    self.gains.get("adaptive_init_back_emf_gain_scale", 1.0),
                )
            )
            * self._parameter_true[1]
        )
        self._parameter_nominal = np.array(
            [
                nominal_drive_resistance,
                nominal_back_emf_gain,
            ],
            dtype=float,
        )
        self._parameter_hat0 = np.array(
            [
                (
                    float(staged_seed_drive_resistance)
                    if staged_seed_drive_resistance is not None
                    else float(self.gains.get("adaptive_init_drive_resistance_scale", 1.0)) * self._parameter_nominal[0]
                ),
                (
                    float(staged_seed_back_emf_gain)
                    if staged_seed_back_emf_gain is not None
                    else float(self.gains.get("adaptive_init_back_emf_gain_scale", 1.0)) * self._parameter_nominal[1]
                ),
            ],
            dtype=float,
        )
        self.gamma_drive_resistance = max(
            float(self.gains.get("gamma_drive_resistance", self.gains.get("gamma_wheel_inertia", 0.1))),
            0.0,
        )
        self.gamma_back_emf_gain = max(
            float(self.gains.get("gamma_back_emf_gain", self.gains.get("gamma_rolling_friction", 0.1))),
            0.0,
        )
        self._drive_resistance_bounds = (
            max(
                float(
                    self.gains.get(
                        "adaptive_drive_resistance_min_scale",
                        self.gains.get("adaptive_wheel_inertia_min_scale", 0.5),
                    )
                )
                * self._parameter_nominal[0],
                self._EPS,
            ),
            max(
                float(
                    self.gains.get(
                        "adaptive_drive_resistance_max_scale",
                        self.gains.get("adaptive_wheel_inertia_max_scale", 2.0),
                    )
                )
                * self._parameter_nominal[0],
                self._EPS,
            ),
        )
        self._back_emf_gain_bounds = (
            max(
                float(
                    self.gains.get(
                        "adaptive_back_emf_gain_min_scale",
                        self.gains.get("adaptive_rolling_friction_min_scale", 0.5),
                    )
                )
                * self._parameter_nominal[1],
                self._EPS,
            ),
            max(
                float(
                    self.gains.get(
                        "adaptive_back_emf_gain_max_scale",
                        self.gains.get("adaptive_rolling_friction_max_scale", 2.0),
                    )
                )
                * self._parameter_nominal[1],
                self._EPS,
            ),
        )
        self._parameter_hat, _projection = self._project_parameter_hat(self._parameter_hat0)

    @staticmethod
    def _adaptation_policy_name() -> str:
        return "electrical_current_layer"

    @staticmethod
    def _contact_regressor_mode_name() -> str:
        return "runtime_true"

    @staticmethod
    def _contact_regressor_mode_code() -> float:
        return 0.0

    def _uses_internal_contact_estimator(self) -> bool:
        return False

    def _use_internal_contact_estimator_for_control(self) -> bool:
        return False

    def reset(self) -> None:
        BacksteppingTrojnackiController.reset(self)
        self._parameter_hat = self._parameter_hat0.copy()
        self._prev_identification_current = None
        self._prev_identification_wheel_omega = None
        self._prev_identification_voltage = None
        self._wheel_bench_error_integral = np.zeros(4, dtype=float)

    @staticmethod
    def _identification_channel_mask_and_code(reference) -> tuple[np.ndarray, float]:
        del reference
        return np.array([1.0, 1.0], dtype=float), 0.0

    def _identification_channel_mask_and_code_weighted(self, reference) -> tuple[np.ndarray, float]:
        """Return weighted channel priorities for staged excitation campaigns."""
        group = str(reference.path_data.get("excitation_group", "")).strip().lower()
        if group == "pc1":
            return np.array([1.0, float(self._identification_secondary_channel_scale_pc1)], dtype=float), 1.0
        if group == "pc2":
            return np.array([float(self._identification_secondary_channel_scale_pc2), 1.0], dtype=float), 2.0
        return np.array([1.0, 1.0], dtype=float), 0.0

    @staticmethod
    def _path_vector(path_data: dict[str, Any], key: str) -> np.ndarray | None:
        if key not in path_data:
            return None
        return np.asarray(path_data[key], dtype=float).reshape(4)

    def _direct_bench_current_reference(
        self,
        reference,
        *,
        excitation_group: str,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Read a direct current reference when the scenario explicitly provides it."""
        if str(excitation_group).strip().lower() != "pc1":
            return None
        if str(reference.path_data.get("bench_command_mode", "")).strip().lower() != "current":
            return None
        current_ref = self._path_vector(reference.path_data, "wheel_bench_current_reference")
        current_ref_dot = self._path_vector(reference.path_data, "wheel_bench_current_reference_dot")
        if current_ref is None or current_ref_dot is None:
            return None
        return current_ref, current_ref_dot

    def _project_parameter_hat(self, parameter_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project the electrical estimate into admissible positive bounds."""
        projected = np.asarray(parameter_hat, dtype=float).reshape(2).copy()
        projection_active = np.zeros(2, dtype=float)

        resistance_min, resistance_max = self._drive_resistance_bounds
        if projected[0] < resistance_min:
            projected[0] = resistance_min
            projection_active[0] = 1.0
        elif projected[0] > resistance_max:
            projected[0] = resistance_max
            projection_active[0] = 1.0

        back_emf_min, back_emf_max = self._back_emf_gain_bounds
        if projected[1] < back_emf_min:
            projected[1] = back_emf_min
            projection_active[1] = 1.0
        elif projected[1] > back_emf_max:
            projected[1] = back_emf_max
            projection_active[1] = 1.0

        return projected, projection_active

    def _identified_current_backstepping_voltage(
        self,
        troj_state,
        *,
        current_reference: np.ndarray,
        current_reference_dot: np.ndarray,
        wheel_speed_surface: np.ndarray,
        outer_mode: str,
        drive_resistance_hat: float,
        back_emf_gain_hat: float,
        excitation_group: str,
        direct_current_mode: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Current-layer backstepping using the estimated electrical parameters."""
        current_reference = np.asarray(current_reference, dtype=float).reshape(4)
        current_reference_dot = np.asarray(current_reference_dot, dtype=float).reshape(4)
        wheel_speed_surface = np.asarray(wheel_speed_surface, dtype=float).reshape(4)
        excitation_group_normalized = str(excitation_group).strip().lower()

        current_error = current_reference - np.asarray(troj_state.current, dtype=float).reshape(4)
        wheel_inertia = max(float(self.model.plant.wheel.I_Wy), 1.0e-9)
        torque_gain = float(self.model.plant.drive.eta_d) * float(self.model.plant.drive.n_d) * float(self.model.plant.drive.k_m)
        actuation_gain = torque_gain / wheel_inertia
        k_bs_current = float(self.k_bs_current) * self._mode_scaled_gain(
            outer_mode,
            posture_scale=float(self.k_bs_current_posture_scale),
            trajectory_scale=float(self.k_bs_current_trajectory_scale),
            path_scale=float(self.k_bs_current_path_scale),
        )
        if excitation_group_normalized == "pc1":
            current_gain_scale = self._identification_current_gain_pc1_scale
            wheel_surface_scale = self._identification_wheel_surface_pc1_scale
        elif excitation_group_normalized == "pc2":
            current_gain_scale = self._identification_current_gain_pc2_scale
            wheel_surface_scale = self._identification_wheel_surface_pc2_scale
        else:
            current_gain_scale = 1.0
            wheel_surface_scale = 1.0
        if direct_current_mode:
            wheel_surface_scale = min(wheel_surface_scale, self._identification_wheel_surface_pc1_direct_scale)

        current_rate_cmd = current_reference_dot + (
            current_gain_scale * k_bs_current * current_error
            + wheel_surface_scale * float(self.p_bs_wheel) * actuation_gain * wheel_speed_surface
        ) / max(float(self.p_bs_current), 1.0e-9)
        current_state = np.asarray(troj_state.current, dtype=float).reshape(4)
        wheel_omega = np.asarray(troj_state.wheel_omega, dtype=float).reshape(4)
        voltage_headroom = self._identification_voltage_headroom * float(self.max_voltage)
        voltage_offset = float(drive_resistance_hat) * current_state + float(back_emf_gain_hat) * wheel_omega
        current_rate_min = (-voltage_headroom - voltage_offset) / max(float(self.model.plant.drive.L_d), self._EPS)
        current_rate_max = (voltage_headroom - voltage_offset) / max(float(self.model.plant.drive.L_d), self._EPS)
        current_rate_cmd = np.clip(current_rate_cmd, current_rate_min, current_rate_max)
        voltage_cmd_raw = (
            float(self.model.plant.drive.L_d) * current_rate_cmd
            + voltage_offset
        )
        voltage_cmd = np.clip(np.asarray(voltage_cmd_raw, dtype=float), -self.max_voltage, self.max_voltage)
        return current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd

    def _bench_speed_current_reference(
        self,
        troj_state,
        *,
        wheel_omega_ref: np.ndarray,
        wheel_alpha_ref: np.ndarray,
        excitation_group: str,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct a bench current reference from wheel-speed tracking error."""
        wheel_omega_ref = np.asarray(wheel_omega_ref, dtype=float).reshape(4)
        wheel_alpha_ref = np.asarray(wheel_alpha_ref, dtype=float).reshape(4)
        wheel_speed_error = wheel_omega_ref - np.asarray(troj_state.wheel_omega, dtype=float).reshape(4)
        excitation_group_normalized = str(excitation_group).strip().lower()

        k_bs_wheel = float(self.k_bs_wheel) * self._mode_scaled_gain(
            "trajectory_generic",
            posture_scale=float(self.k_bs_wheel_posture_scale),
            trajectory_scale=float(self.k_bs_wheel_trajectory_scale),
            path_scale=float(self.k_bs_wheel_path_scale),
        )
        if excitation_group_normalized == "pc2":
            k_bs_wheel *= max(self._identification_wheel_surface_pc2_scale, 0.0)
            k_bs_wheel_integral = float(self.k_bs_wheel) * self._identification_wheel_integral_pc2_scale
        elif excitation_group_normalized == "pc1":
            k_bs_wheel *= max(self._identification_wheel_surface_pc1_scale, 0.0)
            k_bs_wheel_integral = float(self.k_bs_wheel) * self._identification_wheel_integral_pc1_scale
        else:
            k_bs_wheel_integral = 0.0

        self._wheel_bench_error_integral = np.clip(
            self._wheel_bench_error_integral + float(dt) * wheel_speed_error,
            -self._identification_wheel_integral_limit,
            self._identification_wheel_integral_limit,
        )

        actuation_gain = (
            float(self.model.plant.drive.eta_d)
            * float(self.model.plant.drive.n_d)
            * float(self.model.plant.drive.k_m)
            / max(float(self.model.plant.wheel.I_Wy), self._EPS)
        )
        current_reference = (
            wheel_alpha_ref
            + k_bs_wheel * wheel_speed_error
            + k_bs_wheel_integral * self._wheel_bench_error_integral
        ) / max(actuation_gain, self._EPS)
        return current_reference, wheel_speed_error

    def _identified_bench_speed_voltage(
        self,
        troj_state,
        *,
        current_reference: np.ndarray,
        current_reference_dot: np.ndarray,
        wheel_speed_error: np.ndarray,
        outer_mode: str,
        drive_resistance_hat: float,
        back_emf_gain_hat: float,
        excitation_group: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        current_reference = np.asarray(current_reference, dtype=float).reshape(4)
        current_reference_dot = np.asarray(current_reference_dot, dtype=float).reshape(4)
        wheel_speed_error = np.asarray(wheel_speed_error, dtype=float).reshape(4)
        excitation_group_normalized = str(excitation_group).strip().lower()

        current_error = current_reference - np.asarray(troj_state.current, dtype=float).reshape(4)
        actuation_gain = (
            float(self.model.plant.drive.eta_d)
            * float(self.model.plant.drive.n_d)
            * float(self.model.plant.drive.k_m)
            / max(float(self.model.plant.wheel.I_Wy), self._EPS)
        )
        k_bs_current = float(self.k_bs_current) * self._mode_scaled_gain(
            outer_mode,
            posture_scale=float(self.k_bs_current_posture_scale),
            trajectory_scale=float(self.k_bs_current_trajectory_scale),
            path_scale=float(self.k_bs_current_path_scale),
        )
        if excitation_group_normalized == "pc2":
            current_gain_scale = self._identification_current_gain_pc2_scale
        elif excitation_group_normalized == "pc1":
            current_gain_scale = self._identification_current_gain_pc1_scale
        else:
            current_gain_scale = 1.0

        # For the wheel-bench identification cases we keep the wheel-speed
        # correction inside the current reference itself and avoid the direct
        # `a * z1` injection into `di/dt`. On this unloaded bench the motor
        # gain is very large, so the exact term is numerically too aggressive
        # and drives the electrical loop into rail-to-rail oscillations.
        current_rate_cmd = current_reference_dot + (
            current_gain_scale * k_bs_current * current_error
        ) / max(float(self.p_bs_current), self._EPS)
        current_state = np.asarray(troj_state.current, dtype=float).reshape(4)
        wheel_omega = np.asarray(troj_state.wheel_omega, dtype=float).reshape(4)
        voltage_headroom = self._identification_voltage_headroom * float(self.max_voltage)
        voltage_offset = float(drive_resistance_hat) * current_state + float(back_emf_gain_hat) * wheel_omega
        current_rate_min = (-voltage_headroom - voltage_offset) / max(float(self.model.plant.drive.L_d), self._EPS)
        current_rate_max = (voltage_headroom - voltage_offset) / max(float(self.model.plant.drive.L_d), self._EPS)
        current_rate_cmd = np.clip(current_rate_cmd, current_rate_min, current_rate_max)
        voltage_cmd_raw = float(self.model.plant.drive.L_d) * current_rate_cmd + voltage_offset
        voltage_cmd = np.clip(np.asarray(voltage_cmd_raw, dtype=float), -self.max_voltage, self.max_voltage)
        return current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd

    def _electrical_identification_regression(
        self,
        troj_state,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the regression `U - L di/dt = [I, omega] theta` in discrete time."""
        if (
            self._prev_identification_current is None
            or self._prev_identification_wheel_omega is None
            or self._prev_identification_voltage is None
        ):
            return np.zeros((4, 2), dtype=float), np.zeros(4, dtype=float)
        dt = max(float(dt), self._EPS)
        current_now = np.asarray(troj_state.current, dtype=float).reshape(4)
        current_prev = np.asarray(self._prev_identification_current, dtype=float).reshape(4)
        omega_prev = np.asarray(self._prev_identification_wheel_omega, dtype=float).reshape(4)
        voltage_prev = np.asarray(self._prev_identification_voltage, dtype=float).reshape(4)
        current_dot_measured = (current_now - current_prev) / dt
        regressor = np.column_stack([current_prev, omega_prev])
        residual = voltage_prev - float(self.model.plant.drive.L_d) * current_dot_measured - regressor @ self._parameter_hat
        return regressor, residual

    def _update_electrical_parameters(
        self,
        *,
        regression_regressor: np.ndarray,
        regression_residual: np.ndarray,
        dt: float,
        actuation_gate: float,
        channel_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run one identification update on the electrical parameter pair."""
        dt = max(float(dt), self._EPS)
        regressor = np.asarray(regression_regressor, dtype=float).reshape(4, 2)
        residual = np.asarray(regression_residual, dtype=float).reshape(4)
        channel_mask = np.asarray(channel_mask, dtype=float).reshape(2)
        channel_normalizer = 1.0 + np.sum(regressor * regressor, axis=0)
        drive = channel_mask * (float(actuation_gate) * ((regressor.T @ residual) / channel_normalizer))
        parameter_dot = np.array(
            [
                self.gamma_drive_resistance * drive[0],
                self.gamma_back_emf_gain * drive[1],
            ],
            dtype=float,
        )
        parameter_candidate = self._parameter_hat + dt * parameter_dot
        parameter_hat_next, projection_active = self._project_parameter_hat(parameter_candidate)
        self._parameter_hat = parameter_hat_next.copy()
        return (
            drive.copy(),
            parameter_dot.copy(),
            channel_normalizer.copy(),
            projection_active.copy(),
            np.full(2, float(actuation_gate), dtype=float),
        )

    def update(
        self,
        state: np.ndarray,
        reference,
        dt: float,
        t: float,
    ) -> TrojnackiControlStep:
        del t
        dt = max(float(dt), 1.0e-6)
        troj_state = self._state_from_input(state)
        troj_ref = self._require_reference(reference)

        # Same geometric/posture outer-loop as the standard Trojnacki branch.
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
        adaptation_regressor = np.zeros((4, 2), dtype=float)
        adaptation_surface = np.zeros(4, dtype=float)
        adaptation_drive = np.zeros(2, dtype=float)
        parameter_dot = np.zeros(2, dtype=float)
        adaptation_normalizer = np.ones(2, dtype=float)
        parameter_projection_active = np.zeros(2, dtype=float)
        adaptation_gate_scale = np.zeros(2, dtype=float)
        adaptation_actuation_gate = np.zeros(1, dtype=float)
        adaptation_channel_mask = np.ones(2, dtype=float)
        adaptation_channel_code = np.zeros(1, dtype=float)
        parameter_hat_control = self._parameter_hat.copy()
        identification_reference_mode_name = "wheel_speed_bench"
        identification_reference_mode_code = np.array([0.0], dtype=float)

        if outer_mode == "posture_terminal_hold":
            # In terminal hold the adaptive identification layer is effectively
            # inactive and the controller falls back to the safe hold logic.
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
            epsilon_cmd, wheel_speed_surface, wheel_coupling = self._wheel_speed_backstepping_virtual_control(
                troj_state,
                wheel_omega_ref=wheel_omega_ref,
                wheel_alpha_ref=wheel_alpha_ref,
                lyapunov_gradient_body=lyapunov_gradient,
                outer_mode=outer_mode,
            )
            F_Aix = np.asarray(runtime_signals["F_Aix"], dtype=float)
            F_Aiz = np.asarray(runtime_signals["F_Aiz"], dtype=float)
            torque_cmd_raw = self._regularized_inverse_wheel_dynamics(
                epsilon_i=epsilon_cmd,
                F_Aix=F_Aix,
                F_Aiz=F_Aiz,
                omega_i=troj_state.wheel_omega,
            )
            torque_cmd = np.clip(np.asarray(torque_cmd_raw, dtype=float), -self.max_torque, self.max_torque)
            adaptation_channel_mask, channel_code = self._identification_channel_mask_and_code_weighted(troj_ref)
            adaptation_channel_code = np.array([channel_code], dtype=float)
            excitation_group = str(troj_ref.path_data.get("excitation_group", "")).strip().lower()
            wheel_bench_identification = bool(
                str(troj_ref.reference_mode).strip().lower() == "wheel"
                and str(troj_ref.path_data.get("task_kind", "")).strip().lower() == "identification_excitation"
            )
            parameter_hat_control = self._parameter_hat.copy()

            if wheel_bench_identification:
                # Dedicated identification scenarios can inject current
                # directly or synthesize it from wheel-speed tracking.
                direct_bench_current_reference = self._direct_bench_current_reference(
                    troj_ref,
                    excitation_group=excitation_group,
                )
                if direct_bench_current_reference is not None:
                    identification_reference_mode_name = "direct_current_bench"
                    identification_reference_mode_code = np.array([1.0], dtype=float)
                    wheel_speed_error = np.asarray(wheel_omega_ref, dtype=float).reshape(4) - np.asarray(
                        troj_state.wheel_omega,
                        dtype=float,
                    ).reshape(4)
                    self._wheel_bench_error_integral = np.clip(
                        self._wheel_bench_error_integral + float(dt) * wheel_speed_error,
                        -self._identification_wheel_integral_limit,
                        self._identification_wheel_integral_limit,
                    )
                    actuation_gain = (
                        float(self.model.plant.drive.eta_d)
                        * float(self.model.plant.drive.n_d)
                        * float(self.model.plant.drive.k_m)
                        / max(float(self.model.plant.wheel.I_Wy), self._EPS)
                    )
                    k_bs_wheel = float(self.k_bs_wheel) * self._mode_scaled_gain(
                        outer_mode,
                        posture_scale=float(self.k_bs_wheel_posture_scale),
                        trajectory_scale=float(self.k_bs_wheel_trajectory_scale),
                        path_scale=float(self.k_bs_wheel_path_scale),
                    )
                    k_bs_wheel_integral = float(self.k_bs_wheel) * self._identification_wheel_integral_pc1_scale
                    current_cmd_raw = np.asarray(direct_bench_current_reference[0], dtype=float).reshape(4) + (
                        self._identification_wheel_surface_pc1_direct_scale * k_bs_wheel * wheel_speed_error
                        + k_bs_wheel_integral * self._wheel_bench_error_integral
                    ) / max(actuation_gain, self._EPS)
                    current_cmd = current_cmd_raw.copy()
                    current_ref_dot = self._discrete_current_reference_derivative(current_cmd, dt)
                    torque_cmd_raw = self.model.plant.drive.eq_28_wheel_torque(current_cmd_raw)
                    torque_cmd = np.clip(np.asarray(torque_cmd_raw, dtype=float), -self.max_torque, self.max_torque)
                    current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd = self._identified_current_backstepping_voltage(
                        troj_state,
                        current_reference=current_cmd,
                        current_reference_dot=current_ref_dot,
                        wheel_speed_surface=wheel_speed_surface,
                        outer_mode=outer_mode,
                        drive_resistance_hat=float(parameter_hat_control[0]),
                        back_emf_gain_hat=float(parameter_hat_control[1]),
                        excitation_group=excitation_group,
                        direct_current_mode=True,
                    )
                else:
                    identification_reference_mode_name = "bench_speed_backstepping"
                    identification_reference_mode_code = np.array([2.0], dtype=float)
                    current_cmd_raw, wheel_speed_surface = self._bench_speed_current_reference(
                        troj_state,
                        wheel_omega_ref=wheel_omega_ref,
                        wheel_alpha_ref=wheel_alpha_ref,
                        excitation_group=excitation_group,
                        dt=dt,
                    )
                    current_cmd = current_cmd_raw.copy()
                    current_ref_dot = self._discrete_current_reference_derivative(current_cmd, dt)
                    torque_cmd_raw = self.model.plant.drive.eq_28_wheel_torque(current_cmd_raw)
                    torque_cmd = np.clip(np.asarray(torque_cmd_raw, dtype=float), -self.max_torque, self.max_torque)
                    current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd = self._identified_bench_speed_voltage(
                        troj_state,
                        current_reference=current_cmd,
                        current_reference_dot=current_ref_dot,
                        wheel_speed_error=wheel_speed_surface,
                        outer_mode=outer_mode,
                        drive_resistance_hat=float(parameter_hat_control[0]),
                        back_emf_gain_hat=float(parameter_hat_control[1]),
                        excitation_group=excitation_group,
                    )
            else:
                # On ordinary tasks we keep the usual mechanical inversion, but
                # close the current loop with the estimated electrical pair.
                identification_reference_mode_name = "nominal_tracking_current_backstepping"
                identification_reference_mode_code = np.array([3.0], dtype=float)
                current_cmd_raw = self.model.plant.drive.eq_29_inverse_current(torque_cmd_raw)
                current_cmd = self.model.plant.drive.eq_29_inverse_current(torque_cmd)
                current_ref_dot = self._discrete_current_reference_derivative(current_cmd, dt)
                current_error, current_rate_cmd, voltage_cmd_raw, voltage_cmd = self._identified_current_backstepping_voltage(
                    troj_state,
                    current_reference=current_cmd,
                    current_reference_dot=current_ref_dot,
                    wheel_speed_surface=wheel_speed_surface,
                    outer_mode=outer_mode,
                    drive_resistance_hat=float(parameter_hat_control[0]),
                    back_emf_gain_hat=float(parameter_hat_control[1]),
                    excitation_group="",
                    direct_current_mode=False,
                )

            adaptation_regressor, adaptation_surface = self._electrical_identification_regression(troj_state, dt)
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
            _body_dynamic_cmd, body_dynamic_cmd = self.model.wheel_to_body_reference(
                wheel_omega_ref,
                epsilon_cmd,
            )
            backstepping_surface = wheel_speed_surface.copy()
            voltage_saturated = bool(np.max(np.abs(voltage_cmd_raw)) > float(self.max_voltage) + 1.0e-9)
            # Freeze identification under saturation so the regression does not
            # adapt to a clipped actuator instead of the intended command.
            actuation_gate = 0.0 if voltage_saturated else 1.0
            adaptation_actuation_gate = np.array([actuation_gate], dtype=float)
            (
                adaptation_drive,
                parameter_dot,
                adaptation_normalizer,
                parameter_projection_active,
                adaptation_gate_scale,
            ) = self._update_electrical_parameters(
                regression_regressor=adaptation_regressor,
                regression_residual=adaptation_surface,
                dt=dt,
                actuation_gate=actuation_gate,
                channel_mask=adaptation_channel_mask,
            )

        tracking_reference = self._tracking_reference_signals(troj_state, troj_ref, outer_mode)
        # Diagnostics are intentionally rich here because this controller is
        # used both for control and staged identification campaigns.
        diagnostics = self._common_step_diagnostics(
            controller_name=self.controller_diagnostics_name,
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
        diagnostics["backstepping_surface"] = (
            np.asarray(backstepping_surface, dtype=float).copy()
            if outer_mode != "posture_terminal_hold"
            else np.zeros(4, dtype=float)
        )
        diagnostics["body_dynamic_cmd"] = np.asarray(
            body_dynamic_cmd if outer_mode != "posture_terminal_hold" else np.zeros(2, dtype=float),
            dtype=float,
        ).copy()
        diagnostics["lyapunov_mode_code"] = np.array([self._lyapunov_mode_code(lyapunov_mode)], dtype=float)
        diagnostics["adaptation_mode_code"] = np.array([self._adaptation_mode_code()], dtype=float)
        diagnostics["adaptation_policy_name"] = self._adaptation_policy_name()
        diagnostics["adaptation_channel_mask"] = np.asarray(adaptation_channel_mask, dtype=float).copy()
        diagnostics["adaptation_channel_code"] = np.asarray(adaptation_channel_code, dtype=float).copy()
        diagnostics["identification_reference_mode_name"] = identification_reference_mode_name
        diagnostics["identification_reference_mode_code"] = np.asarray(
            identification_reference_mode_code,
            dtype=float,
        ).copy()
        diagnostics["u_cmd"] = np.asarray(
            epsilon_cmd if outer_mode != "posture_terminal_hold" else np.zeros(4, dtype=float),
            dtype=float,
        ).copy()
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
        diagnostics["adaptation_surface"] = np.asarray(adaptation_surface, dtype=float).copy()
        diagnostics["adaptation_regressor"] = np.asarray(adaptation_regressor, dtype=float).copy()
        diagnostics["control_regressor"] = np.asarray(adaptation_regressor, dtype=float).copy()
        diagnostics["adaptation_channel_drive"] = np.asarray(adaptation_drive, dtype=float).copy()
        diagnostics["adaptation_normalizer"] = np.asarray(adaptation_normalizer, dtype=float).copy()
        diagnostics["parameter_projection_active"] = np.asarray(parameter_projection_active, dtype=float).copy()
        diagnostics["adaptation_gate_scale"] = np.asarray(adaptation_gate_scale, dtype=float).copy()
        diagnostics["adaptation_actuation_gate"] = np.asarray(adaptation_actuation_gate, dtype=float).copy()
        diagnostics["parameter_hat_internal"] = np.asarray(parameter_hat_control, dtype=float).copy()
        diagnostics["parameter_hat0_internal"] = np.asarray(self._parameter_hat0, dtype=float).copy()
        diagnostics["parameter_dot_internal"] = np.asarray(parameter_dot, dtype=float).copy()
        diagnostics["parameter_hat_next_internal"] = np.asarray(self._parameter_hat, dtype=float).copy()
        diagnostics["parameter_true_internal"] = np.asarray(self._parameter_true, dtype=float).copy()
        diagnostics["parameter_nominal_internal"] = np.asarray(self._parameter_nominal, dtype=float).copy()
        diagnostics["adaptive_parameter_labels"] = list(self._parameter_labels)
        diagnostics["adaptive_parameter_plot_labels"] = list(self._parameter_plot_labels)
        diagnostics["drive_resistance_hat"] = np.array([float(parameter_hat_control[0])], dtype=float)
        diagnostics["drive_resistance_hat_dot"] = np.array([float(parameter_dot[0])], dtype=float)
        diagnostics["drive_resistance_true"] = np.array([float(self._parameter_true[0])], dtype=float)
        diagnostics["drive_resistance_nominal"] = np.array([float(self._parameter_nominal[0])], dtype=float)
        diagnostics["back_emf_gain_hat"] = np.array([float(parameter_hat_control[1])], dtype=float)
        diagnostics["back_emf_gain_hat_dot"] = np.array([float(parameter_dot[1])], dtype=float)
        diagnostics["back_emf_gain_true"] = np.array([float(self._parameter_true[1])], dtype=float)
        diagnostics["back_emf_gain_nominal"] = np.array([float(self._parameter_nominal[1])], dtype=float)
        diagnostics["parameter_physical_validity"] = np.array(
            [
                float(parameter_hat_control[0] > self._EPS),
                float(parameter_hat_control[1] > self._EPS),
            ],
            dtype=float,
        )
        diagnostics["contact_regressor_mode_name"] = self._contact_regressor_mode_name()
        diagnostics["contact_regressor_mode_code"] = np.array([self._contact_regressor_mode_code()], dtype=float)
        diagnostics["control_contact_regressor_mode_name"] = self._contact_regressor_mode_name()
        diagnostics["control_contact_regressor_mode_code"] = np.array([self._contact_regressor_mode_code()], dtype=float)
        diagnostics["wheel_bench_mode_active"] = np.array(
            [
                1.0
                if (
                    str(troj_ref.reference_mode).strip().lower() == "wheel"
                    and str(troj_ref.path_data.get("task_kind", "")).strip().lower() == "identification_excitation"
                )
                else 0.0
            ],
            dtype=float,
        )
        diagnostics.update(trim_diagnostics)
        diagnostics.update(hold_diagnostics)
        diagnostics["lyapunov_mode_name"] = lyapunov_mode

        if lyapunov_mode == "posture_lyapunov":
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
            diagnostics["path_tracking_reference_pose"] = np.asarray(
                design_data["path_tracking_reference"]["pose"],
                dtype=float,
            ).copy()
            diagnostics["path_tracking_reference_body"] = np.asarray(
                design_data["path_tracking_reference"]["body"],
                dtype=float,
            ).copy()

        self._prev_identification_current = np.asarray(troj_state.current, dtype=float).reshape(4).copy()
        self._prev_identification_wheel_omega = np.asarray(troj_state.wheel_omega, dtype=float).reshape(4).copy()
        self._prev_identification_voltage = np.asarray(voltage_cmd, dtype=float).reshape(4).copy()

        return TrojnackiControlStep(
            voltage=np.asarray(voltage_cmd, dtype=float).copy(),
            wheel_theta_ref=np.asarray(theta_ref, dtype=float).copy(),
            wheel_omega_ref=np.asarray(wheel_omega_ref, dtype=float).copy(),
            wheel_alpha_ref=np.asarray(wheel_alpha_ref, dtype=float).copy(),
            torque_cmd=np.asarray(torque_cmd, dtype=float).copy(),
            current_cmd=np.asarray(current_cmd, dtype=float).copy(),
            body_reference=np.asarray(body_cmd, dtype=float).copy(),
            body_reference_dot=np.asarray(body_cmd_dot, dtype=float).copy(),
            u_cmd=np.asarray(
                epsilon_cmd if outer_mode != "posture_terminal_hold" else np.zeros(4, dtype=float),
                dtype=float,
            ).copy(),
            diagnostics=diagnostics,
        )


class AdaptiveBacksteppingTrojnackiController(_WheelDriveAdaptiveBacksteppingTrojnackiController):
    """Canonical unified adaptive backstepping branch on the wheel-drive layer.

    This is the main adaptive Trojnacki controller to use on posture,
    trajectory/path tasks, and on dedicated excitation scenarios. The same
    adaptive parameter vector `[R_d, k_e n_d]` is therefore carried across the
    ordinary control problems and the wheel-bench identification cases.
    """

    controller_diagnostics_name = "adaptive_backstepping_trojnacki"


__all__ = [
    "AdaptiveBacksteppingTrojnackiController",
]
