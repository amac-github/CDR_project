# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Adaptive backstepping controllers for the reduced Caracciolo torque model.

This file extends the non-adaptive backstepping design with online estimation
of a reduced parameter vector that stays linear in the control regressor.
The implementation keeps two parallel views of the same quantities:

- internal adaptive coordinates `pi = [m, J_c, k_mu, k_fr]`
- physically readable diagnostics such as `terrain_mu = k_mu / m`

The controllers below all share the same plant-facing structure:

1. an outer-loop geometric / posture design produces a body reference
2. the reduced backstepping law turns that reference into a desired
   pseudovelocity dynamics
3. the adaptive regressor converts the reduced command into constrained
   wheel torques
4. an adaptation policy updates the parameter estimate online
"""

from typing import Any

import numpy as np

from scout_controllers.controllers.caracciolo_adaptation_policies import (
    BaseCaraccioloAdaptationPolicy,
    IdentificationOrientedCaraccioloAdaptationPolicy,
    TrackingRegularizedCaraccioloAdaptationPolicy,
)
from scout_controllers.controllers.backstepping_caracciolo import BacksteppingCaraccioloController
from scout_controllers.common_math import normalize_angle
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.outputs import lookahead_output, lookahead_velocity
from scout_model_caracciolo.reference_manager import CaraccioloReferenceSample
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    constrained_dynamics_components,
    constrained_extended_regressor,
    reduced_dynamics,
    reduced_extended_parameter_vector,
    reduced_inertial_parameter_vector,
)
from scout_model_caracciolo.state import CaraccioloReducedState


class _BaseAdaptiveBacksteppingCaraccioloController(BacksteppingCaraccioloController):
    """Adaptive backstepping on the reduced constrained Caracciolo dynamics.

    The adaptive inner loop uses a regressor linear in the internal parameter
    vector

        [m, J_c, k_mu, k_fr]

    where `J_c = m + I_z / d0^2`, `k_mu = m * terrain_mu`, and
    `k_fr = m * terrain_f_r`.

    Diagnostics are exposed in physically readable coordinates
    `[m, J_c, terrain_mu, terrain_f_r]`.

    The adaptive law follows the reduced Caracciolo regressor form

        tau_c = Y(x, nu_r_dot) pi_hat + K s - g(e)^T V_e
        pi_hat_dot = Gamma Y(x, nu_r_dot)^T s

    with `s = nu_r - nu`, while posture regulation reuses the same reduced
    dynamics inner-loop structure with a posture-specific kinematic law
    `nu_r = Gamma_posture(q)`.
    """

    _EPS = 1.0e-6
    controller_diagnostics_name = "adaptive_backstepping_caracciolo"
    adaptation_policy_name = "tracking_regularized"
    adaptation_mode_code_value = 1.0
    adaptation_policy_cls: type[BaseCaraccioloAdaptationPolicy] = TrackingRegularizedCaraccioloAdaptationPolicy

    def __init__(self, model: CaraccioloReducedTorqueModelBridge, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        # Nominal reduced parameters come from the controller-side model, while
        # "true" parameters come from the plant-side model used in simulation.
        self._reduced_parameter_nominal = reduced_inertial_parameter_vector(self.model.config)
        self._reduced_parameter_true = reduced_inertial_parameter_vector(self.model.plant_config)
        # Terrain terms are tracked both as physical coefficients and in the
        # internal regressor coordinates `k_mu = m * mu`, `k_fr = m * f_r`.
        self._terrain_parameter_nominal = np.zeros(2, dtype=float)
        self._terrain_parameter_true = np.array(
            [
                float(self.model.plant_config.physical.mass) * float(self.model.terrain_mu),
                float(self.model.plant_config.physical.mass) * float(self.model.terrain_f_r),
            ],
            dtype=float,
        )
        self._parameter_true = reduced_extended_parameter_vector(
            self.model.plant_config,
            terrain_mu=self.model.terrain_mu,
            terrain_f_r=self.model.terrain_f_r,
        )

        terrain_mu_hat0 = float(self.model.config.terrain_nominal.terrain_mu)
        terrain_f_r_hat0 = float(self.model.config.terrain_nominal.terrain_f_r)
        # Initial estimate is taken from the nominal model, not from the true
        # plant. This is what the adaptive law has to correct online.
        self._parameter_hat0 = reduced_extended_parameter_vector(
            self.model.config,
            terrain_mu=terrain_mu_hat0,
            terrain_f_r=terrain_f_r_hat0,
        )
        self._adaptation_policy = self.adaptation_policy_cls(
            self.gains,
            parameter_hat0=self._parameter_hat0,
            controller_name=self.controller_diagnostics_name,
        )
        self._parameter_hat = self._adaptation_policy.reset_parameter_hat()

    def reset(self) -> None:
        super().reset()
        self._parameter_hat = self._adaptation_policy.reset_parameter_hat()

    @property
    def parameter_hat(self) -> np.ndarray:
        return self._parameter_hat.copy()

    @property
    def mass_hat(self) -> float:
        return float(self._parameter_hat[0])

    @property
    def jc_hat(self) -> float:
        return float(self._parameter_hat[1])

    @property
    def k_mu_hat(self) -> float:
        return float(self._parameter_hat[2])

    @property
    def k_fr_hat(self) -> float:
        return float(self._parameter_hat[3])

    @property
    def terrain_mu_hat(self) -> float:
        return self.k_mu_hat / max(self.mass_hat, self._EPS)

    @property
    def terrain_f_r_hat(self) -> float:
        return self.k_fr_hat / max(self.mass_hat, self._EPS)

    def _adaptation_regressor(
        self,
        car_state: CaraccioloReducedState,
        u_cmd: np.ndarray,
    ) -> np.ndarray:
        """Return the reduced constrained regressor `Y(x, u)` used by adaptation.

        The returned matrix is 2x4 because the reduced Caracciolo torque model
        has two constrained generalized coordinates `[eta1, eta2]` and four
        internal parameters `[m, J_c, k_mu, k_fr]`.
        """
        return constrained_extended_regressor(
            car_state,
            u_cmd,
            config=self.model.config,
            gravity=self.model.plant_config.terrain_nominal.gravity,
        )

    def _reference_pseudovelocity_dot(
        self,
        body_cmd_dot: np.ndarray,
        *,
        lyapunov_mode: str,
        design_data: dict[str, Any],
    ) -> np.ndarray:
        """Map the outer-loop derivative into reduced pseudovelocity coordinates.

        For generic tracking/path modes this is the direct coordinate change
        from `[v_x_dot, omega_z_dot]` to `[eta1_dot, eta2_dot]`.

        In posture Lyapunov mode the controller does not use the generic body
        derivative directly: it differentiates the posture-specific virtual law
        `nu_r = [rho * gamma_vbar, -d0 * gamma_omega]`.
        """
        d0 = float(self.model.config.physical.d0)
        if lyapunov_mode == "posture_lyapunov":
            rho = float(design_data["rho"])
            rho_dot = float(design_data["rho_dot"])
            gamma_vbar = float(design_data["gamma_vbar"])
            gamma_vbar_dot = float(design_data["gamma_vbar_dot"])
            gamma_omega_dot = float(design_data["gamma_omega_dot"])
            return np.array(
                [
                    rho_dot * gamma_vbar + rho * gamma_vbar_dot,
                    -d0 * gamma_omega_dot,
                ],
                dtype=float,
            )
        return np.array(
            [
                float(body_cmd_dot[0]),
                -d0 * float(body_cmd_dot[1]),
            ],
            dtype=float,
        )

    def _theoretical_feedback_term(
        self,
        adaptation_surface: np.ndarray,
        lyapunov_gradient: np.ndarray,
    ) -> np.ndarray:
        """Assemble the theorem-style stabilizing term in reduced coordinates.

        This is the part usually written as `K s - g(e)^T V_e`: a linear
        backstepping damping on the adaptation surface, corrected by the
        gradient term inherited from the Lyapunov design.
        """
        surface = np.asarray(adaptation_surface, dtype=float).reshape(2)
        return np.array(
            [
                self.k_bs_eta1 * float(surface[0]),
                self.k_bs_eta2 * float(surface[1]),
            ],
            dtype=float,
        ) - np.asarray(lyapunov_gradient, dtype=float).reshape(2)

    def _update_parameters(
        self,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        *,
        channel_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Delegate one adaptation step to the selected policy implementation.

        The policy may add practical modifications on top of the ideal
        `Gamma Y^T s` law, for example dead-zones, leakage, normalization, or
        channel masking for identification experiments.
        """
        step = self._adaptation_policy.update(
            parameter_hat=self._parameter_hat,
            adaptation_regressor=adaptation_regressor,
            adaptation_surface=adaptation_surface,
            dt=dt,
            channel_mask=channel_mask,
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

    def _project_parameter_hat(self, parameter_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project estimates back to a physically meaningful parameter region.

        The projection enforces:

        - `m > 0`
        - `J_c > m` so that `I_z / d0^2 = J_c - m` stays positive
        - `k_mu >= 0`
        - `k_fr >= 0`

        The returned mask marks which coordinates were actively clipped.
        """
        projected = np.asarray(parameter_hat, dtype=float).reshape(4).copy()
        projection_active = np.zeros(4, dtype=float)

        if projected[0] < self._EPS:
            projected[0] = self._EPS
            projection_active[0] = 1.0
        minimum_jc = projected[0] + self._EPS
        if projected[1] < minimum_jc:
            projected[1] = minimum_jc
            projection_active[1] = 1.0
        if projected[2] < 0.0:
            projected[2] = 0.0
            projection_active[2] = 1.0
        if projected[3] < 0.0:
            projected[3] = 0.0
            projection_active[3] = 1.0

        return projected, projection_active

    def _identification_channel_mask_and_code(self, reference: CaraccioloReferenceSample) -> tuple[np.ndarray, float]:
        """Select which adaptive channels are allowed to move for this sample.

        The base implementation enables all four parameters. Identification-
        oriented subclasses can override this to isolate inertial or terrain
        channels depending on the excitation being run.
        """
        del reference
        return np.ones(4, dtype=float), 0.0

    def update(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> CaraccioloTorqueControlStep:
        del t
        dt = max(float(dt), self._EPS)
        car_state = CaraccioloReducedState.from_vector(state)
        car_ref = self._require_caracciolo_reference(reference)
        # Outer-loop / Lyapunov design: produce reduced-body references and the
        # bookkeeping data needed by the posture/path branches.
        body_cmd, body_cmd_dot, pose_error, outer_mode, lyapunov_mode, design_data = self._gamma_design(car_state, car_ref)

        # Nominal backstepping design computed with the controller-side model.
        nominal_tau_cmd, nominal_u_cmd, _u_cmd_nominal_applied, nu_reference, lyapunov_gradient, backstepping_surface = (
            self._backstepping_inner_loop(
                car_state,
                body_cmd,
                body_cmd_dot,
                pose_error,
                outer_mode,
                lyapunov_mode,
                design_data,
            )
        )

        nu = np.array([float(car_state.eta1), float(car_state.eta2)], dtype=float)
        nu_error = nu_reference - nu
        # Freeze the estimate used by the current control step. Adaptation is
        # applied only after the command has been assembled and diagnosed.
        parameter_hat_control = self._parameter_hat.copy()
        mass_hat_control = float(parameter_hat_control[0])
        jc_hat_control = float(parameter_hat_control[1])
        k_mu_hat_control = float(parameter_hat_control[2])
        k_fr_hat_control = float(parameter_hat_control[3])
        terrain_mu_hat_control = k_mu_hat_control / max(mass_hat_control, self._EPS)
        terrain_f_r_hat_control = k_fr_hat_control / max(mass_hat_control, self._EPS)
        nu_reference_dot = self._reference_pseudovelocity_dot(
            body_cmd_dot,
            lyapunov_mode=lyapunov_mode,
            design_data=design_data,
        )
        # Here the adaptation surface is chosen as the reduced pseudovelocity
        # tracking error `s = nu_r - nu`.
        adaptation_surface = nu_error.copy()
        # Regressor evaluated on the desired reduced acceleration. This is the
        # object that drives the parameter update law.
        adaptation_regressor = self._adaptation_regressor(car_state, nu_reference_dot)
        feedback_term = self._theoretical_feedback_term(adaptation_surface, lyapunov_gradient)
        P_inv = np.diag(
            [
                1.0 / max(self.p_bs_eta1, self._EPS),
                1.0 / max(self.p_bs_eta2, self._EPS),
            ]
        )
        # Dynamic extension of the reduced command: `u_cmd` is the pseudovelocity
        # derivative the adaptive controller wants the constrained plant to follow.
        u_cmd = nu_reference_dot + P_inv @ feedback_term
        # Control regressor is re-evaluated on the command that will actually be
        # converted into constrained torques.
        control_regressor = self._adaptation_regressor(car_state, u_cmd)
        adaptation_mode_code = np.array([self.adaptation_mode_code_value], dtype=float)
        identification_channel_mask, identification_channel_code = self._identification_channel_mask_and_code(car_ref)

        # Torque synthesis is linear in the internal parameter estimate:
        # `tau_c = Y(x, u_cmd) * pi_hat`.
        tau_c_cmd = control_regressor @ parameter_hat_control
        _Mc, Bc, _h_c = constrained_dynamics_components(
            car_state,
            disturbance=TerrainDisturbance(),
            config=self.model.config,
        )
        # `Bc` maps wheel torques to the reduced constrained torque coordinates.
        tau_cmd = np.linalg.solve(Bc, tau_c_cmd)
        if np.isfinite(self.max_torque):
            tau_cmd = np.clip(tau_cmd, -self.max_torque, self.max_torque)

        # Re-run the reduced plant model with the applied torque so diagnostics
        # can expose the difference between nominal and actually applied `u_cmd`.
        u_cmd_applied = np.asarray(
            reduced_dynamics(
                car_state,
                tau_cmd,
                disturbance=TerrainDisturbance(),
                config=self.model.config,
            ),
            dtype=float,
        )
        (
            adaptation_channel_drive,
            parameter_dot,
            adaptation_normalizer,
            parameter_projection_active,
            adaptation_gate_scale,
            adaptation_leakage_term,
        ) = self._update_parameters(
            adaptation_regressor,
            adaptation_surface,
            dt,
            channel_mask=identification_channel_mask,
        )

        # Wheel-angle diagnostics are carried over for interface compatibility
        # with the other torque-level controllers in this package.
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
        z_ddot = self._lookahead_acceleration_from_nu_dot(car_state, u_cmd_applied)
        e = np.asarray(tracking_reference["z"], dtype=float) - z
        e_dot = np.asarray(tracking_reference["z_dot"], dtype=float) - z_dot
        e_ddot = np.asarray(tracking_reference["z_ddot"], dtype=float) - z_ddot

        # Diagnostics intentionally expose both internal adaptive coordinates
        # and physically interpretable aliases so plots/reports can choose the
        # most readable representation.
        diagnostics: dict[str, np.ndarray | str | float] = {
            "controller": self.controller_diagnostics_name,
            "outer_mode": outer_mode,
            "pose_error": pose_error.copy(),
            "joint_error": nu_error.copy(),
            "tracking_error": nu_error.copy(),
            "joint_reference": np.concatenate([nu_reference, u_cmd], dtype=float),
            "body_cmd": body_cmd.copy(),
            "body_cmd_dot": body_cmd_dot.copy(),
            "torque_cmd": tau_cmd.copy(),
            "torque_cmd_nominal": nominal_tau_cmd.copy(),
            "u_cmd_nominal": nominal_u_cmd.copy(),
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
            "nu_reference_dot": nu_reference_dot.copy(),
            "nu_error": nu_error.copy(),
            "lyapunov_gradient_term": lyapunov_gradient.copy(),
            "lyapunov_mode_code": np.array([self._lyapunov_mode_code(lyapunov_mode)], dtype=float),
            "adaptation_mode_code": adaptation_mode_code.copy(),
            "adaptation_policy_code": np.array([self.adaptation_mode_code_value], dtype=float),
            "backstepping_surface": np.asarray(backstepping_surface, dtype=float).copy(),
            "adaptation_surface": adaptation_surface.copy(),
            "adaptation_regressor": adaptation_regressor.copy(),
            "control_regressor": control_regressor.copy(),
            "adaptation_normalizer": adaptation_normalizer.copy(),
            "adaptation_channel_drive": adaptation_channel_drive.copy(),
            "adaptation_gate_scale": adaptation_gate_scale.copy(),
            "adaptation_leakage_term": adaptation_leakage_term.copy(),
            "adaptation_feedback_term": feedback_term.copy(),
            "adaptation_channel_mask": identification_channel_mask.copy(),
            "adaptation_channel_code": np.array([identification_channel_code], dtype=float),
            "parameter_hat_internal": parameter_hat_control.copy(),
            "parameter_dot_internal": parameter_dot.copy(),
            "parameter_hat_next_internal": self._parameter_hat.copy(),
            "parameter_true_internal": self._parameter_true.copy(),
            "parameter_projection_active": parameter_projection_active.copy(),
            "constrained_force_cmd": tau_c_cmd.copy(),
            "mass_hat": np.array([mass_hat_control], dtype=float),
            "jc_hat": np.array([jc_hat_control], dtype=float),
            "terrain_mu_hat": np.array([terrain_mu_hat_control], dtype=float),
            "terrain_f_r_hat": np.array([terrain_f_r_hat_control], dtype=float),
            "k_mu_hat": np.array([k_mu_hat_control], dtype=float),
            "k_fr_hat": np.array([k_fr_hat_control], dtype=float),
            "mass_hat_dot": np.array([parameter_dot[0]], dtype=float),
            "jc_hat_dot": np.array([parameter_dot[1]], dtype=float),
            "k_mu_hat_dot": np.array([parameter_dot[2]], dtype=float),
            "k_fr_hat_dot": np.array([parameter_dot[3]], dtype=float),
            "mass_true": np.array([self._reduced_parameter_true[0]], dtype=float),
            "jc_true": np.array([self._reduced_parameter_true[1]], dtype=float),
            "terrain_mu_true": np.array([float(self.model.terrain_mu)], dtype=float),
            "terrain_f_r_true": np.array([float(self.model.terrain_f_r)], dtype=float),
            "k_mu_true": np.array([self._terrain_parameter_true[0]], dtype=float),
            "k_fr_true": np.array([self._terrain_parameter_true[1]], dtype=float),
            "mass_nominal": np.array([self._reduced_parameter_nominal[0]], dtype=float),
            "jc_nominal": np.array([self._reduced_parameter_nominal[1]], dtype=float),
            "terrain_mu_nominal": np.array([float(self.model.config.terrain_nominal.terrain_mu)], dtype=float),
            "terrain_f_r_nominal": np.array([float(self.model.config.terrain_nominal.terrain_f_r)], dtype=float),
            "parameter_physical_validity": np.array(
                [
                    float(mass_hat_control > self._EPS),
                    float(jc_hat_control > mass_hat_control + self._EPS),
                    float(terrain_mu_hat_control >= 0.0),
                    float(terrain_f_r_hat_control >= 0.0),
                ],
                dtype=float,
            ),
            "lookahead_error_0": e.copy(),
            "lookahead_error_1": e_dot.copy(),
            "lookahead_error_2": e_ddot.copy(),
            "path_progress_hint": np.array(
                [float(self._path_progress_hint) if self._path_progress_hint is not None else np.nan],
                dtype=float,
            ),
        }
        diagnostics["adaptation_policy_name"] = self.adaptation_policy_name
        diagnostics["lyapunov_mode_name"] = lyapunov_mode

        if lyapunov_mode == "posture_lyapunov":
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
            projected_point, d1, _d2, _projected_progress = self._project_path_geometry(z, car_ref)
            tangent_norm = float(np.linalg.norm(d1))
            path_direction = self._path_direction(car_ref, context="Caracciolo adaptive diagnostics")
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


class AdaptiveTrackingBacksteppingCaraccioloController(_BaseAdaptiveBacksteppingCaraccioloController):
    """Tracking-oriented adaptive branch with practical robustness add-ons.

    This branch is meant for closed-loop tracking experiments, so its policy
    may regularize the raw adaptive law with mechanisms such as dead-zones,
    gating, normalization, and sigma-modification/leakage.
    """

    controller_diagnostics_name = "adaptive_backstepping_caracciolo_tracking"
    adaptation_policy_name = "tracking_regularized"
    adaptation_mode_code_value = 1.0
    adaptation_policy_cls = TrackingRegularizedCaraccioloAdaptationPolicy


class AdaptiveIdentificationBacksteppingCaraccioloController(_BaseAdaptiveBacksteppingCaraccioloController):
    """Identification-oriented adaptive branch closer to textbook MRAC updates.

    This variant is intended for dedicated excitation experiments where the
    user wants the parameter channels to move as directly as possible according
    to the regressor drive `Gamma Y^T s`, without the nominal-attractor
    leakage used by the tracking-oriented branch.
    """

    controller_diagnostics_name = "adaptive_backstepping_caracciolo_identification"
    adaptation_policy_name = "identification_oriented"
    adaptation_mode_code_value = 2.0
    adaptation_policy_cls = IdentificationOrientedCaraccioloAdaptationPolicy

    def _identification_channel_mask_and_code(self, reference: CaraccioloReferenceSample) -> tuple[np.ndarray, float]:
        # Identification batches can isolate the inertial pair `[m, J_c]`
        # ("pc1") from the terrain pair `[k_mu, k_fr]` ("pc2").
        group = str(reference.path_data.get("excitation_group", "")).strip().lower()
        if group == "pc1":
            return np.array([1.0, 1.0, 0.0, 0.0], dtype=float), 1.0
        if group == "pc2":
            return np.array([0.0, 0.0, 1.0, 1.0], dtype=float), 2.0
        return np.ones(4, dtype=float), 0.0


class AdaptiveBacksteppingCaraccioloController(AdaptiveTrackingBacksteppingCaraccioloController):
    """Backward-compatible alias for the tracking-oriented adaptive branch."""

    controller_diagnostics_name = "adaptive_backstepping_caracciolo"
