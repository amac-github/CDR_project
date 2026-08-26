# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Adaptive backstepping for the reduced Caracciolo torque model.

The controller estimates the linearly parameterized vector
``pi = [m, J_c, k_mu, k_fr]`` and reports the corresponding physical terrain
coefficients. The outer loop generates a body reference, the reduced
backstepping law defines the pseudovelocity dynamics, and the adaptive
regressor maps the command to constrained wheel torques.
"""

from typing import Any

import numpy as np

from scout_controllers.controllers.caracciolo_adaptation_policies import (
    BaseCaraccioloAdaptationPolicy,
    PureGradientCaraccioloAdaptationPolicy,
)
from scout_controllers.controllers.backstepping_caracciolo import BacksteppingCaraccioloController
from scout_controllers.gains import require_gain
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.reference_manager import CaraccioloReferenceSample
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    constrained_dynamics_components,
    constrained_extended_regressor,
    reduced_extended_parameter_vector,
    reduced_inertial_parameter_vector,
    wheel_contact_velocities,
)
from scout_model_caracciolo.state import CaraccioloReducedState


# Estende il backstepping Caracciolo con parametrizzazione lineare e stima online di massa, inerzia e termini
# equivalenti del terreno.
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
    adaptation_policy_name = "rob2_pure_gradient"
    adaptation_mode_code_value = 2.0
    adaptation_policy_cls: type[BaseCaraccioloAdaptationPolicy] = PureGradientCaraccioloAdaptationPolicy

    # Inizializza `_BaseAdaptiveBacksteppingCaraccioloController` memorizzando i parametri di costruzione (model,
    # gains) e preparando cache, guadagni o stato interno necessari ai passi successivi.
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
        # Initialize the estimate from the controller-side nominal model.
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
        # The gradient update is supplemented by a finite-data correction
        # after the stored reduced-dynamics regression reaches full rank.
        self._composite_gain = require_gain(
            self.gains,
            "composite_gain",
            self.controller_diagnostics_name,
        )
        self._composite_information_threshold = require_gain(
            self.gains,
            "composite_information_threshold",
            self.controller_diagnostics_name,
        )
        self._identification_velocity_threshold = require_gain(
            self.gains,
            "identification_velocity_threshold",
            self.controller_diagnostics_name,
        )
        nominal_mass = max(float(self._parameter_hat0[0]), 1.0)
        nominal_jc = max(float(self._parameter_hat0[1]), nominal_mass + 1.0)
        self._parameter_scale = np.diag(
            [
                nominal_mass,
                nominal_jc,
                max(0.20 * nominal_mass, 1.0),
                max(0.05 * nominal_mass, 0.25),
            ]
        )
        self._information_matrix = np.zeros((4, 4), dtype=float)
        self._information_vector = np.zeros(4, dtype=float)
        self._previous_identification_state: CaraccioloReducedState | None = None
        self._previous_torque_cmd: np.ndarray | None = None
        self._previous_identification_time: float | None = None
        self._last_composite_target = self._parameter_hat.copy()
        self._last_information_eigenvalues = np.zeros(4, dtype=float)

    # Azzera la memoria interna di `_BaseAdaptiveBacksteppingCaraccioloController` prima di un nuovo esperimento,
    # evitando che cache, progressi o stime del run precedente influenzino il successivo.
    def reset(self) -> None:
        super().reset()
        self._parameter_hat = self._adaptation_policy.reset_parameter_hat()
        self._information_matrix.fill(0.0)
        self._information_vector.fill(0.0)
        self._previous_identification_state = None
        self._previous_torque_cmd = None
        self._previous_identification_time = None
        self._last_composite_target = self._parameter_hat.copy()
        self._last_information_eigenvalues.fill(0.0)

    # Calcola il risultato di `parameter_hat` a partire da dati interni nell'ambito della adaptive backstepping
    # Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi
    # successivi del file.
    @property
    def parameter_hat(self) -> np.ndarray:
        return self._parameter_hat.copy()

    # Calcola il risultato di `mass_hat` a partire da dati interni nell'ambito della adaptive backstepping
    # Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi
    # successivi del file.
    @property
    def mass_hat(self) -> float:
        return float(self._parameter_hat[0])

    # Calcola il risultato di `jc_hat` a partire da dati interni nell'ambito della adaptive backstepping Caracciolo
    # e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi successivi del
    # file.
    @property
    def jc_hat(self) -> float:
        return float(self._parameter_hat[1])

    # Calcola il risultato di `k_mu_hat` a partire da dati interni nell'ambito della adaptive backstepping
    # Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi
    # successivi del file.
    @property
    def k_mu_hat(self) -> float:
        return float(self._parameter_hat[2])

    # Calcola il risultato di `k_fr_hat` a partire da dati interni nell'ambito della adaptive backstepping
    # Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi
    # successivi del file.
    @property
    def k_fr_hat(self) -> float:
        return float(self._parameter_hat[3])

    # Calcola il risultato di `terrain_mu_hat` a partire da dati interni nell'ambito della adaptive backstepping
    # Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi
    # successivi del file.
    @property
    def terrain_mu_hat(self) -> float:
        return self.k_mu_hat / max(self.mass_hat, self._EPS)

    # Calcola il risultato di `terrain_f_r_hat` a partire da dati interni nell'ambito della adaptive backstepping
    # Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia usata dai passaggi
    # successivi del file.
    @property
    def terrain_f_r_hat(self) -> float:
        return self.k_fr_hat / max(self.mass_hat, self._EPS)

    # Costruisce il regressore dinamico che lega parametri incerti e coppia equivalente, combinando parte inerziale
    # e contributi del terreno.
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

    # Ricava la derivata del riferimento delle pseudovelocità usata sia nel comando adattativo sia nel regressore
    # parametrico.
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

    # Calcola il termine di feedback previsto dalla derivazione Lyapunov dell'adaptive backstepping, separandolo
    # dalla parte parametrica del comando.
    def _theoretical_feedback_term(
        self,
        adaptation_surface: np.ndarray,
        lyapunov_gradient: np.ndarray,
    ) -> np.ndarray:
        """Compute the reduced-coordinate term ``K s - g(e)^T V_e``."""
        surface = np.asarray(adaptation_surface, dtype=float).reshape(2)
        return np.array(
            [
                self.k_bs_eta1 * float(surface[0]),
                self.k_bs_eta2 * float(surface[1]),
            ],
            dtype=float,
        ) - np.asarray(lyapunov_gradient, dtype=float).reshape(2)

    # Aggiorna il vettore dei parametri stimati con la legge adattativa, applicando maschere di identificazione,
    # correzione composita e proiezione nei limiti.
    def _update_parameters(
        self,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        *,
        channel_mask: np.ndarray | None = None,
        composite_parameter_dot: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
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
            composite_parameter_dot=composite_parameter_dot,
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
            step.gradient_drive.copy(),
            step.composite_parameter_dot.copy(),
        )

    # Accumula informazione regressiva dai campioni di identificazione per costruire il termine composito che
    # accelera la convergenza dei parametri.
    def _accumulate_composite_regression(
        self,
        car_state: CaraccioloReducedState,
        time: float,
    ) -> None:
        """Store one integral reduced-dynamics regression sample.

        Over the previous integration interval the actual wheel torque was
        held constant by the simulator.  Integrating

            B_c tau = Y(x, nu_dot) pi

        avoids differentiating noisy pseudo-velocities.  The acceleration
        columns integrate exactly through ``Delta eta``; the remaining bias
        and terrain columns are integrated by a trapezoidal rule.  Samples
        crossing a Coulomb sign discontinuity are discarded because a single
        endpoint trapezoid is not an exact representation of that switch.
        """
        previous = self._previous_identification_state
        torque = self._previous_torque_cmd
        previous_time = self._previous_identification_time
        if previous is None or torque is None or previous_time is None:
            return
        interval = float(time) - float(previous_time)
        if interval <= self._EPS:
            return

        zero_acceleration = np.zeros(2, dtype=float)
        y0 = self._adaptation_regressor(previous, zero_acceleration)
        y1 = self._adaptation_regressor(car_state, zero_acceleration)
        # The terrain regressor is piecewise constant in contact-velocity
        # signs.  Do not contaminate the information stack when a sign changes
        # inside an interval.
        if not np.allclose(y0[:, 2:], y1[:, 2:], atol=1.0e-12, rtol=0.0):
            return
        x0, lateral0 = wheel_contact_velocities(previous, self.model.config)
        x1, lateral1 = wheel_contact_velocities(car_state, self.model.config)
        relevant_velocities = np.array(
            [
                x0[0],
                x0[1],
                lateral0[0],
                lateral0[2],
                x1[0],
                x1[1],
                lateral1[0],
                lateral1[2],
            ],
            dtype=float,
        )
        if float(np.min(np.abs(relevant_velocities))) < self._identification_velocity_threshold:
            return

        integral_regressor = 0.5 * interval * (y0 + y1)
        integral_regressor[0, 0] += float(car_state.eta1 - previous.eta1)
        integral_regressor[1, 1] += float(car_state.eta2 - previous.eta2)

        _mc0, bc0, _hc0 = constrained_dynamics_components(
            previous,
            disturbance=TerrainDisturbance(),
            config=self.model.config,
        )
        _mc1, bc1, _hc1 = constrained_dynamics_components(
            car_state,
            disturbance=TerrainDisturbance(),
            config=self.model.config,
        )
        integral_torque = 0.5 * interval * ((bc0 @ torque) + (bc1 @ torque))

        phi = (integral_regressor / interval) @ self._parameter_scale
        output = integral_torque / interval
        normalizer = max(1.0, float(np.linalg.norm(phi, ord="fro")))
        phi = phi / normalizer
        output = output / normalizer
        self._information_matrix += interval * (phi.T @ phi)
        self._information_vector += interval * (phi.T @ output)
        symmetric = 0.5 * (self._information_matrix + self._information_matrix.T)
        self._last_information_eigenvalues = np.maximum(np.linalg.eigvalsh(symmetric), 0.0)

    # Calcola la correzione parametrica ottenuta dall'informazione regressiva accumulata, attivandola solo quando la
    # matrice informativa è sufficientemente eccitata.
    def _composite_parameter_correction(
        self,
        parameter_hat: np.ndarray,
        channel_mask: np.ndarray,
    ) -> np.ndarray:
        """Return the finite-excitation correction ``k_c(pi_CL-pi_hat)``.

        When the stored scaled Gramian is positive definite, the exact model
        gives ``pi_CL = pi``.  Adding this correction to the Lyapunov-gradient
        update contributes a negative-definite parameter-error term and hence
        upgrades bounded tracking adaptation to actual parameter convergence
        under interval excitation.
        """
        minimum_information = float(np.min(self._last_information_eigenvalues))
        if minimum_information < self._composite_information_threshold:
            self._last_composite_target = np.asarray(parameter_hat, dtype=float).copy()
            return np.zeros(4, dtype=float)
        symmetric = 0.5 * (self._information_matrix + self._information_matrix.T)
        try:
            scaled_target = np.linalg.solve(symmetric, self._information_vector)
        except np.linalg.LinAlgError:
            scaled_target = np.linalg.pinv(symmetric, rcond=1.0e-10) @ self._information_vector
        target = self._parameter_scale @ scaled_target
        target, _projection = self._project_parameter_hat(target)
        self._last_composite_target = target.copy()
        mask = np.clip(np.asarray(channel_mask, dtype=float).reshape(4), 0.0, 1.0)
        return mask * self._composite_gain * (target - np.asarray(parameter_hat, dtype=float).reshape(4))

    # Memorizza comando e regressore del canale di identificazione corrente per poter usare il dato misurato
    # nell'aggiornamento composito successivo.
    def _remember_identification_command(
        self,
        car_state: CaraccioloReducedState,
        torque_cmd: np.ndarray,
        time: float,
    ) -> None:
        self._previous_identification_state = CaraccioloReducedState.from_vector(car_state.as_vector())
        self._previous_torque_cmd = np.asarray(torque_cmd, dtype=float).reshape(2).copy()
        self._previous_identification_time = float(time)

    # Proietta le stime di massa, inerzia e parametri terreno nei relativi intervalli fisicamente ammessi.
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

    # Determina quali parametri possono essere aggiornati nel task corrente e restituisce una maschera che evita di
    # adattare canali non sufficientemente eccitati.
    def _identification_channel_mask_and_code(self, reference: CaraccioloReferenceSample) -> tuple[np.ndarray, float]:
        """Select which adaptive channels are allowed to move for this sample.

        The base implementation enables all four parameters. Identification-
        oriented subclasses can override this to isolate inertial or terrain
        channels depending on the excitation being run.
        """
        del reference
        return np.ones(4, dtype=float), 0.0

    # Esegue backstepping e adattamento al passo corrente: costruisce regressore, aggiorna le stime e calcola le
    # coppie usando i parametri stimati.
    def update(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> CaraccioloTorqueControlStep:
        t = float(t)
        dt = max(float(dt), self._EPS)
        car_state = CaraccioloReducedState.from_vector(state)
        self._accumulate_composite_regression(car_state, t)
        car_ref = self._require_caracciolo_reference(reference)
        # Generate reduced-body references and mode-specific design data.
        body_cmd, body_cmd_dot, pose_error, outer_mode, lyapunov_mode, design_data = self._gamma_design(car_state, car_ref)

        # Nominal backstepping design computed with the controller-side model.
        _, _, _, nu_reference, lyapunov_gradient, _ = (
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
        identification_channel_mask, _ = self._identification_channel_mask_and_code(car_ref)
        composite_parameter_dot = self._composite_parameter_correction(
            parameter_hat_control,
            identification_channel_mask,
        )
        # The ideal adaptive identity assumes the commanded reduced dynamics is
        # actually applied.  During the deliberate far-start acquisition the
        # outer loop and velocity governors are active, so adaptation is held
        # until the robot is attached to the moving reference.
        start_delay = float(car_ref.path_data.get("start_delay_s", 0.0))
        ramp_duration = float(car_ref.path_data.get("ramp_duration_s", 0.0))
        pose_gate = float(np.linalg.norm(np.asarray(pose_error, dtype=float)[:2])) <= 0.30
        yaw_gate = abs(float(np.asarray(pose_error, dtype=float)[2])) <= 0.50
        surface_gate = float(np.linalg.norm(adaptation_surface)) <= 0.65
        time_gate = t >= start_delay + ramp_duration
        adaptation_gate = float(time_gate and pose_gate and yaw_gate and surface_gate)
        gradient_channel_mask = adaptation_gate * identification_channel_mask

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

        (
            adaptation_drive,
            parameter_dot,
            adaptation_normalizer,
            projection_active,
            gate_scale,
            leakage,
            gradient_drive,
            composite_parameter_dot_applied,
        ) = self._update_parameters(
            control_regressor,
            adaptation_surface,
            dt,
            channel_mask=gradient_channel_mask,
            composite_parameter_dot=composite_parameter_dot,
        )
        self._remember_identification_command(car_state, tau_cmd, t)

        wheel_omega_ref, _ = self.model.body_to_wheel_reference(
            float(body_cmd[0]),
            float(body_cmd[1]),
            float(body_cmd_dot[0]),
            float(body_cmd_dot[1]),
        )
        tracking_reference = self._tracking_reference_signals(car_state, car_ref, outer_mode)
        diagnostics: dict[str, np.ndarray] = {
            "tracking_reference_pose": tracking_reference["pose"].copy(),
            "tracking_reference_z": tracking_reference["z"].copy(),
            "adaptation_regressor": adaptation_regressor.copy(),
            "adaptation_surface": adaptation_surface.copy(),
            "adaptation_drive": adaptation_drive.copy(),
            "adaptation_gradient_drive": gradient_drive.copy(),
            "composite_parameter_dot": composite_parameter_dot_applied.copy(),
            "composite_parameter_target": self._last_composite_target.copy(),
            "composite_information_eigenvalues": self._last_information_eigenvalues.copy(),
            "parameter_dot": parameter_dot.copy(),
            "adaptation_gate": np.array([adaptation_gate], dtype=float),
            "adaptation_normalizer": adaptation_normalizer.copy(),
            "projection_active": projection_active.copy(),
            "gate_scale": gate_scale.copy(),
            "leakage": leakage.copy(),
            "mass_hat": np.array([mass_hat_control], dtype=float),
            "jc_hat": np.array([jc_hat_control], dtype=float),
            "terrain_mu_hat": np.array([terrain_mu_hat_control], dtype=float),
            "terrain_f_r_hat": np.array([terrain_f_r_hat_control], dtype=float),
            "mass_true": np.array([self._reduced_parameter_true[0]], dtype=float),
            "jc_true": np.array([self._reduced_parameter_true[1]], dtype=float),
            "terrain_mu_true": np.array([float(self.model.terrain_mu)], dtype=float),
            "terrain_f_r_true": np.array([float(self.model.terrain_f_r)], dtype=float),
        }
        if outer_mode == "path_generic":
            diagnostics.update(self._path_frenet_diagnostics())

        return CaraccioloTorqueControlStep(
            torque_cmd=tau_cmd.copy(),
            wheel_omega_ref=wheel_omega_ref.copy(),
            diagnostics=diagnostics,
        )



# Versione concreta dell'adaptive backstepping Caracciolo usata negli esperimenti, con politica di identificazione
# dei canali coerente con i task della campagna.
class AdaptiveBacksteppingCaraccioloController(_BaseAdaptiveBacksteppingCaraccioloController):
    """Adaptive backstepping with the pure-gradient law used in the slides."""

    controller_diagnostics_name = "adaptive_backstepping_caracciolo"
    adaptation_policy_name = "rob2_pure_gradient"
    adaptation_mode_code_value = 2.0
    adaptation_policy_cls = PureGradientCaraccioloAdaptationPolicy

    # Calcola il risultato di `_identification_channel_mask_and_code` a partire da reference nell'ambito della
    # adaptive backstepping Caracciolo e identificazione online dei parametri, restituendo la quantità intermedia
    # usata dai passaggi successivi del file.
    def _identification_channel_mask_and_code(
        self,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, float]:
        del reference
        return np.ones(4, dtype=float), 0.0
