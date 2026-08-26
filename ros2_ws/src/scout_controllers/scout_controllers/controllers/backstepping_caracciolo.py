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
from scout_controllers.gains import require_gain
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.reference_manager import CaraccioloReferenceSample
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    constrained_dynamics_components,
    reduced_dynamics,
)
from scout_model_caracciolo.state import CaraccioloReducedState


# Implementa il backstepping Caracciolo collegando errore geometrico ed errore sulle pseudovelocità tramite una
# funzione di Lyapunov prima dell'inversione dinamica.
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

    # Inizializza `BacksteppingCaraccioloController` memorizzando i parametri di costruzione (model, gains) e
    # preparando cache, guadagni o stato interno necessari ai passi successivi.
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

    # Calcola il peso del potenziale associato all'errore di yaw, modulandone il contributo nella funzione di
    # Lyapunov in funzione del task.
    def _yaw_potential_scale(self, outer_mode: str) -> float:
        """Select the yaw-potential scaling used by the generic Lyapunov term."""
        if outer_mode.startswith("posture"):
            return max(self.posture_lambda, 1.0e-9)
        return 1.0 / max(self.lambda_track_y, 1.0e-9)

    # Calcola il termine di gradiente della funzione di Lyapunov che accoppia errore di posa e dinamica delle
    # pseudovelocità nel backstepping.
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

    # Costruisce comando virtuale, errore dinamico e termini Lyapunov specifici del trajectory tracking.
    def _trajectory_backstepping_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Backstepping outer design for ordinary moving references."""
        body_cmd, body_cmd_dot, pose_error, _ = self._trajectory_body_command(car_state, reference)
        return body_cmd, body_cmd_dot, pose_error, "trajectory", "trajectory_lyapunov", {}

    # Costruisce il disegno backstepping per la regolazione di postura usando la legge polare e il relativo
    # potenziale di stabilizzazione.
    def _posture_regulation_backstepping_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Use the shared rob2 polar outer law for dynamic backstepping.

        The posture geometry is evaluated at the chassis centre, exactly as in
        the Trojnacki branch.  Only the model-specific map from [v, omega] to
        the reduced Caracciolo coordinates differs.
        """
        result = self._polar_posture_result(car_state, reference)
        d0 = float(self.model.config.physical.d0)
        nu_reference = np.array(
            [result.body_command[0], -d0 * result.body_command[1]],
            dtype=float,
        )
        nu_actual = np.array([car_state.eta1, car_state.eta2], dtype=float)
        # V_dot = g_v eta1 + g_omega omega, omega = -eta2 / d0.
        lyapunov_gradient_nu = np.array(
            [
                result.lyapunov_gradient_body[0],
                -result.lyapunov_gradient_body[1] / max(d0, 1.0e-9),
            ],
            dtype=float,
        )
        return (
            result.body_command.copy(),
            result.body_command_dot.copy(),
            result.body_pose_error.copy(),
            "posture_hold" if result.held else "posture_regulation",
            "posture_lyapunov",
            {
                "rho": result.rho,
                "phi": result.phi,
                "alpha": result.alpha,
                "beta": result.beta,
                "gamma": result.gamma,
                "rho_dot": result.rho_dot,
                "phi_dot": result.phi_dot,
                "alpha_dot": result.alpha_dot,
                "vbar": result.w_command,
                "omega": -float(car_state.eta2) / max(d0, 1.0e-9),
                "gamma_vbar": result.w_command,
                "gamma_omega": float(result.body_command[1]),
                "gamma_vbar_dot": (
                    float(result.body_command_dot[0]) / max(result.rho, 1.0e-9)
                    - result.w_command * result.rho_dot / max(result.rho, 1.0e-9)
                    if result.rho > 1.0e-9 else 0.0
                ),
                "gamma_omega_dot": float(result.body_command_dot[1]),
                "nu_reference": nu_reference,
                "dynamic_error": nu_reference - nu_actual,
                "lyapunov_gradient_nu": lyapunov_gradient_nu,
                "lyapunov_gradient": result.lyapunov_gradient_body.copy(),
                "lyapunov_terms": result.lyapunov_terms.copy(),
                "lyapunov_value": result.lyapunov_value,
                "lyapunov_dot_nominal": result.lyapunov_dot_nominal,
                "polar_result": result,
            },
        )

    # Costruisce il backstepping per path following a partire dalla proiezione Frenet e dagli errori geometrici
    # rispetto al percorso.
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

    # Seleziona il disegno backstepping coerente con il task e restituisce i termini comuni usati dall'inner loop.
    def _gamma_design(
        self,
        car_state: CaraccioloReducedState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, dict[str, Any]]:
        """Select the backstepping outer design appropriate to the current task."""
        if "task_kind" in reference.path_data and reference.path_data["task_kind"] == "posture":
            return self._posture_regulation_backstepping_design(car_state, reference)
        if str(reference.reference_mode) == "path":
            return self._path_backstepping_design(car_state, reference)
        return self._trajectory_backstepping_design(car_state, reference)


    # Combina errore sulle pseudovelocità, feedforward e termine Lyapunov per ottenere l'accelerazione desiderata,
    # quindi calcola le coppie tramite il modello ridotto.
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


    # Esegue il disegno backstepping del task e restituisce le coppie equivalenti insieme ai riferimenti ruota e
    # alle diagnostiche della funzione di Lyapunov.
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
        tau_cmd, _, _, _, _, _ = self._backstepping_inner_loop(
            car_state,
            body_cmd,
            body_cmd_dot,
            pose_error,
            outer_mode,
            lyapunov_mode,
            design_data,
        )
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
        }
        if outer_mode == "path_generic":
            diagnostics.update(self._path_frenet_diagnostics())

        return CaraccioloTorqueControlStep(
            torque_cmd=tau_cmd.copy(),
            wheel_omega_ref=wheel_omega_ref.copy(),
            diagnostics=diagnostics,
        )
