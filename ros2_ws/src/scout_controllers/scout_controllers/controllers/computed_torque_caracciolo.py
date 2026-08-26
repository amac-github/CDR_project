# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Computed-torque controller for the reduced Caracciolo model.

This controller combines:
- the shared geometric outer loop of the Caracciolo branch
- an exact reduced-model inversion on the constrained dynamics
- torque-level actuation on the left/right wheel channels

Compared with the `joint_pd_caracciolo` baseline, the inner loop here is no
longer a fixed-inertia approximation: it uses the reduced matrices of the
Caracciolo model to solve directly for the wheel torques that should realize a
desired reduced acceleration.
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
)
from scout_model_caracciolo.state import CaraccioloReducedState


# Implementa il computed torque Caracciolo: l'outer loop genera le pseudovelocità desiderate e l'inner loop inverte
# M_c, B_c e h_c per ottenere le due coppie equivalenti.
class ComputedTorqueCaraccioloController(CaraccioloGeometricOuterLoopBase):
    """Computed torque on the reduced constrained Caracciolo dynamics.

    The controller follows the constrained model layer of the paper:

        q_dot = S(q) eta
        Mc(q) eta_dot + h_c(q, eta) = Bc(q) tau

    The geometric outer loop generates a smooth body/reference motion, which is
    converted to pseudovelocity references. The computed-torque inner loop then
    uses the exact reduced model to impose first-order linear error dynamics on
    the pseudovelocities and solves for the physical wheel-side equivalent
    torques `tau = [tau1, tau2]`.

    In the nominal reduced model, exact first-order eta-tracking is obtained
    only as long as the outer-loop reference is smooth/coherent and the torque
    command is not altered by actuator saturation.
    """

    # Inizializza `ComputedTorqueCaraccioloController` memorizzando i parametri di costruzione (model, gains) e
    # preparando cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(self, model: CaraccioloReducedTorqueModelBridge, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        controller_name = self.__class__.__name__
        # First-order error-dynamics gains for the reduced pseudovelocity
        # channels `(eta1, eta2)`.
        self.k_ct_eta1 = require_gain(self.gains, "k_ct_eta1", controller_name)
        self.k_ct_eta2 = require_gain(self.gains, "k_ct_eta2", controller_name)
        self.max_torque = require_gain(self.gains, "max_torque", controller_name)

    # Costruisce l'accelerazione desiderata delle pseudovelocità con feedback sull'errore e applica l'inversione
    # della dinamica ridotta per ricavare le coppie.
    def _computed_torque_inner_loop(
        self,
        car_state: CaraccioloReducedState,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
    ) -> np.ndarray:
        """Invert the reduced constrained dynamics to obtain wheel torques.

        The outer loop provides a desired body motion `[v_x, omega_z]`; this
        helper:
        1. converts it to reduced references `[eta1, eta2]`
        2. imposes first-order eta-error dynamics
        3. solves the constrained reduced model for the torque command `tau`
        """
        d0 = float(self.model.config.physical.d0)
        # In reduced Caracciolo coordinates:
        # eta1 = longitudinal look-ahead speed
        # eta2 = -d0 * omega_z
        eta_des = np.array(
            [
                float(body_cmd[0]),
                -d0 * float(body_cmd[1]),
            ],
            dtype=float,
        )
        eta_des_dot = np.array(
            [
                float(body_cmd_dot[0]),
                -d0 * float(body_cmd_dot[1]),
            ],
            dtype=float,
        )
        eta = np.array([float(car_state.eta1), float(car_state.eta2)], dtype=float)
        eta_error = eta_des - eta

        # On the reduced constrained dynamics eta_dot = Mc^-1(Bc tau - h_c),
        # computed torque directly prescribes the desired eta-acceleration
        # channel and inverts the exact reduced dynamics to obtain tau.
        u_cmd = np.array(
            [
                eta_des_dot[0] + self.k_ct_eta1 * eta_error[0],
                eta_des_dot[1] + self.k_ct_eta2 * eta_error[1],
            ],
            dtype=float,
        )
        # Exact reduced-model inversion:
        # Mc * u_cmd + h_c = Bc * tau_cmd
        Mc, Bc, h_c = constrained_dynamics_components(
            car_state,
            disturbance=TerrainDisturbance(),
            config=self.model.config,
        )
        tau_cmd = np.linalg.solve(Bc, Mc @ u_cmd + h_c)
        if np.isfinite(self.max_torque):
            tau_cmd = np.clip(tau_cmd, -self.max_torque, self.max_torque)
        return tau_cmd




    # Adatta il comando dell'outer loop al caso di path following usando la proiezione Frenet prima di passare il
    # riferimento all'inner loop.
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

    # Esegue un passo completo di controllo: seleziona l'outer loop del task, calcola il riferimento dinamico e
    # restituisce coppie, riferimenti ruota e diagnostiche.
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
        body_cmd, body_cmd_dot, _, outer_mode = self._outer_loop_command(car_state, car_ref)

        # Exact reduced-model inversion at the torque layer.
        tau_cmd = self._computed_torque_inner_loop(
            car_state,
            body_cmd,
            body_cmd_dot,
        )
        # The bridge converts body references into per-wheel kinematic
        # references so diagnostics remain comparable across controllers.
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
