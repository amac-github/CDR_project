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

from scout_controllers.controllers.caracciolo_geometric_outer_loop import CaraccioloGeometricOuterLoopBase
from scout_controllers.gains import require_gain
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.reference_manager import CaraccioloReferenceSample
from scout_model_caracciolo.state import CaraccioloReducedState


# Implementa il baseline PD Caracciolo a livello di coppia, usando lo stesso outer loop geometrico degli altri
# controllori ma senza cancellazione completa della dinamica.
class JointPDCaraccioloController(CaraccioloGeometricOuterLoopBase):
    """Torque-level joint-PD baseline on the reduced Caracciolo model.

    The outer loop is geometric and works on the look-ahead/task variables.
    The inner loop stays at the physical torque layer: it maps the desired
    reduced-motion channels to wheel-side equivalent torques without using the
    dynamic extension or the FL virtual inputs.
    """

    # Inizializza `JointPDCaraccioloController` memorizzando i parametri di costruzione (model, gains) e preparando
    # cache, guadagni o stato interno necessari ai passi successivi.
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

    # Trasforma gli errori sulle pseudovelocità in coppie equivalenti mediante guadagni PD e inerzie nominali, senza
    # invertire esplicitamente tutti i termini dinamici.
    def _torque_level_joint_pd(
        self,
        car_state: CaraccioloReducedState,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
    ) -> np.ndarray:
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
        return tau_cmd




    # Costruisce il comando cinematico specifico per il path following prima del PD dinamico, riutilizzando
    # proiezione e diagnostica Frenet.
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

    # Esegue outer loop e PD dinamico al passo corrente e restituisce il comando in coppia con riferimenti ruota e
    # segnali diagnostici.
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

        # Inner baseline torque synthesis in reduced coordinates.
        tau_cmd = self._torque_level_joint_pd(car_state, body_cmd, body_cmd_dot)
        # Convert the body command to the wheel-speed reference used by the simulator.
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
