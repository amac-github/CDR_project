# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Bridge for the reduced torque-level Caracciolo model.

This module provides the orchestration layer for the five-state Caracciolo
plant that lives below the dynamic-extension / FL branch. Its responsibilities
mirror those of the extended bridge, but with torque commands as the physical
input and without FL-specific diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.control_step import CaraccioloTorqueControlStep
from scout_model_caracciolo.initial_state import common_initial_state_from_reference
from scout_model_caracciolo.outputs import lookahead_output
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    reduced_dynamics,
    terrain_disturbance_from_state,
)
from scout_model_caracciolo.state import CaraccioloReducedState


# Adatta il modello Caracciolo ridotto all'interfaccia comune del simulatore. Gestisce lo stato a 5 variabili,
# costruisce i riferimenti per i controllori in coppia, applica il comando al plant e ricava i segnali usati da log e
# grafici.
class CaraccioloReducedTorqueModelBridge:
    """Bridge for the reduced torque-level Caracciolo model.

    This bridge corresponds to the paper layer before the dynamic extension used
    by feedback linearization. The state is `[X, Y, theta, eta1, eta2]` and the
    physical command is `[tau1, tau2]`.
    """

    # Memorizza la configurazione nominale e quella del plant effettivo e prepara le variabili interne del bridge. La
    # distinzione permette di simulare mismatch mantenendo separati modello assunto dal controllore e plant realmente
    # integrato.
    def __init__(
        self,
        config: CaraccioloConfig | None = None,
        *,
        plant_config: CaraccioloConfig | None = None,
        terrain_mu: float = 0.0,
        terrain_f_r: float = 0.0,
    ) -> None:
        """Create the reduced bridge with optional plant/controller mismatch.

        `config` is the controller/reference-side configuration.
        `plant_config` is the actual reduced plant used for propagation.
        `terrain_mu` and `terrain_f_r` inject optional reduced disturbance
        effects into the propagated dynamics.
        """
        self.config = load_config() if config is None else config
        self.plant_config = self.config if plant_config is None else plant_config
        self.reference_manager = CaraccioloReferenceManager(self.config)
        self.terrain_mu = float(terrain_mu)
        self.terrain_f_r = float(terrain_f_r)
        if self.terrain_mu < 0.0:
            raise ValueError("terrain_mu must be nonnegative for Caracciolo reduced plant")
        if self.terrain_f_r < 0.0:
            raise ValueError("terrain_f_r must be nonnegative for Caracciolo reduced plant")

    # Costruisce il vettore di disturbo effettivamente applicato al plant ridotto, usando i parametri del terreno
    # della configurazione del plant. Questo contributo entra nella dinamica insieme ai termini nominali e consente di
    # rappresentare resistenze e mismatch del terreno.
    def _plant_disturbance(self, state: CaraccioloReducedState | np.ndarray) -> TerrainDisturbance:
        """Return the reduced terrain disturbance acting on the actual plant."""
        reduced = state if isinstance(state, CaraccioloReducedState) else CaraccioloReducedState.from_vector(state)
        if self.terrain_mu <= 0.0 and self.terrain_f_r <= 0.0:
            return TerrainDisturbance()
        return terrain_disturbance_from_state(
            reduced,
            mu=self.terrain_mu,
            f_r=self.terrain_f_r,
            config=self.plant_config,
        )

    @staticmethod
    # Recupera in modo sicuro una quantità opzionale associata al path, usando un valore di default quando non è
    # disponibile. Serve a trattare con la stessa interfaccia riferimenti di trajectory tracking e path following.
    def _path_value(path_data: dict[str, Any], key: str) -> Any:
        """Fetch a required path-metadata field with a clear error message."""
        if key not in path_data:
            raise KeyError(f"Caracciolo reduced reference is missing required path_data['{key}']")
        return path_data[key]

    # Restituisce lo stato ridotto iniziale nullo nel formato [X, Y, theta, eta1, eta2], usato dal simulatore quando
    # non viene fornita una condizione iniziale derivata dallo scenario.
    def default_state(self) -> np.ndarray:
        """Return the default reduced state in canonical vector form."""
        return CaraccioloReducedState().as_vector()

    # Costruisce lo stato ridotto iniziale a partire dal riferimento del primo istante, convertendo posa, velocità
    # lineare e yaw rate nelle pseudovelocità eta1 ed eta2 richieste dalla formulazione Caracciolo.
    def initial_state_from_reference(self, reference: CaraccioloReferenceSample) -> np.ndarray:
        """Build the reduced state from the shared physical initial condition."""
        path_data = dict(reference.path_data)
        common = common_initial_state_from_reference(
            reference,
            path_data,
            d0=float(self.plant_config.physical.d0),
        )
        if common is not None:
            return CaraccioloReducedState(
                X=float(common.pose[0]),
                Y=float(common.pose[1]),
                theta=float(common.pose[2]),
                eta1=float(common.eta1),
                eta2=float(common.eta2),
            ).as_vector()
        if path_data.get("task_kind") == "posture":
            return self.default_state()
        return CaraccioloReducedState(
            X=float(reference.x) + float(self._path_value(path_data, "initial_offset_x")),
            Y=float(reference.y) + float(self._path_value(path_data, "initial_offset_y")),
            theta=float(reference.yaw) + float(self._path_value(path_data, "initial_offset_yaw")),
            eta1=float(reference.v_x) + float(self._path_value(path_data, "initial_offset_eta1")),
            eta2=-self.plant_config.physical.d0 * float(reference.omega_z)
            + float(self._path_value(path_data, "initial_offset_eta2")),
        ).as_vector()

    # Azzera la memoria interna del bridge prima di un nuovo esperimento, evitando che variabili ausiliarie usate per
    # riferimenti o geometria mantengano informazioni provenienti da una simulazione precedente.
    def reset_runtime_state(self, state: np.ndarray | None = None) -> None:
        """Reset bridge-side runtime memory.

        As in the extended bridge, the relevant stateful element here is the
        heading continuity cache maintained by the reference manager.
        """
        self.reference_manager.reset()

    # Calcola la derivata dello stato ridotto per una data coppia equivalente: combina la cinematica della posa con
    # l'accelerazione delle pseudovelocità ottenuta dalla dinamica del plant, includendo anche il disturbo effettivo
    # del terreno.
    def state_derivative(self, state: np.ndarray, torque_cmd: np.ndarray) -> np.ndarray:
        """Return the derivative of the reduced 5-state plant under wheel torques."""
        reduced = CaraccioloReducedState.from_vector(state)
        tau = np.asarray(torque_cmd, dtype=float).reshape(-1)
        if tau.shape[0] != 2:
            raise ValueError("torque_cmd must contain exactly two elements [tau1, tau2]")
        eta_dot = np.asarray(
            reduced_dynamics(
                reduced,
                tau,
                disturbance=self._plant_disturbance(reduced),
                config=self.plant_config,
            ),
            dtype=float,
        )
        # The first three equations reconstruct the chassis pose evolution from
        # the reduced pseudo-velocities, while the last two are the actual
        # reduced accelerations produced by the wheel torques.
        return np.array(
            [
                np.cos(reduced.theta) * reduced.eta1 - np.sin(reduced.theta) * reduced.eta2,
                np.sin(reduced.theta) * reduced.eta1 + np.cos(reduced.theta) * reduced.eta2,
                -reduced.eta2 / self.plant_config.physical.d0,
                eta_dot[0],
                eta_dot[1],
            ],
            dtype=float,
        )

    # Estrae le due coppie dal `CaraccioloTorqueControlStep` e integra il modello ridotto per un intervallo `dt`,
    # restituendo al simulatore il nuovo stato dopo l'applicazione del comando.
    def integrate_control_step(self, state: np.ndarray, step: CaraccioloTorqueControlStep, dt: float) -> np.ndarray:
        """Advance the reduced plant by one RK4 step using wheel torques."""
        tau = getattr(step, "torque_cmd", None)
        if tau is None:
            raise ValueError("Caracciolo torque step must expose torque_cmd explicitly")
        x0 = np.asarray(state, dtype=float).reshape(-1)
        dt = float(dt)
        k1 = self.state_derivative(x0, tau)
        k2 = self.state_derivative(x0 + 0.5 * dt * k1, tau)
        k3 = self.state_derivative(x0 + 0.5 * dt * k2, tau)
        k4 = self.state_derivative(x0 + dt * k3, tau)
        return x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Estrae dallo stato ridotto la posa [X, Y, theta], così il simulatore può usare una rappresentazione uniforme
    # indipendentemente dalle pseudovelocità interne del modello.
    def pose_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract `[X, Y, theta]` from the reduced state vector."""
        reduced = CaraccioloReducedState.from_vector(state)
        return reduced.pose.copy()

    # Converte le pseudovelocità eta1 ed eta2 nelle velocità fisiche del corpo, in particolare velocità longitudinale
    # e yaw rate, necessarie a riferimenti, diagnostiche e confronti tra controllori.
    def body_from_state(self, state: np.ndarray) -> np.ndarray:
        """Return the bridge body view `[v_x, omega_z]`.

        Internally the reduced Caracciolo state stores `eta2 = -d0 * omega_z`,
        so the yaw rate is reconstructed from that pseudo-velocity coordinate.
        """
        reduced = CaraccioloReducedState.from_vector(state)
        omega_z = -reduced.eta2 / self.plant_config.physical.d0
        return np.array([reduced.eta1, omega_z], dtype=float)

    # Trasforma velocità lineare e yaw rate desiderati nelle quattro velocità ruota equivalenti secondo la geometria
    # del rover. I valori risultanti vengono usati soprattutto per logging e confronto con gli altri rami di
    # controllo.
    def body_to_wheel_reference(
        self,
        v_ref: float,
        omega_ref: float,
        a_ref: float = 0.0,
        alpha_ref: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert body-level references into 4-wheel angular references.

        In the planar skid-steer model, front and rear wheels on the same side
        share the same kinematic reference.
        """
        half_track = self.config.physical.t
        radius = self.config.physical.r
        left = (v_ref - half_track * omega_ref) / max(radius, 1.0e-9)
        right = (v_ref + half_track * omega_ref) / max(radius, 1.0e-9)
        left_dot = (a_ref - half_track * alpha_ref) / max(radius, 1.0e-9)
        right_dot = (a_ref + half_track * alpha_ref) / max(radius, 1.0e-9)
        return (
            np.array([left, right, left, right], dtype=float),
            np.array([left_dot, right_dot, left_dot, right_dot], dtype=float),
        )


    # Converte il campione generico dello scenario nel riferimento completo richiesto dai controllori Caracciolo in
    # coppia, includendo posa, velocità, accelerazioni, pseudovelocità e informazioni specifiche di posture,
    # trajectory tracking o path following.
    def make_reference(
        self,
        *,
        time: float,
        reference_mode: str = "trajectory",
        x: float = 0.0,
        y: float = 0.0,
        yaw: float = 0.0,
        v_x: float = 0.0,
        omega_z: float = 0.0,
        a_x: float = 0.0,
        alpha_z: float = 0.0,
        jerk_x: float = 0.0,
        wheel_theta: np.ndarray | None = None,
        wheel_omega: np.ndarray | None = None,
        wheel_alpha: np.ndarray | None = None,
        path_data: dict[str, Any],
    ) -> CaraccioloReferenceSample:
        """Build a reference starting from explicit chassis kinematics.

        This helper first computes the corresponding look-ahead output chain and
        then delegates to `make_output_reference()`.
        """
        d0 = float(self.config.physical.d0)
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        # Forward-map the body kinematics into the Caracciolo output
        # coordinates used by the reduced branch tooling.
        z = np.array([x + d0 * np.cos(yaw), y + d0 * np.sin(yaw)], dtype=float)
        z_dot = np.array([v_x * c, v_x * s], dtype=float)
        z_ddot = np.array(
            [
                a_x * c - v_x * omega_z * s,
                a_x * s + v_x * omega_z * c,
            ],
            dtype=float,
        )
        z_dddot = np.array(
            [
                jerk_x * c
                - 2.0 * a_x * omega_z * s
                - v_x * alpha_z * s
                - v_x * omega_z * omega_z * c,
                jerk_x * s
                + 2.0 * a_x * omega_z * c
                + v_x * alpha_z * c
                - v_x * omega_z * omega_z * s,
            ],
            dtype=float,
        )
        return self.make_output_reference(
            time=time,
            reference_mode=reference_mode,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            x=x,
            y=y,
            yaw=yaw,
            v_x=v_x,
            omega_z=omega_z,
            a_x=a_x,
            alpha_z=alpha_z,
            jerk_x=jerk_x,
            wheel_theta=wheel_theta,
            wheel_omega=wheel_omega,
            wheel_alpha=wheel_alpha,
            path_data=path_data,
        )

    # Costruisce il riferimento del punto di look-ahead a partire dal riferimento del corpo, calcolando posizione e
    # derivate necessarie alle leggi geometriche e alla diagnostica anche nel ramo a modello ridotto.
    def make_output_reference(
        self,
        *,
        time: float,
        reference_mode: str = "trajectory",
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
        z_dddot: np.ndarray,
        path_data: dict[str, Any],
        x: float | None = None,
        y: float | None = None,
        yaw: float | None = None,
        v_x: float | None = None,
        omega_z: float | None = None,
        a_x: float | None = None,
        alpha_z: float | None = None,
        jerk_x: float | None = None,
        wheel_theta: np.ndarray | None = None,
        wheel_omega: np.ndarray | None = None,
        wheel_alpha: np.ndarray | None = None,
    ) -> CaraccioloReferenceSample:
        """Build a reference directly from the output-space derivative chain."""
        reference = self.reference_manager.from_output_trajectory(
            time=time,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            reference_mode=reference_mode,
            path_data=dict(path_data),
            x=x,
            y=y,
            yaw=yaw,
            v_x=v_x,
            omega_z=omega_z,
            a_x=a_x,
            alpha_z=alpha_z,
            jerk_x=jerk_x,
        )
        # Optional wheel overrides let callers inject wheel-level references
        # explicitly instead of using the ones synthesized by the reference
        # manager from planar motion.
        if wheel_theta is not None:
            reference.wheel_theta[:] = np.asarray(wheel_theta, dtype=float)
        if wheel_omega is not None:
            reference.wheel_omega[:] = np.asarray(wheel_omega, dtype=float)
        if wheel_alpha is not None:
            reference.wheel_alpha[:] = np.asarray(wheel_alpha, dtype=float)
        return reference



    # Ricava dallo stato ridotto le grandezze da registrare durante la simulazione, come posa, velocità del corpo,
    # pseudovelocità, output di look-ahead e altri segnali necessari a metriche e grafici.
    def compute_signals(
        self, state: np.ndarray, reference: CaraccioloReferenceSample | None = None
    ) -> dict[str, np.ndarray]:
        """Return the look-ahead position used by the presentation plots."""
        del reference
        model_state = CaraccioloReducedState.from_vector(state)
        return {"lookahead_output": lookahead_output(model_state, self.plant_config)}




