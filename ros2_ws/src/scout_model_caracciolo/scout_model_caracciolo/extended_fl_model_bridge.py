# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Bridge between Caracciolo FL controllers, references and the extended plant.

This module is the orchestration layer for the six-state Caracciolo branch. It
does not define the FL equations themselves; instead it is responsible for:

- owning the extended plant instance;
- building references in the format expected by the controller stack;
- converting between body-level and wheel-level views;
- integrating one control step on the plant;
- exporting high-signal diagnostics for logs and analysis.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.control_step import CaraccioloExtendedFLControlStep
from scout_model_caracciolo.initial_state import common_initial_state_from_reference
from scout_model_caracciolo.outputs import lookahead_output
from scout_model_caracciolo.plant import CaraccioloPlant
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.state import CaraccioloState


# Fa da adattatore tra il simulatore generico e il modello Caracciolo esteso usato dal feedback linearization.
# Centralizza stato a 6 variabili, riferimento, dinamica, integrazione e conversioni verso segnali fisici e
# diagnostici.
class CaraccioloExtendedFLModelBridge:
    """Bridge for the extended six-state plant used by feedback linearization.

    The bridge supports separating controller/reference parameters (`config`)
    from the actual plant parameters (`plant_config`) and optional terrain
    coefficients (`terrain_mu`, `terrain_f_r`). This lets the FL branch be run
    under nominal, PC1, and PC2 profiles while keeping the controller-side
    dynamic feedback unchanged.
    """

    # Memorizza la configurazione del modello e inizializza le variabili ausiliarie del bridge, in particolare quelle
    # necessarie a mantenere continuità nei riferimenti e nei calcoli lungo la simulazione.
    def __init__(
        self,
        config: CaraccioloConfig | None = None,
        *,
        plant_config: CaraccioloConfig | None = None,
        terrain_mu: float = 0.0,
        terrain_f_r: float = 0.0,
    ) -> None:
        """Create the bridge with optional plant/controller parameter split.

        `config` is the controller/reference-side configuration.
        `plant_config` can be different to emulate plant/controller mismatch
        while keeping the same FL-side logic.
        """
        self.config = load_config() if config is None else config
        self.plant_config = self.config if plant_config is None else plant_config
        self.terrain_mu = float(terrain_mu)
        self.terrain_f_r = float(terrain_f_r)
        if self.terrain_mu < 0.0:
            raise ValueError("terrain_mu must be nonnegative for Caracciolo FL plant")
        if self.terrain_f_r < 0.0:
            raise ValueError("terrain_f_r must be nonnegative for Caracciolo FL plant")
        self.plant = CaraccioloPlant(
            self.config,
            plant_config=self.plant_config,
            terrain_mu=self.terrain_mu,
            terrain_f_r=self.terrain_f_r,
        )
        self.reference_manager = CaraccioloReferenceManager(self.config)

    # Restituisce lo stato esteso iniziale nullo nel formato previsto dal modello FL, così il simulatore dispone
    # sempre di un vettore con dimensione e ordinamento coerenti.
    def default_state(self) -> np.ndarray:
        """Return the plant default state in canonical vector form."""
        return self.plant.default_state().as_vector()

    @staticmethod
    # Legge in modo sicuro un valore opzionale dalla struttura dati del path, restituendo un default quando la chiave
    # non è disponibile. Serve a uniformare scenari di trajectory tracking e path following senza duplicare controlli.
    def _path_value(path_data: dict[str, Any], key: str) -> Any:
        """Fetch a required path-metadata field with a clear error message."""
        if key not in path_data:
            raise KeyError(f"Caracciolo FL reference is missing required path_data['{key}']")
        return path_data[key]

    # Costruisce lo stato iniziale del modello esteso a partire dal riferimento del primo istante, inizializzando posa
    # e variabili dinamiche in modo compatibile con il riferimento imposto al feedback linearization.
    def initial_state_from_reference(self, reference: CaraccioloReferenceSample) -> np.ndarray:
        """Build the extended state from the shared physical initial condition."""
        path_data = dict(reference.path_data)
        common = common_initial_state_from_reference(
            reference,
            path_data,
            d0=float(self.plant_config.physical.d0),
        )
        if common is not None:
            eta1 = float(common.eta1)
            pose = np.asarray(common.pose, dtype=float)
            eta2 = float(common.eta2)
            xi = float(common.xi)
        else:
            if path_data.get("task_kind") == "posture":
                return self.default_state()
            pose = np.array(
                [
                    float(reference.x) + float(self._path_value(path_data, "initial_offset_x")),
                    float(reference.y) + float(self._path_value(path_data, "initial_offset_y")),
                    float(reference.yaw) + float(self._path_value(path_data, "initial_offset_yaw")),
                ],
                dtype=float,
            )
            eta1 = float(reference.v_x) + float(self._path_value(path_data, "initial_offset_eta1"))
            eta2 = -self.plant_config.physical.d0 * float(reference.omega_z) + float(
                self._path_value(path_data, "initial_offset_eta2")
            )
            xi = float(reference.a_x) + float(self._path_value(path_data, "initial_offset_xi"))

        if str(reference.reference_mode) == "path":
            eta1_bootstrap = max(
                1.2 * float(self.plant_config.fl.eta1_min),
                float(self.plant_config.fl.eta1_min) + 1.0e-3,
            )
            if abs(eta1) < eta1_bootstrap:
                eta1 = np.copysign(eta1_bootstrap, eta1 if abs(eta1) > 1.0e-9 else 1.0)
        return CaraccioloState(
            X=float(pose[0]),
            Y=float(pose[1]),
            theta=float(pose[2]),
            eta1=float(eta1),
            eta2=float(eta2),
            xi=float(xi),
        ).as_vector()

    # Reimposta le variabili interne che devono ripartire da zero a ogni nuovo esperimento, evitando che informazioni
    # temporali o geometriche di una simulazione precedente influenzino quella successiva.
    def reset_runtime_state(self, state: np.ndarray | None = None) -> None:
        """Reset bridge-side runtime memory.

        The plant itself is memoryless here; the stateful part that matters is
        the reference-manager heading continuity cache.
        """
        self.reference_manager.reset()

    # Calcola la derivata dello stato esteso applicando l'ingresso virtuale del feedback linearization e i parametri
    # del plant. È la funzione continua che descrive la dinamica effettivamente integrata dal bridge.
    def state_derivative(self, state: np.ndarray, virtual_input: np.ndarray) -> np.ndarray:
        """Delegate state-derivative evaluation to the extended plant."""
        return self.plant.derivative(state, virtual_input)

    # Estrae l'ingresso virtuale dal `CaraccioloExtendedFLControlStep` e integra `state_derivative` per un intervallo
    # `dt`, ottenendo il nuovo stato del plant da restituire al simulatore.
    def integrate_control_step(self, state: np.ndarray, step: CaraccioloExtendedFLControlStep, dt: float) -> np.ndarray:
        """Advance the plant by one RK4 step using the FL virtual input."""
        virtual_input = getattr(step, "virtual_input", None)
        if virtual_input is None:
            raise ValueError("Caracciolo FL control step must expose virtual_input explicitly")
        return self.plant.step_rk4(state, virtual_input, dt).as_vector()

    # Estrae le prime tre componenti dello stato esteso come posa [x, y, theta], permettendo al simulatore di trattare
    # il modello FL come gli altri modelli nonostante abbia stati interni aggiuntivi.
    def pose_from_state(self, state: np.ndarray) -> np.ndarray:
        """Extract `[X, Y, theta]` from the full state vector."""
        car_state = CaraccioloState.from_vector(state)
        return car_state.pose.copy()

    # Ricostruisce dal vettore di stato esteso le grandezze cinematiche del corpo, in particolare velocità lineare e
    # yaw rate, necessarie per confronti, riferimenti ruota e diagnostiche.
    def body_from_state(self, state: np.ndarray) -> np.ndarray:
        """Return the bridge body view `[v_x, omega_z]`.

        Internally the Caracciolo state stores `eta2 = -d0 * omega_z`, so the
        yaw rate is reconstructed from that pseudo-velocity coordinate.
        """
        car_state = CaraccioloState.from_vector(state)
        omega_z = -car_state.eta2 / self.plant_config.physical.d0
        return np.array([car_state.eta1, omega_z], dtype=float)

    # Trasforma il riferimento cinematico del corpo nelle quattro velocità ruota equivalenti secondo la geometria del
    # rover. Questi valori servono soprattutto a mantenere coerenti log e confronti con gli altri controllori.
    def body_to_wheel_reference(
        self,
        v_ref: float,
        omega_ref: float,
        a_ref: float = 0.0,
        alpha_ref: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert body-level planar references into 4-wheel angular references.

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


    # Converte il riferimento generico dello scenario nella struttura completa richiesta dal ramo FL, aggiungendo le
    # quantità del punto di look-ahead e gestendo in modo uniforme posture, trajectory tracking e path following.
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
        # coordinates used by the FL controller.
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

    # Costruisce la catena di riferimento dell'output controllato z e delle sue derivate fino al jerk a partire dal
    # riferimento del corpo. Questa è la catena usata direttamente dalla legge di tracking e dalla linearizzazione
    # input-output.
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



    # Ricava dallo stato le grandezze da registrare durante la simulazione, come posa, velocità del corpo, output di
    # look-ahead e altri segnali interni necessari a grafici e diagnostica del ramo FL.
    def compute_signals(
        self, state: np.ndarray, reference: CaraccioloReferenceSample | None = None
    ) -> dict[str, np.ndarray]:
        """Return the look-ahead position used by the presentation plots."""
        del reference
        model_state = CaraccioloState.from_vector(state)
        return {"lookahead_output": lookahead_output(model_state, self.plant_config)}




