# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Protected feedback-linearization controller for Caracciolo tasks.

The exact dynamic feedback linearization is defined on the look-ahead output
``z`` and is used for trajectory tracking and path following. For a fixed
posture, that same output-jerk map is not valid at the goal because the
longitudinal pseudo-velocity must converge to zero.  The posture branch
therefore uses the rob2 polar change of coordinates on the look-ahead point
``D`` and applies feedback linearization only to the internal pseudo-velocity
channels of the dynamically extended Caracciolo model.

The wrapper retained here provides only the mechanisms that are meaningful for
the valid FL tasks:

- reference rebuilding directly in the output space ``z``;
- path-progress governing near singular or ill-conditioned regions;
- safe fallback commands when the raw FL input leaves the valid operating set;
- a separate polar-posture branch that remains well defined at rest.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from scout_controllers.gains import require_gain
from scout_controllers.path_frenet import (
    ContinuousPathProjector,
    PathProjection,
    compute_frenet_errors,
    evaluate_path_geometry,
    frenet_diagnostics,
)
from scout_controllers.controllers.polar_posture import (
    PolarPostureController,
    PolarPostureGains,
)
from scout_model_caracciolo.controller_law import CaraccioloTrackingControllerLaw
from scout_model_caracciolo.control_step import CaraccioloExtendedFLControlStep
from scout_model_caracciolo.decoupling import decoupling_matrix
from scout_model_caracciolo.extended_fl_model_bridge import CaraccioloExtendedFLModelBridge
from scout_model_caracciolo.outputs import lookahead_acceleration, lookahead_output, lookahead_velocity
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.state import CaraccioloState
from scout_model_caracciolo.validity import evaluate_validity


# Memorizza lo stato del governor del path, usato per rallentare o avanzare il riferimento in modo continuo quando
# la linearizzazione si avvicina a condizioni critiche.
@dataclass
class _PathGovernorState:
    """Runtime state of the path-progress governor."""

    mode: str
    progress: float
    projected_progress: float
    rate: float
    accel: float


# Implementa il feedback linearization Caracciolo sul modello esteso: costruisce la catena del look-ahead, verifica
# la validità dell'inversione e calcola l'ingresso virtuale.
class FeedbackLinearizationCaraccioloController:
    """Feedback linearization for moving tasks with a polar posture branch.

    Moving tasks use input-output linearization of point ``D``. Posture
    regulation applies the polar outer loop before linearizing the
    pseudo-velocity channels.
    """

    _TASK_MODE_CODES = {
        "trajectory": 0.0,
        "posture": 1.0,
        "path_circle": 2.0,
        "path_figure8": 3.0,
    }

    # Inizializza `FeedbackLinearizationCaraccioloController` memorizzando i parametri di costruzione (model, gains)
    # e preparando cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(self, model: CaraccioloExtendedFLModelBridge, gains: dict[str, Any] | None = None) -> None:
        if gains is None:
            raise ValueError(f"{self.__class__.__name__} requires an explicit Caracciolo gains mapping")
        self.model = model
        self.gains = dict(gains)
        self._controller_name = self.__class__.__name__
        # Core input-output feedback-linearization map from the model package.
        self.law = CaraccioloTrackingControllerLaw(model.config)
        self.reference_manager = CaraccioloReferenceManager(model.config)
        self.lookahead = float(model.config.physical.d0)
        self._path_state: _PathGovernorState | None = None
        self._active_task_key: str | None = None
        self._path_projector = ContinuousPathProjector()
        self._last_path_projection: PathProjection | None = None
        self._last_path_frenet = None

        self.posture_lambda = require_gain(self.gains, "posture_lambda", self._controller_name)
        self.posture_k1 = require_gain(self.gains, "posture_k1", self._controller_name)
        self.posture_k2 = require_gain(self.gains, "posture_k2", self._controller_name)
        self.posture_hold_radius = require_gain(self.gains, "posture_hold_radius", self._controller_name)
        self.posture_hold_yaw = require_gain(self.gains, "posture_hold_yaw", self._controller_name)
        self.posture_max_eta1 = require_gain(self.gains, "posture_max_eta1", self._controller_name)
        self.posture_max_omega = require_gain(self.gains, "posture_max_omega", self._controller_name)
        self.k_posture_eta1 = require_gain(self.gains, "k_posture_eta1", self._controller_name)
        self.k_posture_xi = require_gain(self.gains, "k_posture_xi", self._controller_name)
        self.k_posture_eta2 = require_gain(self.gains, "k_posture_eta2", self._controller_name)
        self._polar_posture = PolarPostureController(
            PolarPostureGains(
                k1=self.posture_k1,
                k2=self.posture_k2,
                lambda2=self.posture_lambda,
                hold_radius=self.posture_hold_radius,
                hold_yaw=self.posture_hold_yaw,
                max_v=self.posture_max_eta1,
                max_omega=self.posture_max_omega,
            )
        )

    # Azzera la memoria interna di `FeedbackLinearizationCaraccioloController` prima di un nuovo esperimento,
    # evitando che cache, progressi o stime del run precedente influenzino il successivo.
    def reset(self) -> None:
        self.reference_manager.reset()
        self._path_state = None
        self._active_task_key = None
        self._path_projector.reset()
        self._last_path_projection = None
        self._last_path_frenet = None

    # Estrae e valida un dato obbligatorio (path_data, key) usato nella feedback linearization Caracciolo sul
    # modello dinamicamente esteso, sollevando un errore esplicito quando il valore manca o non ha il formato
    # atteso.
    @staticmethod
    def _require_path_value(path_data: dict[str, Any], key: str, *, context: str) -> Any:
        if key not in path_data:
            raise KeyError(f"{context} requires path_data['{key}']")
        return path_data[key]

    # Estrae e valida un dato obbligatorio (reference) usato nella feedback linearization Caracciolo sul modello
    # dinamicamente esteso, sollevando un errore esplicito quando il valore manca o non ha il formato atteso.
    @staticmethod
    def _require_caracciolo_reference(reference: CaraccioloReferenceSample) -> CaraccioloReferenceSample:
        if not isinstance(reference, CaraccioloReferenceSample):
            raise TypeError("FeedbackLinearizationCaraccioloController requires a CaraccioloReferenceSample")
        return reference

    # Riduce la descrizione del task a una chiave stabile per riconoscere cambi di scenario e reimpostare
    # correttamente lo stato interno del controller.
    def _task_key(self, reference: CaraccioloReferenceSample) -> str:
        if reference.path_data.get("task_kind") == "posture":
            return "posture"
        if str(reference.reference_mode) == "path":
            path_kind = str(
                self._require_path_value(
                    reference.path_data,
                    "path_kind",
                    context="Caracciolo FL task selection",
                )
            )
            return f"path:{path_kind}"
        return "trajectory"

    # Azzera governor e memoria del riferimento quando cambia task, evitando che lo stato interno del precedente
    # scenario alteri il nuovo controllo.
    def _reset_task_state_if_needed(self, task_key: str) -> None:
        if task_key == self._active_task_key:
            return
        self._path_state = None
        self._path_projector.reset()
        self._last_path_projection = None
        self._last_path_frenet = None
        self._active_task_key = task_key

    # Calcola il fattore con cui rallentare il progresso sul path in base alla validità numerica e dinamica della
    # linearizzazione.
    def _governor_scale(self, state: np.ndarray) -> float:
        """Scale down path progress near FL singular/ill-conditioned regions.

        The exact FL map becomes fragile when `eta1` approaches its lower bound
        or when the decoupling matrix gets poorly conditioned. Instead of
        abruptly switching off path tracking, the governor reduces only the
        progress rate along the path.
        """
        car_state = CaraccioloState.from_vector(state)
        alpha = decoupling_matrix(car_state, self.model.config)
        cond = float(np.linalg.cond(alpha))
        eta1_abs = abs(float(car_state.eta1))
        eta1_min = float(self.model.config.fl.eta1_min)
        eta1_soft = max(require_gain(self.gains, "governor_eta1_soft", self._controller_name), eta1_min + 1.0e-6)
        cond_hard = float(self.model.config.fl.max_condition_number)
        cond_soft = min(require_gain(self.gains, "governor_condition_soft", self._controller_name), cond_hard - 1.0)
        min_scale = require_gain(self.gains, "governor_scale_min", self._controller_name)

        scale_eta = np.clip((eta1_abs - eta1_min) / max(eta1_soft - eta1_min, 1.0e-6), 0.0, 1.0)
        if not np.isfinite(cond):
            scale_cond = 0.0
        elif cond <= cond_soft:
            scale_cond = 1.0
        elif cond >= cond_hard:
            scale_cond = 0.0
        else:
            scale_cond = (cond_hard - cond) / max(cond_hard - cond_soft, 1.0e-6)
        return float(max(min_scale, min(scale_eta, scale_cond)))

    # Ricostruisce un riferimento Caracciolo completo a partire dalla catena desiderata del punto di look-ahead,
    # includendo posa e velocità del corpo coerenti.
    def _make_reference_from_output(
        self,
        *,
        time: float,
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
        z_dddot: np.ndarray,
        reference_mode: str,
        path_data: dict[str, Any],
        pose: np.ndarray | None = None,
        body: np.ndarray | None = None,
        body_dot: np.ndarray | None = None,
    ) -> CaraccioloReferenceSample:
        """Rebuild a Caracciolo reference sample from output-space derivatives.

        This is the key utility that lets the FL wrapper work directly in the
        look-ahead output `z` while still producing a reference object in the
        same format expected by the rest of the controller stack.
        """
        kwargs: dict[str, Any] = {}
        if pose is not None and body is not None and body_dot is not None:
            pose = np.asarray(pose, dtype=float).reshape(3)
            body = np.asarray(body, dtype=float).reshape(2)
            body_dot = np.asarray(body_dot, dtype=float).reshape(2)
            kwargs = {
                "x": float(pose[0]),
                "y": float(pose[1]),
                "yaw": float(pose[2]),
                "v_x": float(body[0]),
                "omega_z": float(body[1]),
                "a_x": float(body_dot[0]),
                "alpha_z": float(body_dot[1]),
            }
        return self.reference_manager.from_output_trajectory(
            time=float(time),
            z=np.asarray(z, dtype=float),
            z_dot=np.asarray(z_dot, dtype=float),
            z_ddot=np.asarray(z_ddot, dtype=float),
            z_dddot=np.asarray(z_dddot, dtype=float),
            reference_mode=reference_mode,
            path_data=path_data,
            **kwargs,
        )


    # Costruisce il riferimento FL locale per path following proiettando il rover sul percorso e applicando il
    # governor all'avanzamento.
    def _path_reference(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> tuple[CaraccioloReferenceSample, float]:
        del t
        # Path tracking in the FL branch is built directly in output space:
        # project the current output onto the path, govern the progress rate,
        # then reconstruct the full reference chain `z, z_dot, z_ddot, z_dddot`.
        path_data = dict(reference.path_data)
        path_kind = str(self._require_path_value(path_data, "path_kind", context="Caracciolo FL path reference"))
        mode = f"path_{path_kind}"
        nominal_progress = float(self._require_path_value(path_data, "progress", context="Caracciolo FL path reference"))
        anchor = nominal_progress
        if self._path_state is not None and self._path_state.mode == mode:
            anchor = float(self._path_state.projected_progress)

        z_now = lookahead_output(state, self.model.config)
        projection = self._path_projector.project(
            z_now,
            path_data,
            nominal_progress=anchor,
        )
        projected_progress = projection.progress
        self._last_path_projection = projection
        car_state = CaraccioloState.from_vector(state)
        self._last_path_frenet = compute_frenet_errors(
            z_now,
            car_state.theta,
            projection,
            path_data,
        )

        # Valuta la geometria del path al parametro richiesto e restituisce posizione e derivate necessarie alla
        # costruzione del riferimento FL.
        def geometry_fn(s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            geometry = evaluate_path_geometry(path_data, s)
            return geometry.point, geometry.d1, geometry.d2, geometry.d3

        # The FL branch directly controls the output z. Using the scenario
        # lookahead distance here would advance the z-reference along the path
        # by one extra preview length, effectively double-counting the output
        # offset and biasing circular path tracking.
        progress_ref = projected_progress

        governor_scale = self._governor_scale(state)
        nominal_rate = abs(
            float(self._require_path_value(path_data, "progress_rate", context="Caracciolo FL path reference"))
        )
        target_rate = governor_scale * nominal_rate
        prev_rate = 0.0 if self._path_state is None or self._path_state.mode != mode else float(self._path_state.rate)
        prev_accel = 0.0 if self._path_state is None or self._path_state.mode != mode else float(self._path_state.accel)
        if dt > 0.0:
            progress_accel = (target_rate - prev_rate) / dt
            progress_jerk = (progress_accel - prev_accel) / dt
        else:
            progress_accel = 0.0
            progress_jerk = 0.0

        pos, d1, d2, d3 = geometry_fn(progress_ref)
        z_dot = d1 * target_rate
        z_ddot = d2 * target_rate * target_rate + d1 * progress_accel
        z_dddot = d3 * target_rate**3 + 3.0 * d2 * target_rate * progress_accel + d1 * progress_jerk

        # Persist the governor state so the next projection stays continuous
        # across time instead of jumping between unrelated path branches.
        self._path_state = _PathGovernorState(
            mode=mode,
            progress=float(progress_ref),
            projected_progress=float(projected_progress),
            rate=float(target_rate),
            accel=float(progress_accel),
        )
        path_data.update(
            {
                "tracking_kind": "path",
                "projected_progress": float(projected_progress),
                "progress": float(progress_ref),
                "progress_rate": float(target_rate),
                "progress_accel": float(progress_accel),
                "fl_preview_distance_applied": 0.0,
            }
        )
        tracking_ref = self._make_reference_from_output(
            time=reference.time,
            z=pos,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            reference_mode="path",
            path_data=path_data,
        )
        return tracking_ref, governor_scale

    # Calcola il risultato di `_polar_posture_result` a partire da car_state, reference nell'ambito della feedback
    # linearization Caracciolo sul modello dinamicamente esteso, restituendo la quantità intermedia usata dai
    # passaggi successivi del file.
    def _polar_posture_result(
        self,
        car_state: CaraccioloState,
        reference: CaraccioloReferenceSample,
    ):
        """Evaluate the rob2 polar posture law on Caracciolo's point D."""
        d0 = float(self.model.config.physical.d0)
        return self._polar_posture.evaluate(
            np.array([z[0], z[1], car_state.theta], dtype=float),
            np.array([reference.z[0], reference.z[1], reference.yaw], dtype=float),
            np.array([car_state.eta1, -car_state.eta2 / max(d0, 1.0e-9)], dtype=float),
        )

    # Gestisce la postura nel ramo FL senza usare l'inversione singolare a velocità nulla: converte la legge polare
    # in un comando sicuro del modello esteso.
    def _posture_control_step(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
    ) -> CaraccioloExtendedFLControlStep:
        """Posture branch: polar coordinates plus FL of the eta channels.

        This is intentionally not the output-jerk inversion of the point D.
        The point-D FL map is singular at eta1=0, which is exactly the target
        of posture regulation.  For a fixed posture, the polar law produces a
        desired body command, then the dynamic extension linearizes the
        pseudo-velocity channels eta1, eta2.  This branch remains meaningful at
        rest because it never divides by eta1.
        """
        del dt
        car_state = CaraccioloState.from_vector(state)
        result = self._polar_posture_result(car_state, reference)
        d0 = float(self.model.config.physical.d0)

        body_cmd = np.asarray(result.body_command, dtype=float).reshape(2)
        body_cmd_dot = np.asarray(result.body_command_dot, dtype=float).reshape(2)
        eta_des = np.array([body_cmd[0], -d0 * body_cmd[1]], dtype=float)
        eta_des_dot = np.array([body_cmd_dot[0], -d0 * body_cmd_dot[1]], dtype=float)
        eta = np.array([car_state.eta1, car_state.eta2], dtype=float)

        v1 = self.k_posture_xi * (eta_des_dot[0] - car_state.xi) + self.k_posture_eta1 * (eta_des[0] - eta[0])
        v2 = eta_des_dot[1] + self.k_posture_eta2 * (eta_des[1] - eta[1])
        raw_virtual_input = np.array([v1, v2], dtype=float)
        limit = np.asarray(self.model.config.fl.max_virtual_input, dtype=float)
        virtual_input = np.clip(raw_virtual_input, -limit, limit)

        wheel_omega_ref, _ = self.model.body_to_wheel_reference(
            float(body_cmd[0]),
            float(body_cmd[1]),
            float(body_cmd_dot[0]),
            float(body_cmd_dot[1]),
        )

        z = lookahead_output(car_state, self.model.config)
        diagnostics: dict[str, np.ndarray] = {
            "tracking_reference_pose": np.array([reference.x, reference.y, reference.yaw], dtype=float),
            "tracking_reference_z": np.asarray(reference.z, dtype=float).copy(),
        }

        return CaraccioloExtendedFLControlStep(
            virtual_input=virtual_input.copy(),
            wheel_omega_ref=wheel_omega_ref.copy(),
            diagnostics=diagnostics,
        )

    # Seleziona e costruisce la catena di riferimento da seguire in base al task, distinguendo traiettoria
    # temporale, path governato e postura.
    def _build_tracking_reference(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> tuple[CaraccioloReferenceSample, str, float]:
        task_key = self._task_key(reference)
        self._reset_task_state_if_needed(task_key)
        if task_key.startswith("path:"):
            tracking_ref, governor_scale = self._path_reference(state, reference, dt, t)
            path_kind = str(self._require_path_value(reference.path_data, "path_kind", context="Caracciolo FL task mode"))
            return tracking_ref, f"path_{path_kind}", governor_scale
        return reference, "trajectory", 1.0

    # Genera un ingresso virtuale di fallback limitato quando la matrice di disaccoppiamento è mal condizionata o il
    # punto operativo non è valido per l'inversione esatta.
    def _safe_virtual_input(
        self,
        state: np.ndarray,
        tracking_ref: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Fallback virtual input used when exact FL is not admissible.

        This command is deliberately simpler and more conservative than the
        exact dynamic feedback inversion. Its goal is to keep the state inside
        a recoverable region rather than to preserve exact linearized tracking.
        """
        car_state = CaraccioloState.from_vector(state)
        eta1_min = float(self.model.config.fl.eta1_min)
        is_path_task = str(tracking_ref.reference_mode) == "path" or (
            "tracking_kind" in tracking_ref.path_data and str(tracking_ref.path_data["tracking_kind"]) == "path"
        )
        if is_path_task:
            eta1_floor = require_gain(self.gains, "path_fallback_eta1_floor", self._controller_name)
            eta1_margin = require_gain(self.gains, "path_fallback_eta1_margin", self._controller_name)
            eta1_cap = require_gain(self.gains, "path_fallback_eta1_cap", self._controller_name)
            eta1_gain = require_gain(self.gains, "path_fallback_eta1_gain", self._controller_name)
            xi_gain = require_gain(self.gains, "path_fallback_xi_gain", self._controller_name)
            eta1_target = max(eta1_floor, min(eta1_cap, abs(float(tracking_ref.v_x)) + eta1_margin))
        else:
            eta1_gain = require_gain(self.gains, "fallback_eta1_gain", self._controller_name)
            xi_gain = require_gain(self.gains, "fallback_xi_gain", self._controller_name)
            eta1_target = max(eta1_min * 1.5, min(0.25, abs(float(tracking_ref.v_x)) + 0.05))

        xi_target = eta1_gain * (eta1_target - float(car_state.eta1))
        eta2_target = -self.lookahead * float(tracking_ref.omega_z)
        eta2_dot_target = -self.lookahead * float(tracking_ref.alpha_z)
        v1 = xi_gain * (xi_target - float(car_state.xi))
        v2 = eta2_dot_target + require_gain(self.gains, "fallback_eta2_gain", self._controller_name) * (
            eta2_target - float(car_state.eta2)
        )
        z = lookahead_output(car_state, self.model.config)
        z_dot = lookahead_velocity(car_state)
        z_ddot = lookahead_acceleration(car_state, self.model.config)
        e = np.asarray(tracking_ref.z, dtype=float) - z
        e_dot = np.asarray(tracking_ref.z_dot, dtype=float) - z_dot
        e_ddot = np.asarray(tracking_ref.z_ddot, dtype=float) - z_ddot
        raw_virtual_input = np.array([v1, v2], dtype=float)
        limit = np.asarray(self.model.config.fl.max_virtual_input, dtype=float)
        clipped_virtual_input = np.clip(raw_virtual_input, -limit, limit)
        clipped = not np.allclose(clipped_virtual_input, raw_virtual_input)
        return clipped_virtual_input, e, e_dot, e_ddot, clipped

    # Esegue un passo FL completo: costruisce il riferimento, calcola jerk desiderato, verifica la validità, risolve
    # il feedback dinamico o usa il fallback e produce le diagnostiche.
    def update(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> CaraccioloExtendedFLControlStep:
        """Compute one protected FL step.

        Moving references use the exact output-jerk FL map.  A fixed posture
        uses the dedicated polar + eta-channel branch because the point-D FL
        map is singular at the desired rest condition eta1=0.
        """
        car_ref = self._require_caracciolo_reference(reference)
        if car_ref.path_data.get("task_kind") == "posture":
            return self._posture_control_step(state, car_ref, dt)
        tracking_ref, task_mode, _ = self._build_tracking_reference(state, car_ref, dt, t)

        try:
            result = self.law.compute(state, tracking_ref)
            raw_virtual_input = result.virtual_input.copy()
            validity = evaluate_validity(state, raw_virtual_input, self.model.config)
            if not validity.valid:
                reasons = ",".join(validity.reasons) if validity.reasons else "invalid_decoupling_region"
                raise ValueError(reasons)
            limit = np.asarray(self.model.config.fl.max_virtual_input, dtype=float)
            virtual_input = np.clip(raw_virtual_input, -limit, limit)
        except ValueError:
            virtual_input, _, _, _, _ = self._safe_virtual_input(state, tracking_ref)

        tracking_pose = np.array([tracking_ref.x, tracking_ref.y, tracking_ref.yaw], dtype=float)
        tracking_body = np.array([tracking_ref.v_x, tracking_ref.omega_z], dtype=float)
        tracking_body_dot = np.array([tracking_ref.a_x, tracking_ref.alpha_z], dtype=float)
        tracking_z = np.asarray(tracking_ref.z, dtype=float)

        wheel_omega_ref, _ = self.model.body_to_wheel_reference(
            float(tracking_body[0]),
            float(tracking_body[1]),
            float(tracking_body_dot[0]),
            float(tracking_body_dot[1]),
        )

        diagnostics: dict[str, np.ndarray] = {
            "tracking_reference_pose": tracking_pose.copy(),
            "tracking_reference_z": tracking_z.copy(),
        }
        if task_mode.startswith("path_") and self._last_path_projection is not None and self._last_path_frenet is not None:
            diagnostics.update(frenet_diagnostics(self._last_path_frenet, self._last_path_projection))

        return CaraccioloExtendedFLControlStep(
            virtual_input=virtual_input.copy(),
            wheel_omega_ref=wheel_omega_ref.copy(),
            diagnostics=diagnostics,
        )
