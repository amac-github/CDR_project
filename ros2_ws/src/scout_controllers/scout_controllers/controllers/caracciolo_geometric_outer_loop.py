# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Geometric outer-loop utilities shared by the Caracciolo controllers.

This file sits between reference generation and the inner controller of the
Caracciolo branch. Its job is to convert high-level tasks
(`trajectory`, `path`, `posture`) into smooth body-level commands
`[v_x, omega_z]` together with their first derivatives.

The key modeling choice is that the tracking laws are written around the
Caracciolo look-ahead output `z`, not directly around the chassis center.
That keeps the outer loop consistent with the relative-degree / feedback
linearization structure documented in `scout_model_caracciolo`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle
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
    PolarPostureResult,
)
from scout_model_caracciolo.outputs import lookahead_output
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.state import CaraccioloReducedState, CaraccioloState


# The outer-loop only needs the kinematic quantities common to both the
# reduced and extended Caracciolo state views.
CaraccioloKinematicState = CaraccioloReducedState | CaraccioloState


# Implementa l'outer loop comune dei controllori Caracciolo: trasforma errori di postura, traiettoria o path in
# riferimenti di velocità e accelerazione del corpo.
class CaraccioloGeometricOuterLoopBase:
    """Shared geometric outer-loop logic for Caracciolo controllers.

    This base intentionally stays at the kinematic/reduced geometry level:
    it produces smooth body commands `[v_x, omega_z]` and their derivatives,
    but it does not decide how those commands are actuated. Controllers built
    on the reduced torque-level model and controllers built on the extended FL
    plant can therefore reuse the same task-law layer without mixing their
    inner-loop architectures.
    """

    # Inizializza `CaraccioloGeometricOuterLoopBase` memorizzando i parametri di costruzione (model, gains) e
    # preparando cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        if gains is None:
            raise ValueError(f"{self.__class__.__name__} requires an explicit Caracciolo gains mapping")
        self.model = model
        self.gains = dict(gains)
        controller_name = self.__class__.__name__
        self.reference_manager = CaraccioloReferenceManager(model.config)
        # `lookahead = d0` is the defining geometric offset of the Caracciolo
        # output point: all task-space laws in this file are written around it.
        self.lookahead = float(model.config.physical.d0)
        # Tracking gains for generic moving references in look-ahead space.
        self.max_eta1 = require_gain(self.gains, "max_eta1", controller_name)
        self.max_omega = require_gain(self.gains, "max_omega", controller_name)
        self.lambda_track_x = require_gain(self.gains, "lambda_track_x", controller_name)
        self.lambda_track_y = require_gain(self.gains, "lambda_track_y", controller_name)
        self.lambda_track_yaw = require_gain(self.gains, "lambda_track_yaw", controller_name)
        # Path-following gains: tangent progress, lateral convergence, heading alignment.
        self.k_path_tangent = require_gain(self.gains, "k_path_tangent", controller_name)
        self.k_path_lateral = require_gain(self.gains, "k_path_lateral", controller_name)
        self.k_path_heading = require_gain(self.gains, "k_path_heading", controller_name)
        self.path_speed_epsilon = require_gain(self.gains, "path_speed_epsilon", controller_name)
        # One shared rob2 polar posture law is used by both Caracciolo and
        # Trojnacki.  In this branch it acts on the unicycle-equivalent point D;
        # its target is obtained from the desired chassis pose.
        self.posture_lambda = require_gain(self.gains, "posture_lambda", controller_name)
        self.posture_k1 = require_gain(self.gains, "posture_k1", controller_name)
        self.posture_k2 = require_gain(self.gains, "posture_k2", controller_name)
        self.posture_hold_radius = require_gain(self.gains, "posture_hold_radius", controller_name)
        self.posture_hold_yaw = require_gain(self.gains, "posture_hold_yaw", controller_name)
        self._polar_posture = PolarPostureController(
            PolarPostureGains(
                k1=self.posture_k1,
                k2=self.posture_k2,
                lambda2=self.posture_lambda,
                hold_radius=self.posture_hold_radius,
                hold_yaw=self.posture_hold_yaw,
                max_v=self.max_eta1,
                max_omega=self.max_omega,
            )
        )
        self._path_progress_hint: float | None = None
        self._path_projector = ContinuousPathProjector()
        self._last_path_projection: PathProjection | None = None
        self._last_path_frenet = None

    # Azzera la memoria interna di `CaraccioloGeometricOuterLoopBase` prima di un nuovo esperimento, evitando che
    # cache, progressi o stime del run precedente influenzino il successivo.
    def reset(self) -> None:
        """Reset reference-manager and controller-side integration buffers."""
        self.reference_manager.reset()
        self._path_progress_hint = None
        self._path_projector.reset()
        self._last_path_projection = None
        self._last_path_frenet = None



    # Calcola il risultato di `_sinc` a partire da x nell'ambito della outer loop geometrico comune ai controllori
    # Caracciolo, restituendo la quantità intermedia usata dai passaggi successivi del file.
    @staticmethod
    def _sinc(x: float) -> float:
        """Numerically safe `sin(x) / x`."""
        x = float(x)
        if abs(x) <= 1.0e-6:
            return 1.0 - (x * x) / 6.0
        return float(np.sin(x) / x)

    # Calcola il risultato di `_dsinc` a partire da x nell'ambito della outer loop geometrico comune ai controllori
    # Caracciolo, restituendo la quantità intermedia usata dai passaggi successivi del file.
    @staticmethod
    def _dsinc(x: float) -> float:
        """Derivative of `sinc(x)` with a small-angle expansion near zero."""
        x = float(x)
        if abs(x) <= 1.0e-6:
            return -x / 3.0
        return float((x * np.cos(x) - np.sin(x)) / (x * x))


    # Estrae e valida un dato obbligatorio (path_data, key) usato nella outer loop geometrico comune ai controllori
    # Caracciolo, sollevando un errore esplicito quando il valore manca o non ha il formato atteso.
    @staticmethod
    def _require_path_value(path_data: dict[str, Any], key: str, *, context: str) -> Any:
        """Fetch a mandatory path parameter with a context-rich error message."""
        if key not in path_data:
            raise KeyError(f"{context} requires path_data['{key}']")
        return path_data[key]

    # Estrae e valida un dato obbligatorio (reference) usato nella outer loop geometrico comune ai controllori
    # Caracciolo, sollevando un errore esplicito quando il valore manca o non ha il formato atteso.
    @staticmethod
    def _require_caracciolo_reference(reference: CaraccioloReferenceSample) -> CaraccioloReferenceSample:
        """Enforce the reference type expected by the Caracciolo controllers."""
        if not isinstance(reference, CaraccioloReferenceSample):
            raise TypeError("Caracciolo controllers require a CaraccioloReferenceSample")
        return reference


    # Calcola posizione e velocità del punto di look-ahead a partire dallo stato ridotto, usando lo stesso output
    # controllato definito dal modello Caracciolo.
    def _lookahead_state(self, car_state: CaraccioloKinematicState) -> tuple[np.ndarray, float, float]:
        """Return look-ahead output position and equivalent body signals.

        For the Caracciolo model the outer loop reasons about the output point
        `z`, while the corresponding longitudinal speed and yaw rate are
        recovered as `eta1` and `-eta2 / d0`.
        """
        z = lookahead_output(car_state, self.model.config)
        d0 = float(self.model.config.physical.d0)
        v = float(car_state.eta1)
        omega = -float(car_state.eta2) / max(d0, 1.0e-9)
        return z, v, omega

    # Esprime nel body frame l'errore tra look-ahead attuale e desiderato, separando componente longitudinale,
    # laterale e heading error.
    def _lookahead_body_error(
        self,
        car_state: CaraccioloKinematicState,
        z_ref: np.ndarray,
        yaw_ref: float,
    ) -> np.ndarray:
        """Look-ahead tracking error written in the body frame."""
        z, _, _ = self._lookahead_state(car_state)
        dz = np.asarray(z_ref, dtype=float) - z
        c = float(np.cos(car_state.theta))
        s = float(np.sin(car_state.theta))
        e1 = c * dz[0] + s * dz[1]
        e2 = -s * dz[0] + c * dz[1]
        e3 = normalize_angle(float(yaw_ref) - float(car_state.theta))
        return np.array([e1, e2, e3], dtype=float)


    # Ricava le derivate degli errori di tracking dai segnali cinematici correnti e di riferimento, necessarie per
    # produrre anche accelerazioni feedforward coerenti.
    def _tracking_error_rates_from_signals(
        self,
        car_state: CaraccioloKinematicState,
        pose_error: np.ndarray,
        body_ref: np.ndarray,
    ) -> np.ndarray:
        """Time derivative of the body-frame tracking errors.

        These are the standard nonholonomic error dynamics written in the frame
        attached to the current vehicle heading.
        """
        e1, e2, e3 = np.asarray(pose_error, dtype=float)
        d0 = float(self.model.config.physical.d0)
        v = float(car_state.eta1)
        omega = -float(car_state.eta2) / max(d0, 1.0e-9)
        body_ref = np.asarray(body_ref, dtype=float).reshape(2)
        v_ref = float(body_ref[0])
        omega_ref = float(body_ref[1])
        return np.array(
            [
                omega * e2 - v + v_ref * np.cos(e3),
                -omega * e1 + v_ref * np.sin(e3),
                omega_ref - omega,
            ],
            dtype=float,
        )

    # Costruisce velocità e yaw rate corretti per trajectory tracking combinando feedforward del riferimento e
    # feedback sugli errori nel body frame.
    def _trajectory_body_command_from_signals(
        self,
        car_state: CaraccioloKinematicState,
        *,
        z_ref: np.ndarray,
        yaw_ref: float,
        body_ref: np.ndarray,
        body_dot_ref: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trajectory-tracking law in look-ahead/body coordinates.

        The command keeps the nominal feedforward terms from the reference and
        adds proportional geometric corrections on longitudinal, lateral and
        yaw errors. The derivative is the analytic time derivative of the same
        command, needed by downstream controllers that use `body_cmd_dot`.
        """
        pose_error = self._lookahead_body_error(car_state, z_ref, yaw_ref)
        e1, e2, e3 = pose_error
        e1_dot, e2_dot, e3_dot = self._tracking_error_rates_from_signals(car_state, pose_error, body_ref)
        body_ref = np.asarray(body_ref, dtype=float).reshape(2)
        body_dot_ref = np.asarray(body_dot_ref, dtype=float).reshape(2)
        v_ref = float(body_ref[0])
        omega_ref = float(body_ref[1])
        a_ref = float(body_dot_ref[0])
        alpha_ref = float(body_dot_ref[1])
        # Feedforward tracking law: nominal body motion plus corrections based
        # on body-frame pose errors.
        body_cmd = np.array(
            [
                v_ref * np.cos(e3) + self.lambda_track_x * e1,
                omega_ref + self.lambda_track_y * v_ref * e2 + self.lambda_track_yaw * np.sin(e3),
            ],
            dtype=float,
        )
        # Analytic derivative of the command above. This keeps the outer loop
        # smooth for controllers that differentiate or linearize around it.
        body_cmd_dot = np.array(
            [
                a_ref * np.cos(e3) - v_ref * np.sin(e3) * e3_dot + self.lambda_track_x * e1_dot,
                alpha_ref
                + self.lambda_track_y * (a_ref * e2 + v_ref * e2_dot)
                + self.lambda_track_yaw * np.cos(e3) * e3_dot,
            ],
            dtype=float,
        )
        return body_cmd, body_cmd_dot, pose_error

    # Prepara i segnali del riferimento di traiettoria e delega alla legge geometrica il calcolo del comando del
    # corpo e delle sue derivate.
    def _trajectory_body_command(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Apply the generic tracking law directly to a reference sample."""
        body_cmd, body_cmd_dot, pose_error = self._trajectory_body_command_from_signals(
            car_state,
            z_ref=np.asarray(reference.z, dtype=float),
            yaw_ref=float(reference.yaw),
            body_ref=np.array([reference.v_x, reference.omega_z], dtype=float),
            body_dot_ref=np.array([reference.a_x, reference.alpha_z], dtype=float),
        )
        return body_cmd, body_cmd_dot, pose_error, "trajectory"

    # Valuta posizione e prime due derivate della figura a otto al parametro assegnato per costruire tangente,
    # curvatura e riferimento locale.
    @staticmethod
    def _figure8_geometry(
        progress: float,
        *,
        a: float,
        b: float,
        x0: float,
        y0: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Figure-eight geometry and its first two derivatives w.r.t. progress."""
        point, d1, d2, _d3 = CaraccioloGeometricOuterLoopBase._figure8_geometry_with_third_derivative(
            progress,
            a=a,
            b=b,
            x0=x0,
            y0=y0,
        )
        return point, d1, d2

    # Estende la geometria della figura a otto alla terza derivata, necessaria quando il controllore richiede jerk o
    # derivate superiori del riferimento.
    @staticmethod
    def _figure8_geometry_with_third_derivative(
        progress: float,
        *,
        a: float,
        b: float,
        x0: float,
        y0: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Figure-eight geometry up to the third derivative.

        The higher derivative is used when reconstructing a consistent tracking
        reference with `z`, `z_dot`, `z_ddot` and `z_dddot`.
        """
        c1 = float(np.cos(progress))
        s1 = float(np.sin(progress))
        c2 = float(np.cos(2.0 * progress))
        s2 = float(np.sin(2.0 * progress))
        point = np.array([x0 + a * s1, y0 + 0.5 * b * s2], dtype=float)
        d1 = np.array([a * c1, b * c2], dtype=float)
        d2 = np.array([-a * s1, -2.0 * b * s2], dtype=float)
        d3 = np.array([-a * c1, -4.0 * b * c2], dtype=float)
        return point, d1, d2, d3

    # Valuta posizione e derivate del cerchio al parametro assegnato per costruire il riferimento geometrico locale.
    @staticmethod
    def _circle_geometry(
        angle: float,
        *,
        center_x: float,
        center_y: float,
        radius: float,
        direction: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Circle geometry and its first two derivatives w.r.t. path angle."""
        point, d1, d2, _d3 = CaraccioloGeometricOuterLoopBase._circle_geometry_with_third_derivative(
            angle,
            center_x=center_x,
            center_y=center_y,
            radius=radius,
            direction=direction,
        )
        return point, d1, d2

    # Calcola anche la terza derivata della parametrizzazione circolare per i controllori che richiedono una catena
    # di riferimento di ordine superiore.
    @staticmethod
    def _circle_geometry_with_third_derivative(
        angle: float,
        *,
        center_x: float,
        center_y: float,
        radius: float,
        direction: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Circle geometry up to the third derivative."""
        c = float(np.cos(angle))
        s = float(np.sin(angle))
        point = np.array([center_x + radius * c, center_y + radius * s], dtype=float)
        d1 = np.array([-direction * radius * s, direction * radius * c], dtype=float)
        d2 = np.array([-radius * c, -radius * s], dtype=float)
        d3 = np.array([direction * radius * s, -direction * radius * c], dtype=float)
        return point, d1, d2, d3


    # Calcola il prodotto vettoriale scalare tra due vettori planari, usato nelle formule di curvatura e
    # orientamento del path.
    @staticmethod
    def _cross2(a: np.ndarray, b: np.ndarray) -> float:
        """2D scalar cross product `a_x b_y - a_y b_x`."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return float(a[0] * b[1] - a[1] * b[0])

    # Costruisce un riferimento di tracking locale centrato sul punto proiettato sul path, includendo posa, velocità
    # e derivate coerenti con la geometria.
    def _projected_path_tracking_reference(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> dict[str, np.ndarray]:
        """Rebuild a tracking reference from the projection of the current state on the path.

        For path following we do not want to track the time-parametrized sample
        blindly. Instead, we first project the current look-ahead point onto the
        path, then reconstruct a self-consistent local reference around that
        projected progress.
        """
        z_now, _, _ = self._lookahead_state(car_state)
        _, _, _, projected_progress = self._project_path_geometry(z_now, reference)
        if self._last_path_projection is None:
            raise RuntimeError("Caracciolo path projection was not stored")
        self._last_path_frenet = compute_frenet_errors(
            z_now, car_state.theta, self._last_path_projection, reference.path_data
        )

        path_data = reference.path_data
        geometry = evaluate_path_geometry(path_data, projected_progress)
        z_ref = geometry.point
        d1 = geometry.d1
        d2 = geometry.d2
        d3 = geometry.d3

        progress_rate = float(self._require_path_value(path_data, "progress_rate", context="Caracciolo projected path rate"))
        progress_accel = float(path_data.get("progress_accel", 0.0))
        progress_jerk = float(path_data.get("progress_jerk", 0.0))
        # Chain rule from geometry derivatives w.r.t. progress to time
        # derivatives of the look-ahead output.
        z_dot = np.asarray(d1, dtype=float) * progress_rate
        z_ddot = np.asarray(d2, dtype=float) * progress_rate * progress_rate + np.asarray(d1, dtype=float) * progress_accel
        z_dddot = (
            np.asarray(d3, dtype=float) * progress_rate**3
            + 3.0 * np.asarray(d2, dtype=float) * progress_rate * progress_accel
            + np.asarray(d1, dtype=float) * progress_jerk
        )

        speed = float(np.linalg.norm(z_dot))
        tangent_norm = float(np.linalg.norm(d1))
        if speed > 1.0e-8:
            heading_vector = z_dot / speed
            yaw_ref = float(np.arctan2(heading_vector[1], heading_vector[0]))
            speed_sq = float(np.dot(z_dot, z_dot))
            a_x = float(np.dot(z_dot, z_ddot) / speed)
            # Planar curvature/yaw-rate identities:
            # omega = cross(z_dot, z_ddot) / ||z_dot||^2
            omega_num = self._cross2(z_dot, z_ddot)
            omega_z = float(omega_num / max(speed_sq, 1.0e-9))
            omega_num_dot = self._cross2(z_dot, z_dddot)
            speed_sq_dot = 2.0 * float(np.dot(z_dot, z_ddot))
            alpha_z = float(
                (omega_num_dot * speed_sq - omega_num * speed_sq_dot) / max(speed_sq * speed_sq, 1.0e-9)
            )
        else:
            # Near zero speed the path heading is reconstructed from geometry
            # alone, to avoid dividing by a vanishing `||z_dot||`.
            path_direction = self._path_direction(reference, context="Caracciolo projected path heading")
            if tangent_norm > 1.0e-8:
                tangent = path_direction * np.asarray(d1, dtype=float) / tangent_norm
                yaw_ref = float(np.arctan2(tangent[1], tangent[0]))
                a_x = float(np.dot(tangent, z_ddot))
            else:
                yaw_ref = float(reference.yaw)
                a_x = 0.0
            omega_z = 0.0
            alpha_z = 0.0

        d0 = float(self.model.config.physical.d0)
        # Convert the output-point reference back into the corresponding chassis
        # pose reference expected by the rest of the controller stack.
        pose_ref = np.array(
            [
                float(z_ref[0] - d0 * np.cos(yaw_ref)),
                float(z_ref[1] - d0 * np.sin(yaw_ref)),
                yaw_ref,
            ],
            dtype=float,
        )
        self._path_progress_hint = projected_progress
        return {
            "pose": pose_ref,
            "body": np.array([speed, omega_z], dtype=float),
            "body_dot": np.array([a_x, alpha_z], dtype=float),
            "z": np.asarray(z_ref, dtype=float),
            "z_dot": np.asarray(z_dot, dtype=float),
            "z_ddot": np.asarray(z_ddot, dtype=float),
            "z_dddot": np.asarray(z_dddot, dtype=float),
        }

    # Proietta il look-ahead corrente sul path e restituisce la geometria locale continua usata per il path
    # following.
    def _project_path_geometry(
        self,
        z: np.ndarray,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Project the look-ahead point with the shared continuous projector."""
        projection = self._path_projector.project(
            np.asarray(z, dtype=float),
            reference.path_data,
            nominal_progress=float(
                self._require_path_value(
                    reference.path_data,
                    "progress",
                    context="Caracciolo path projection",
                )
            ),
        )
        self._last_path_projection = projection
        self._path_progress_hint = projection.progress
        return (
            projection.point.copy(),
            projection.d1.copy(),
            projection.d2.copy(),
            projection.progress,
        )

    # Converte proiezione e frame locale in errori e segnali diagnostici Frenet da allegare al risultato del
    # controllore.
    def _path_frenet_diagnostics(self) -> dict[str, np.ndarray]:
        """Return the common projection/Frenet diagnostics for the last path step."""
        if self._last_path_projection is None or self._last_path_frenet is None:
            return {}
        return frenet_diagnostics(self._last_path_frenet, self._last_path_projection)

    # Genera il comando di velocità del corpo per path following a partire dal riferimento proiettato e dagli errori
    # Frenet.
    def _path_body_command(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Generic geometric path-following law based on a projected path point.

        The commanded speed and yaw rate are built from:
        - tangential progress along the path,
        - lateral convergence via a bounded heading offset,
        - heading stabilization around the desired path heading.
        """
        z, v, omega = self._lookahead_state(car_state)
        projected_point, _d1, _d2, projected_progress = self._project_path_geometry(z, reference)
        if self._last_path_projection is None:
            raise RuntimeError("Caracciolo path projection was not stored")
        frenet = compute_frenet_errors(z, car_state.theta, self._last_path_projection, reference.path_data)
        self._last_path_frenet = frenet
        tangent_heading = frenet.tangent_heading
        nominal_speed = max(abs(float(reference.v_x)), self.path_speed_epsilon)
        nominal_accel = float(reference.a_x)
        omega_path = frenet.curvature * nominal_speed

        # Common signed Frenet errors. Positive cross-track error means that
        # the path lies to the left of the controlled look-ahead point.
        tangential_error = frenet.tangential_error
        lateral_error = frenet.cross_track_error
        tangent_heading_error = frenet.heading_error
        tangential_error_dot = omega_path * lateral_error + nominal_speed - v * np.cos(tangent_heading_error)
        lateral_error_dot = -omega_path * tangential_error + v * np.sin(tangent_heading_error)

        # Bounded steering-style correction: the arctangent prevents the
        # lateral term from asking for arbitrarily large heading offsets.
        heading_offset = float(np.arctan(self.k_path_lateral * lateral_error))
        heading_offset_dot = float(
            self.k_path_lateral * lateral_error_dot / (1.0 + (self.k_path_lateral * lateral_error) ** 2)
        )
        desired_heading = tangent_heading + heading_offset
        desired_heading_dot = omega_path + heading_offset_dot
        heading_error = normalize_angle(desired_heading - float(car_state.theta))
        heading_error_dot = desired_heading_dot - omega

        body_cmd = np.array(
            [
                nominal_speed * np.cos(heading_error) + self.k_path_tangent * tangential_error,
                desired_heading_dot + self.k_path_heading * np.sin(heading_error),
            ],
            dtype=float,
        )
        body_cmd_dot = np.array(
            [
                nominal_accel * np.cos(heading_error)
                - nominal_speed * np.sin(heading_error) * heading_error_dot
                + self.k_path_tangent * tangential_error_dot,
                float(reference.alpha_z) + self.k_path_heading * np.cos(heading_error) * heading_error_dot,
            ],
            dtype=float,
        )

        speed_sign = 1.0 if nominal_speed >= 0.0 else -1.0
        if speed_sign * float(body_cmd[0]) < 0.0:
            # Do not command a reversal of travel direction when the correction
            # term temporarily overwhelms the nominal forward progress.
            body_cmd[0] = 0.0
            body_cmd_dot[0] = 0.0

        pose_error = self._lookahead_body_error(car_state, projected_point, tangent_heading)
        self._path_progress_hint = projected_progress
        return body_cmd, body_cmd_dot, pose_error, "path_generic"

    # Determina il verso coerente di percorrenza del path per assegnare correttamente segno della velocità e heading
    # di riferimento.
    def _path_direction(self, reference: CaraccioloReferenceSample, *, context: str) -> float:
        """Recover the intended direction of travel along the path."""
        progress_rate = float(self._require_path_value(reference.path_data, "progress_rate", context=context))
        path_kind = str(self._require_path_value(reference.path_data, "path_kind", context=context))
        if abs(progress_rate) > 1.0e-9:
            path_direction = float(np.sign(progress_rate))
        elif path_kind == "circle":
            direction = float(self._require_path_value(reference.path_data, "direction", context=f"{context} circle"))
            path_direction = float(np.sign(direction))
        elif path_kind == "figure8":
            omega_nominal = float(
                self._require_path_value(reference.path_data, "omega_nominal", context=f"{context} figure8")
            )
            path_direction = float(np.sign(omega_nominal))
        else:
            raise ValueError(f"{context} requires an explicit path direction at zero progress_rate")
        if path_direction == 0.0:
            raise ValueError(f"{context} requires a nonzero path direction")
        return path_direction

    # Seleziona i segnali di riferimento effettivamente seguiti dal controllore, distinguendo riferimento temporale
    # e riferimento ottenuto dalla proiezione sul path.
    def _tracking_reference_signals(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
        outer_mode: str,
    ) -> dict[str, np.ndarray]:
        """Return the reference signals that should be compared to controller outputs.

        For ordinary trajectory tracking the raw reference sample is already the
        signal to track. For path following we instead expose the projected
        path-consistent signals reconstructed by `_projected_path_tracking_reference`.
        """
        if outer_mode != "path_generic":
            return {
                "pose": np.array([reference.x, reference.y, reference.yaw], dtype=float),
                "body": np.array([reference.v_x, reference.omega_z], dtype=float),
                "body_dot": np.array([reference.a_x, reference.alpha_z], dtype=float),
                "z": np.asarray(reference.z, dtype=float),
                "z_dot": np.asarray(reference.z_dot, dtype=float),
                "z_ddot": np.asarray(reference.z_ddot, dtype=float),
            }

        return self._projected_path_tracking_reference(car_state, reference)

    # Valuta il controllore polare sulla posa corrente e restituisce il comando cinematico e le coordinate di errore
    # da riusare nell'outer loop.
    def _polar_posture_result(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> PolarPostureResult:
        """Evaluate the shared rob2 law on Caracciolo's unicycle point ``D``.

        Under the operational constraint, the chassis centre has a lateral
        velocity component ``eta2`` and is therefore *not* an exact unicycle
        point.  The look-ahead point

        ``D = [X + d0 cos(theta), Y + d0 sin(theta)]``

        instead satisfies ``D_dot = eta1 [cos(theta), sin(theta)]`` and
        ``theta_dot = -eta2/d0``.  Applying the polar law to ``D`` is thus the
        mathematically exact Caracciolo counterpart of applying it to the
        chassis centre in the nominal Trojnacki kinematics.  The desired
        ``D`` pose is derived from the desired chassis pose, so reaching
        ``(D_d, theta_d)`` also reaches ``(X_d, Y_d, theta_d)``.
        """
        d0 = float(self.model.config.physical.d0)
        z, _z_dot, _z_ddot = self._lookahead_state(car_state)
        return self._polar_posture.evaluate(
            np.array([z[0], z[1], car_state.theta], dtype=float),
            np.array([reference.z[0], reference.z[1], reference.yaw], dtype=float),
            np.array([car_state.eta1, -car_state.eta2 / max(d0, 1.0e-9)], dtype=float),
        )


    # Converte il risultato della legge polare nel riferimento di velocità e accelerazione del corpo usato
    # dall'inner loop dinamico.
    def _posture_body_command(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Return the unique rob2 polar posture command for Caracciolo."""
        result = self._polar_posture_result(car_state, reference)
        mode = "posture_hold" if result.held else "posture_regulation"
        return (
            result.body_command.copy(),
            result.body_command_dot.copy(),
            result.body_pose_error.copy(),
            mode,
        )


    # Dispatcher dell'outer loop: seleziona postura, trajectory tracking o path following e restituisce il
    # riferimento dinamico comune agli inner controller.
    def _outer_loop_command(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Select the appropriate outer-loop branch and enforce command bounds.

        Branch selection is task-driven:
        - the unique polar law for a fixed posture goal,
        - `path_generic` for path following,
        - `trajectory` for ordinary moving references.
        """
        if "task_kind" in reference.path_data and reference.path_data["task_kind"] == "posture":
            body_cmd, body_cmd_dot, pose_error, mode = self._posture_body_command(car_state, reference)
        elif str(reference.reference_mode) == "path":
            body_cmd, body_cmd_dot, pose_error, mode = self._path_body_command(car_state, reference)
        else:
            body_cmd, body_cmd_dot, pose_error, mode = self._trajectory_body_command(car_state, reference)

        body_cmd = np.asarray(body_cmd, dtype=float)
        body_cmd_dot = np.asarray(body_cmd_dot, dtype=float)
        clipped_v = float(np.clip(body_cmd[0], -self.max_eta1, self.max_eta1))
        clipped_omega = float(np.clip(body_cmd[1], -self.max_omega, self.max_omega))
        if clipped_v != float(body_cmd[0]):
            # When saturation happens, the stored derivative is zeroed to avoid
            # advertising an unattainable acceleration to downstream logic.
            body_cmd[0] = clipped_v
            body_cmd_dot[0] = 0.0
        if clipped_omega != float(body_cmd[1]):
            body_cmd[1] = clipped_omega
            body_cmd_dot[1] = 0.0
        return body_cmd, body_cmd_dot, pose_error, mode
