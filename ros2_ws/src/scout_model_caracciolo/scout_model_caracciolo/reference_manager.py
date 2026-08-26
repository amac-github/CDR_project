# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Reference generation utilities for the Caracciolo branch.

This module converts geometric trajectory information into the structured
reference quantities expected by the Caracciolo tracking controller:

- look-ahead output chain `z, z_dot, z_ddot, z_dddot`;
- chassis pose and body variables;
- pseudo-velocity coordinates used by the FL model;
- wheel-speed references consistent with the planar motion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config


@dataclass(frozen=True)
# Raccoglie in un'unica struttura tutte le grandezze di riferimento usate dal modello Caracciolo: posa e velocità del
# corpo, catena dell'output di look-ahead e informazioni ausiliarie necessarie ai diversi controllori e ai grafici.
class CaraccioloReferenceSample:
    """One fully expanded reference sample for the Caracciolo pipeline.

    The sample intentionally stores the same motion information in multiple
    equivalent views:

    - output space (`z`, `z_dot`, `z_ddot`, `z_dddot`);
    - chassis pose/body variables (`pose`, `body`, `body_dot`);
    - scalar convenience fields (`x`, `y`, `yaw`, `v_x`, `omega_z`, ...);
    - wheel-level references for left/right mirrored axles.
    """

    time: float
    reference_mode: str
    z: np.ndarray
    z_dot: np.ndarray
    z_ddot: np.ndarray
    z_dddot: np.ndarray
    pose: np.ndarray
    body: np.ndarray
    body_dot: np.ndarray
    x: float
    y: float
    yaw: float
    v_x: float
    omega_z: float
    a_x: float
    alpha_z: float
    wheel_theta: np.ndarray
    wheel_omega: np.ndarray
    wheel_alpha: np.ndarray
    path_data: dict[str, Any] = field(default_factory=dict)


# Costruisce riferimenti cinematicamente coerenti per il modello Caracciolo a partire da traiettorie geometriche o
# temporali. Gestisce continuità dell'heading e conversione tra riferimento dell'output di look-ahead e riferimento
# del corpo.
class CaraccioloReferenceManager:
    """Build Caracciolo references from analytic trajectories or explicit body kinematics."""

    # Memorizza la configurazione del modello e inizializza la memoria usata per rendere continuo l'heading tra
    # campioni consecutivi, evitando salti artificiali di 2π nelle derivate del riferimento.
    def __init__(self, config: CaraccioloConfig | None = None) -> None:
        """Store the configuration and initialize heading continuity memory."""
        self.config = load_config() if config is None else config
        self._last_heading = 0.0

    # Azzera la memoria dell'heading continuo prima di una nuova simulazione, così il primo riferimento del nuovo
    # esperimento non dipende dall'ultimo orientamento calcolato in quello precedente.
    def reset(self) -> None:
        """Forget the previous heading anchor used for unwrap continuity."""
        self._last_heading = 0.0

    @staticmethod
    # Trasforma un angolo geometrico nel valore equivalente più vicino all'heading precedente, mantenendo la stessa
    # direzione fisica ma evitando discontinuità numeriche quando l'angolo attraversa ±π.
    def _continuous_heading(raw_heading: float, anchor: float) -> float:
        """Unwrap a heading so it stays continuous near the previous sample."""
        if not np.isfinite(anchor):
            return float(raw_heading)
        return float(anchor + np.arctan2(np.sin(raw_heading - anchor), np.cos(raw_heading - anchor)))

    # Ricostruisce posa, velocità lineare e yaw rate del corpo a partire dalla posizione e dalla velocità del punto di
    # look-ahead. Questa inversione permette di definire una traiettoria sull'output controllato e ottenere un
    # riferimento compatibile con il rover.
    def _pose_body_from_output(
        self,
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Infer pose/body variables from the output trajectory derivatives.

        This path is used when the caller supplies only the look-ahead output
        chain and the manager must reconstruct:

        - chassis heading from the tangent direction of `z_dot`;
        - forward pseudo-speed `eta1` from `|z_dot|`;
        - turning pseudo-speed `eta2 = -d0 * heading_dot`;
        - chassis center `(X, Y)` from the look-ahead point location.
        """
        d0 = self.config.physical.d0
        speed_eps = self.config.fl.reference_speed_epsilon

        speed = float(np.linalg.norm(z_dot))
        if speed > speed_eps:
            # When the output point is moving, heading is the tangent direction
            # of the output trajectory. It is unwrapped against the previous
            # sample to avoid artificial jumps at +-pi.
            raw_heading = float(np.arctan2(z_dot[1], z_dot[0]))
            heading = self._continuous_heading(raw_heading, self._last_heading)
            self._last_heading = heading
        else:
            # Near zero speed the tangent is unreliable, so the last valid
            # heading is held.
            heading = self._last_heading

        if speed > speed_eps:
            # Planar curvature relation: heading_dot comes from the signed area
            # rate of the output velocity/acceleration pair.
            denom = max(speed * speed, speed_eps * speed_eps)
            heading_dot = float((z_dot[0] * z_ddot[1] - z_dot[1] * z_ddot[0]) / denom)
        else:
            heading_dot = 0.0

        eta1 = speed
        eta2 = -d0 * heading_dot
        X = float(z[0] - d0 * np.cos(heading))
        Y = float(z[1] - d0 * np.sin(heading))

        pose = np.array([X, Y, heading], dtype=float)
        body = np.array([eta1, eta2], dtype=float)
        # Only the longitudinal body acceleration can be reconstructed here
        # directly from the output chain; the second component is completed
        # later when enough yaw information is available.
        tangential_accel = float((z_dot[0] * z_ddot[0] + z_dot[1] * z_ddot[1]) / max(speed, speed_eps))
        body_dot = np.array([tangential_accel, np.nan], dtype=float)
        return pose, body, body_dot

    # Calcola posizione, velocità, accelerazione e jerk del punto di look-ahead usando direttamente le grandezze
    # cinematiche del corpo e le loro derivate. Fornisce così la catena completa richiesta dal feedback linearization
    # senza ricorrere a differenze numeriche.
    def _output_chain_from_explicit_kinematics(
        self,
        *,
        x: float,
        y: float,
        yaw: float,
        v_x: float,
        omega_z: float,
        a_x: float,
        alpha_z: float,
        jerk_x: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Forward-map explicit chassis kinematics into the output chain.

        This is the analytic relation between the chassis center motion and the
        look-ahead point motion used by the Caracciolo output definition.
        """
        d0 = self.config.physical.d0
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        z = np.array([x + d0 * c, y + d0 * s], dtype=float)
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
        return z, z_dot, z_ddot, z_dddot

    @staticmethod
    # Verifica che il riferimento del corpo e quello dell'output descrivano effettivamente lo stesso moto entro le
    # tolleranze previste, intercettando errori di segno, convenzione o derivazione prima che raggiungano i
    # controllori.
    def _validate_consistency(
        *,
        label: str,
        actual: np.ndarray,
        expected: np.ndarray,
        atol: float = 1.0e-7,
    ) -> None:
        """Check that user-supplied explicit and derived kinematics agree."""
        actual_arr = np.asarray(actual, dtype=float)
        expected_arr = np.asarray(expected, dtype=float)
        if np.allclose(actual_arr, expected_arr, atol=atol, rtol=0.0):
            return
        max_abs = float(np.max(np.abs(actual_arr - expected_arr)))
        raise ValueError(
            f"explicit Caracciolo kinematics are inconsistent with supplied {label}; max_abs_error={max_abs:.3e}"
        )

    # Costruisce un `CaraccioloReferenceSample` completo partendo da una traiettoria assegnata direttamente al punto
    # di look-ahead. Ricava il moto del corpo, completa la catena delle derivate e controlla la coerenza tra
    # rappresentazione cartesiana e modello.
    def from_output_trajectory(
        self,
        *,
        time: float,
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
        z_dddot: np.ndarray,
        reference_mode: str = "trajectory",
        path_data: dict[str, Any],
        x: float | None = None,
        y: float | None = None,
        yaw: float | None = None,
        v_x: float | None = None,
        omega_z: float | None = None,
        a_x: float | None = None,
        alpha_z: float | None = None,
        jerk_x: float | None = None,
    ) -> CaraccioloReferenceSample:
        """Build a full reference sample from an output-space trajectory.

        There are two supported modes:

        1. output-only mode:
           the caller provides `z`, `z_dot`, `z_ddot`, `z_dddot` and the
           manager reconstructs pose/body variables;
        2. explicit-kinematics mode:
           the caller also provides `x, y, yaw, v_x, omega_z, a_x, alpha_z`
           and the manager treats these as authoritative, optionally checking
           consistency with the supplied output derivatives.
        """
        z = np.asarray(z, dtype=float).reshape(2)
        z_dot = np.asarray(z_dot, dtype=float).reshape(2)
        z_ddot = np.asarray(z_ddot, dtype=float).reshape(2)
        z_dddot = np.asarray(z_dddot, dtype=float).reshape(2)
        d0 = self.config.physical.d0
        use_explicit_kinematics = all(
            value is not None for value in (x, y, yaw, v_x, omega_z, a_x, alpha_z)
        )
        if use_explicit_kinematics:
            # In this branch the chassis motion is known explicitly, so pose and
            # body variables are set directly from the provided kinematics.
            yaw_value = self._continuous_heading(float(yaw), self._last_heading)
            pose = np.array([float(x), float(y), yaw_value], dtype=float)
            body = np.array([float(v_x), -d0 * float(omega_z)], dtype=float)
            body_dot = np.array([float(a_x), -d0 * float(alpha_z)], dtype=float)
            self._last_heading = yaw_value
            yaw = yaw_value
            if jerk_x is not None:
                # When jerk_x is available, the full output chain can be
                # validated against the explicit chassis kinematics.
                explicit_z, explicit_z_dot, explicit_z_ddot, explicit_z_dddot = self._output_chain_from_explicit_kinematics(
                    x=float(x),
                    y=float(y),
                    yaw=float(yaw_value),
                    v_x=float(v_x),
                    omega_z=float(omega_z),
                    a_x=float(a_x),
                    alpha_z=float(alpha_z),
                    jerk_x=float(jerk_x),
                )
                self._validate_consistency(label="z", actual=z, expected=explicit_z)
                self._validate_consistency(label="z_dot", actual=z_dot, expected=explicit_z_dot)
                self._validate_consistency(label="z_ddot", actual=z_ddot, expected=explicit_z_ddot)
                self._validate_consistency(label="z_dddot", actual=z_dddot, expected=explicit_z_dddot)
            else:
                # Without longitudinal jerk only `z`, `z_dot`, `z_ddot` can be
                # checked consistently.
                explicit_z, explicit_z_dot, explicit_z_ddot, _explicit_z_dddot = self._output_chain_from_explicit_kinematics(
                    x=float(x),
                    y=float(y),
                    yaw=float(yaw_value),
                    v_x=float(v_x),
                    omega_z=float(omega_z),
                    a_x=float(a_x),
                    alpha_z=float(alpha_z),
                )
                self._validate_consistency(label="z", actual=z, expected=explicit_z)
                self._validate_consistency(label="z_dot", actual=z_dot, expected=explicit_z_dot)
                self._validate_consistency(label="z_ddot", actual=z_ddot, expected=explicit_z_ddot)
        else:
            # In the output-only branch, the manager reconstructs the body
            # motion that best matches the supplied output trajectory.
            pose, body, body_dot = self._pose_body_from_output(z, z_dot, z_ddot)
            speed_eps = self.config.fl.reference_speed_epsilon

            speed_sq = float(np.dot(z_dot, z_dot))
            speed = float(np.sqrt(speed_sq))
            if speed > speed_eps:
                # Recover yaw-rate and yaw-acceleration from derivatives of the
                # output tangent direction.
                numerator = float(z_dot[0] * z_ddot[1] - z_dot[1] * z_ddot[0])
                omega_z = numerator / max(speed_sq, speed_eps * speed_eps)
                numerator_dot = float(z_dot[0] * z_dddot[1] - z_dot[1] * z_dddot[0])
                speed_sq_dot = 2.0 * float(np.dot(z_dot, z_ddot))
                alpha_z = (
                    numerator_dot * speed_sq - numerator * speed_sq_dot
                ) / max(speed_sq * speed_sq, speed_eps**4)
                a_x = float(np.dot(z_dot, z_ddot) / max(speed, speed_eps))
            else:
                # Near rest, curvature-based reconstruction is intentionally
                # suppressed to avoid unstable angle derivatives.
                omega_z = 0.0
                alpha_z = 0.0
                a_x = 0.0

            x = float(pose[0])
            y = float(pose[1])
            yaw = float(pose[2])
            v_x = float(body[0])
            body[1] = -d0 * float(omega_z)
            body_dot[1] = -d0 * float(alpha_z)

        half_track = self.config.physical.t
        wheel_radius = self.config.physical.r
        # Skid-steer left/right wheel references are mirrored across the two
        # axles, so the front/rear wheels on the same side share the same
        # angular references in this planar model.
        left = (float(v_x) - half_track * float(omega_z)) / max(wheel_radius, 1.0e-9)
        right = (float(v_x) + half_track * float(omega_z)) / max(wheel_radius, 1.0e-9)
        left_dot = (a_x - half_track * alpha_z) / max(wheel_radius, 1.0e-9)
        right_dot = (a_x + half_track * alpha_z) / max(wheel_radius, 1.0e-9)
        wheel_omega = np.array([left, right, left, right], dtype=float)
        wheel_alpha = np.array([left_dot, right_dot, left_dot, right_dot], dtype=float)

        return CaraccioloReferenceSample(
            time=float(time),
            reference_mode=str(reference_mode),
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            pose=pose,
            body=body,
            body_dot=body_dot,
            x=float(x),
            y=float(y),
            yaw=float(yaw),
            v_x=float(v_x),
            omega_z=float(omega_z),
            a_x=float(a_x),
            alpha_z=float(alpha_z),
            # Wheel position references are not integrated here; only velocity
            # and acceleration references are synthesized from the planar motion.
            wheel_theta=np.zeros(4, dtype=float),
            wheel_omega=wheel_omega,
            wheel_alpha=wheel_alpha,
            path_data=dict(path_data),
        )

    # Genera un riferimento rettilineo con velocità e orientamento assegnati, costruendo in forma analitica posa del
    # corpo e catena dell'output necessarie ai controllori Caracciolo.
    def straight(
        self,
        time: float,
        *,
        speed: float,
        yaw: float,
        x0: float,
        y0: float,
    ) -> CaraccioloReferenceSample:
        """Generate a constant-speed straight-line reference."""
        c = np.cos(yaw)
        s = np.sin(yaw)
        z0 = np.array([x0 + self.config.physical.d0 * c, y0 + self.config.physical.d0 * s], dtype=float)
        z = z0 + float(time) * speed * np.array([c, s], dtype=float)
        z_dot = speed * np.array([c, s], dtype=float)
        zeros = np.zeros(2, dtype=float)
        return self.from_output_trajectory(
            time=time,
            z=z,
            z_dot=z_dot,
            z_ddot=zeros,
            z_dddot=zeros,
            reference_mode="trajectory",
            path_data={
                "path_kind": "line",
                "point_x": float(x0),
                "point_y": float(y0),
                "direction_x": float(c),
                "direction_y": float(s),
                "speed": abs(float(speed)),
                "tracking_kind": "trajectory",
                "initial_offset_x": 0.0,
                "initial_offset_y": 0.0,
                "initial_offset_yaw": 0.0,
                "initial_offset_eta1": 0.0,
                "initial_offset_eta2": 0.0,
                "initial_offset_xi": 0.0,
                "lookahead_distance": 0.0,
            },
        )

    # Genera una traiettoria circolare temporizzata del punto di look-ahead e la converte nel corrispondente
    # riferimento del corpo, fornendo anche velocità, accelerazioni e jerk analitici per il tracking.
    def circle(
        self,
        time: float,
        *,
        radius: float,
        speed: float,
        center_x: float,
        center_y: float,
        phase0: float,
        direction: float,
        reference_mode: str,
    ) -> CaraccioloReferenceSample:
        """Generate a constant-speed circular reference in output space."""
        omega = direction * speed / max(radius, 1.0e-9)
        phi = phase0 + omega * float(time)
        c = np.cos(phi)
        s = np.sin(phi)
        z = np.array([center_x + radius * c, center_y + radius * s], dtype=float)
        z_dot = np.array([-radius * omega * s, radius * omega * c], dtype=float)
        z_ddot = np.array([-radius * omega * omega * c, -radius * omega * omega * s], dtype=float)
        z_dddot = np.array([radius * omega**3 * s, -radius * omega**3 * c], dtype=float)
        path_data = {
            "type": "circle",
            "path_kind": "circle",
            "center_x": center_x,
            "center_y": center_y,
            "radius": radius,
            "direction": direction,
            "phase": phase0,
            "lookahead_distance": 0.0,
            "initial_offset_x": 0.0,
            "initial_offset_y": 0.0,
            "initial_offset_yaw": 0.0,
            "initial_offset_eta1": 0.0,
            "initial_offset_eta2": 0.0,
            "initial_offset_xi": 0.0,
        }
        if str(reference_mode) == "path":
            progress = abs(omega) * float(time)
            path_data.update(
                {
                    "progress": progress,
                    "progress_rate": abs(omega),
                    "progress_accel": 0.0,
                    "omega_nominal": abs(omega),
                    "speed": abs(speed),
                    "tracking_kind": "path",
                }
            )
        else:
            path_data.update(
                {
                    "omega_nominal": abs(omega),
                    "tracking_kind": "trajectory",
                }
            )
        return self.from_output_trajectory(
            time=time,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            reference_mode=reference_mode,
            path_data=path_data,
        )

    # Genera la descrizione geometrica di un path circolare per il path following, mantenendola distinta dalla
    # traiettoria temporizzata: il punto da seguire viene determinato in base alla posizione corrente e non imposto
    # direttamente dal tempo.
    def track_circle(self, time: float, **kwargs: Any) -> CaraccioloReferenceSample:
        """Convenience wrapper for circular path-tracking mode."""
        return self.circle(time, reference_mode="path", **kwargs)

    # Genera il riferimento analitico a otto usato nel trajectory tracking, calcolando la catena cinematica necessaria
    # e convertendola in una `CaraccioloReferenceSample` coerente con il punto di look-ahead e con la posa del rover.
    def figure8(
        self,
        time: float,
        *,
        a: float,
        b: float,
        speed_scale: float,
        x0: float,
        y0: float,
    ) -> CaraccioloReferenceSample:
        """Generate a figure-eight reference using analytic sinusoidal coordinates."""
        t = float(time)
        w = float(speed_scale)
        wt = w * t
        z = np.array([x0 + a * np.sin(wt), y0 + 0.5 * b * np.sin(2.0 * wt)], dtype=float)
        z_dot = np.array([a * w * np.cos(wt), b * w * np.cos(2.0 * wt)], dtype=float)
        z_ddot = np.array([-a * w * w * np.sin(wt), -2.0 * b * w * w * np.sin(2.0 * wt)], dtype=float)
        z_dddot = np.array([-a * w**3 * np.cos(wt), -4.0 * b * w**3 * np.cos(2.0 * wt)], dtype=float)
        return self.from_output_trajectory(
            time=time,
            z=z,
            z_dot=z_dot,
            z_ddot=z_ddot,
            z_dddot=z_dddot,
            reference_mode="trajectory",
            path_data={
                "type": "figure8",
                "path_kind": "figure8",
                "a": float(a),
                "b": float(b),
                "x0": float(x0),
                "y0": float(y0),
                "omega_nominal": abs(float(speed_scale)),
                "tracking_kind": "trajectory",
                "lookahead_distance": 0.0,
                "projection_half_window": 0.85 * np.pi,
                "initial_offset_x": 0.0,
                "initial_offset_y": 0.0,
                "initial_offset_yaw": 0.0,
                "initial_offset_eta1": 0.0,
                "initial_offset_eta2": 0.0,
                "initial_offset_xi": 0.0,
            },
        )
