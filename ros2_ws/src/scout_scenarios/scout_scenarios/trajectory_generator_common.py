# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""References for the five Caracciolo scenarios shown in the presentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scout_controllers.common_math import normalize_angle
from scout_controllers.control_types import ReferenceSample
from scout_scenarios.initial_conditions import initial_condition_path_data


# Raccoglie nome, tipo, durata, parametri e condizione iniziale di uno scenario letto da YAML, fornendo una
# configurazione tipizzata al generatore.
@dataclass
class ScenarioConfig:
    """Minimal typed view of one scenario YAML entry."""

    name: str
    type: str
    duration: float
    params: dict[str, Any]


# Genera campioni di riferimento per postura, traiettorie temporizzate e path, gestendo rampe, fasi di postura e
# cache necessarie alla continuità.
class TrajectoryGenerator:
    """Generate posture, trajectory and path references for the presentation."""

    # Inizializza `TrajectoryGenerator` memorizzando i parametri di costruzione (model, config) e preparando cache,
    # guadagni o stato interno necessari ai passi successivi.
    def __init__(
        self,
        model: Any | None = None,
        config: ScenarioConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or ScenarioConfig(
            name="presentation_posture",
            type="posture",
            duration=30.0,
            params={"x": 0.0, "y": 0.0, "yaw": 0.0},
        )

        self._motion_last_t: float | None = None
        self._motion_progress = 0.0
        self._motion_rate = 0.0
        self._motion_accel = 0.0
        self._motion_prev_current = np.zeros(4, dtype=float)
        self._motion_prev_omega_z = 0.0

        self._posture_phase: str | None = None
        self._posture_phase_start_time = 0.0
        self._posture_phase_start_pose = np.zeros(3, dtype=float)

    # Legge e valida uno scenario YAML e costruisce il `TrajectoryGenerator` con parametri e condizione iniziale
    # associati.
    @classmethod
    def from_yaml(cls, path: str | Path, model: Any | None = None) -> "TrajectoryGenerator":
        """Load one scenario YAML and return a configured generator."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Scenario file {path} must define a mapping at the top level")
        required_keys = ("name", "type", "duration", "params")
        missing = [key for key in required_keys if key not in raw]
        if missing:
            raise KeyError(f"Scenario file {path} is missing required keys: {', '.join(missing)}")
        params = raw["params"]
        if not isinstance(params, dict):
            raise TypeError(f"Scenario file {path} must define 'params' as a mapping")
        return cls(
            model=model,
            config=ScenarioConfig(
                name=str(raw["name"]),
                type=str(raw["type"]),
                duration=float(raw["duration"]),
                params=dict(params),
            ),
        )

    # Estrae un parametro obbligatorio dello scenario e segnala immediatamente configurazioni incomplete.
    @staticmethod
    def _require_param(params: dict[str, Any], key: str, scenario_type: str) -> Any:
        if key not in params:
            raise KeyError(f"Scenario '{scenario_type}' is missing required parameter '{key}'")
        return params[key]

    # Estrae un parametro numerico obbligatorio e lo converte in float dopo averne verificato la validità.
    @classmethod
    def _require_float_param(cls, params: dict[str, Any], key: str, scenario_type: str) -> float:
        return float(cls._require_param(params, key, scenario_type))


    # Costruisce una condizione iniziale senza offset, usata quando lo scenario deve partire esattamente dal
    # riferimento nominale.
    @staticmethod
    def _zero_initial_offsets() -> dict[str, float]:
        """Return a canonical zero-offset payload for path metadata."""
        return {
            "initial_offset_x": 0.0,
            "initial_offset_y": 0.0,
            "initial_offset_yaw": 0.0,
            "initial_offset_eta1": 0.0,
            "initial_offset_eta2": 0.0,
            "initial_offset_xi": 0.0,
        }

    # Calcola una legge temporale regolare con derivate continue per avviare una traiettoria senza salti di velocità
    # o accelerazione.
    @staticmethod
    def _smooth_time_law(t: float, duration: float) -> tuple[float, float, float, float]:
        """Fifth-order time law used to start parametric paths smoothly."""
        if duration <= 0.0:
            return float(t), 1.0, 0.0, 0.0
        if t <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
        if t >= duration:
            return float(t), 1.0, 0.0, 0.0
        xi = t / duration
        tau = duration * (3.0 * xi**5 - 8.0 * xi**4 + 6.0 * xi**3)
        tau_dot = 15.0 * xi**4 - 32.0 * xi**3 + 18.0 * xi**2
        tau_ddot = (60.0 * xi**3 - 96.0 * xi**2 + 36.0 * xi) / duration
        tau_dddot = (180.0 * xi**2 - 192.0 * xi + 36.0) / (duration**2)
        return float(tau), float(tau_dot), float(tau_ddot), float(tau_dddot)

    # Calcola avanzamento quintico e relative derivate, usato per interpolare traslazioni o rotazioni di postura con
    # partenza e arrivo regolari.
    @staticmethod
    def _quintic_progress(t: float, duration: float) -> tuple[float, float, float, float]:
        """Unit quintic progress profile with continuous velocity/acceleration."""
        if duration <= 0.0:
            return 1.0, 0.0, 0.0, 0.0
        if t <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
        if t >= duration:
            return 1.0, 0.0, 0.0, 0.0
        xi = t / duration
        progress = 10.0 * xi**3 - 15.0 * xi**4 + 6.0 * xi**5
        progress_dot = (30.0 * xi**2 - 60.0 * xi**3 + 30.0 * xi**4) / duration
        progress_ddot = (60.0 * xi - 180.0 * xi**2 + 120.0 * xi**3) / (duration**2)
        progress_dddot = (60.0 - 360.0 * xi + 360.0 * xi**2) / (duration**3)
        return float(progress), float(progress_dot), float(progress_ddot), float(progress_dddot)

    # Costruisce il riferimento di postura previsto dallo scenario quando non è richiesta la logica stateful a fasi.
    def _sample_posture_reference(self, t: float) -> tuple[float, float, float, float, float, float, float]:
        """Generate the open-loop posture script used when state feedback is absent."""
        params = self.config.params
        x_target = self._require_float_param(params, "x", self.config.type)
        y_target = self._require_float_param(params, "y", self.config.type)
        yaw_target = self._require_float_param(params, "yaw", self.config.type)
        approach_duration = max(self._require_float_param(params, "approach_duration", self.config.type), 1.0e-6)
        rotate_duration = max(self._require_float_param(params, "rotate_duration", self.config.type), 1.0e-6)
        settle_duration = max(self._require_float_param(params, "settle_duration", self.config.type), 0.0)
        final_approach_duration = max(
            self._require_float_param(params, "final_approach_duration", self.config.type),
            0.0,
        )
        final_approach_distance = max(
            self._require_float_param(params, "final_approach_distance", self.config.type),
            0.0,
        )
        if final_approach_duration > 0.0 and final_approach_distance > 0.0:
            backoff = min(final_approach_distance, max(0.0, float(np.hypot(x_target, y_target)) - 1.0e-6))
            pregoal_x = x_target - backoff * np.cos(yaw_target)
            pregoal_y = y_target - backoff * np.sin(yaw_target)
        else:
            pregoal_x = x_target
            pregoal_y = y_target
            backoff = 0.0

        heading_path = (
            float(np.arctan2(pregoal_y, pregoal_x))
            if abs(pregoal_x) + abs(pregoal_y) > 1.0e-9
            else yaw_target
        )
        path_length = float(np.hypot(pregoal_x, pregoal_y))

        if t <= approach_duration:
            scale, scale_dot, scale_ddot, _scale_dddot = self._quintic_progress(t, approach_duration)
            x = scale * pregoal_x
            y = scale * pregoal_y
            yaw = heading_path
            v_x = scale_dot * path_length
            a_x = scale_ddot * path_length
            return x, y, yaw, v_x, 0.0, a_x, 0.0

        t_after_approach = t - approach_duration
        if t_after_approach <= rotate_duration:
            scale, scale_dot, scale_ddot, _scale_dddot = self._quintic_progress(t_after_approach, rotate_duration)
            delta_yaw = normalize_angle(yaw_target - heading_path)
            yaw = normalize_angle(heading_path + scale * delta_yaw)
            omega_z = scale_dot * delta_yaw
            alpha_z = scale_ddot * delta_yaw
            return pregoal_x, pregoal_y, yaw, 0.0, omega_z, 0.0, alpha_z

        t_after_rotate = t_after_approach - rotate_duration
        if t_after_rotate <= settle_duration:
            return pregoal_x, pregoal_y, yaw_target, 0.0, 0.0, 0.0, 0.0

        if final_approach_duration > 0.0 and backoff > 1.0e-9:
            t_final = min(t_after_rotate - settle_duration, final_approach_duration)
            scale, scale_dot, scale_ddot, _scale_dddot = self._quintic_progress(t_final, final_approach_duration)
            x = pregoal_x + backoff * scale * np.cos(yaw_target)
            y = pregoal_y + backoff * scale * np.sin(yaw_target)
            v_x = backoff * scale_dot
            a_x = backoff * scale_ddot
            return x, y, yaw_target, v_x, 0.0, a_x, 0.0

        return x_target, y_target, yaw_target, 0.0, 0.0, 0.0, 0.0

    # Azzera la memoria usata per derivate e riferimenti di movimento prima di iniziare un nuovo scenario.
    def _reset_motion_cache(self) -> None:
        """Reset path-progress memory for parametric-motion scenarios."""
        self._motion_last_t = None
        self._motion_progress = 0.0
        self._motion_rate = 0.0
        self._motion_accel = 0.0
        self._motion_prev_current.fill(0.0)
        self._motion_prev_omega_z = 0.0

    # Reimposta fase e memoria della macchina a stati usata dalla regolazione di postura.
    def _reset_posture_cache(self) -> None:
        """Reset the stateful phase machine used by posture scenarios."""
        self._posture_phase = None
        self._posture_phase_start_time = 0.0
        self._posture_phase_start_pose.fill(0.0)

    # Aggiorna la fase della regolazione di postura e memorizza lo stato iniziale della nuova fase per costruire
    # transizioni continue.
    def _enter_posture_phase(self, phase: str, t: float, pose: np.ndarray) -> None:
        """Advance the posture phase machine and latch its new entry state."""
        self._posture_phase = str(phase)
        self._posture_phase_start_time = float(t)
        self._posture_phase_start_pose = np.asarray(pose, dtype=float).copy()

    # Genera posizione, velocità e accelerazione della fase di traslazione verso il goal usando un profilo temporale
    # regolare.
    def _translation_profile(
        self,
        t: float,
        duration: float,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        yaw_ref: float,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Quintic translation segment with fixed yaw reference."""
        elapsed = max(0.0, float(t - self._posture_phase_start_time))
        scale, scale_dot, scale_ddot, _scale_dddot = self._quintic_progress(min(elapsed, duration), duration)
        delta_xy = np.asarray(goal_xy, dtype=float) - np.asarray(start_xy, dtype=float)
        x = float(start_xy[0] + scale * delta_xy[0])
        y = float(start_xy[1] + scale * delta_xy[1])
        path_length = float(np.hypot(delta_xy[0], delta_xy[1]))
        v_x = scale_dot * path_length
        a_x = scale_ddot * path_length
        return x, y, float(yaw_ref), v_x, 0.0, a_x, 0.0

    # Genera heading, yaw rate e yaw acceleration della fase di rotazione usando un profilo regolare tra
    # orientamento iniziale e finale.
    def _rotation_profile(
        self,
        t: float,
        duration: float,
        hold_xy: np.ndarray,
        start_yaw: float,
        goal_yaw: float,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Quintic pure-rotation segment at fixed planar position."""
        elapsed = max(0.0, float(t - self._posture_phase_start_time))
        scale, scale_dot, scale_ddot, _scale_dddot = self._quintic_progress(min(elapsed, duration), duration)
        delta_yaw = normalize_angle(goal_yaw - start_yaw)
        yaw = normalize_angle(start_yaw + scale * delta_yaw)
        omega_z = scale_dot * delta_yaw
        alpha_z = scale_ddot * delta_yaw
        return float(hold_xy[0]), float(hold_xy[1]), yaw, 0.0, omega_z, 0.0, alpha_z

    # Gestisce la sequenza a fasi della postura in base allo stato reale del rover, passando tra avvicinamento,
    # rotazione, assestamento e mantenimento del goal.
    def _sample_posture_reference_stateful(
        self,
        t: float,
        state: np.ndarray,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Closed-loop flavored posture script that reacts to the current state estimate."""
        params = self.config.params
        x_target = self._require_float_param(params, "x", self.config.type)
        y_target = self._require_float_param(params, "y", self.config.type)
        yaw_target = self._require_float_param(params, "yaw", self.config.type)
        approach_duration = max(self._require_float_param(params, "approach_duration", self.config.type), 1.0e-6)
        rotate_duration = max(self._require_float_param(params, "rotate_duration", self.config.type), 1.0e-6)
        settle_duration = max(self._require_float_param(params, "settle_duration", self.config.type), 0.0)
        final_approach_duration = max(
            self._require_float_param(params, "final_approach_duration", self.config.type),
            0.0,
        )
        final_approach_distance = max(
            self._require_float_param(params, "final_approach_distance", self.config.type),
            0.0,
        )
        pregoal_tolerance = max(self._require_float_param(params, "pregoal_tolerance", self.config.type), 1.0e-6)
        final_tolerance = max(self._require_float_param(params, "final_tolerance", self.config.type), 1.0e-6)
        yaw_tolerance = max(self._require_float_param(params, "yaw_tolerance", self.config.type), 1.0e-6)
        linear_velocity_tolerance = max(
            self._require_float_param(params, "linear_velocity_tolerance", self.config.type),
            1.0e-6,
        )
        angular_velocity_tolerance = max(
            self._require_float_param(params, "angular_velocity_tolerance", self.config.type),
            1.0e-6,
        )

        if final_approach_duration > 0.0 and final_approach_distance > 0.0:
            backoff = min(final_approach_distance, max(0.0, float(np.hypot(x_target, y_target)) - 1.0e-6))
            pregoal_x = x_target - backoff * np.cos(yaw_target)
            pregoal_y = y_target - backoff * np.sin(yaw_target)
        else:
            pregoal_x = x_target
            pregoal_y = y_target
            backoff = 0.0

        pose = np.asarray(state[0:3], dtype=float)
        if hasattr(self.model, "body_from_state"):
            body = np.asarray(self.model.body_from_state(state), dtype=float)
            v_x = float(body[0])
            omega_z = float(body[1])
        else:
            v_x = float(state[3])
            omega_z = float(state[5])
        pregoal = np.array([pregoal_x, pregoal_y], dtype=float)
        target_xy = np.array([x_target, y_target], dtype=float)
        dist_to_pregoal = float(np.hypot(pose[0] - pregoal_x, pose[1] - pregoal_y))
        dist_to_goal = float(np.hypot(pose[0] - x_target, pose[1] - y_target))
        yaw_error = abs(normalize_angle(yaw_target - float(pose[2])))

        if self._posture_phase is None or t < self._posture_phase_start_time:
            self._reset_posture_cache()
            self._enter_posture_phase("approach", t, pose)

        # The posture logic is a small phase machine: approach a pre-goal,
        # rotate in place, optionally settle, and then do the last short
        # translation aligned with the target yaw.
        if self._posture_phase == "approach":
            if dist_to_pregoal <= pregoal_tolerance:
                self._enter_posture_phase("rotate", t, pose)
            else:
                delta_xy = pregoal - self._posture_phase_start_pose[0:2]
                heading = (
                    float(np.arctan2(delta_xy[1], delta_xy[0]))
                    if np.hypot(delta_xy[0], delta_xy[1]) > 1.0e-9
                    else yaw_target
                )
                return self._translation_profile(
                    t,
                    approach_duration,
                    self._posture_phase_start_pose[0:2],
                    pregoal,
                    heading,
                )

        if self._posture_phase == "rotate":
            elapsed = float(t - self._posture_phase_start_time)
            if (
                elapsed >= max(0.5 * rotate_duration, 0.25)
                and yaw_error <= yaw_tolerance
                and abs(omega_z) <= angular_velocity_tolerance
            ):
                self._enter_posture_phase("settle", t, pose)
            else:
                return self._rotation_profile(
                    t,
                    rotate_duration,
                    pregoal,
                    float(self._posture_phase_start_pose[2]),
                    yaw_target,
                )

        if self._posture_phase == "settle":
            elapsed = float(t - self._posture_phase_start_time)
            if (
                elapsed >= settle_duration
                and yaw_error <= yaw_tolerance
                and abs(omega_z) <= angular_velocity_tolerance
            ):
                if backoff > 1.0e-9 and final_approach_duration > 0.0:
                    self._enter_posture_phase("final_approach", t, pose)
                else:
                    self._enter_posture_phase("hold", t, pose)
            else:
                return pregoal_x, pregoal_y, yaw_target, 0.0, 0.0, 0.0, 0.0

        if self._posture_phase == "final_approach":
            if (
                dist_to_goal <= final_tolerance
                and yaw_error <= yaw_tolerance
                and abs(v_x) <= linear_velocity_tolerance
                and abs(omega_z) <= angular_velocity_tolerance
            ):
                self._enter_posture_phase("hold", t, pose)
            else:
                return self._translation_profile(
                    t,
                    final_approach_duration,
                    self._posture_phase_start_pose[0:2],
                    target_xy,
                    yaw_target,
                )

        return x_target, y_target, yaw_target, 0.0, 0.0, 0.0, 0.0

    # Calcola posizione e derivate della parametrizzazione circolare necessarie a costruire riferimenti temporali o
    # geometrici.
    def _circle_geometry(
        self,
        progress: float,
        *,
        radius: float,
        phase: float,
        center_x: float,
        center_y: float,
        direction: float,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Return circle position and first three derivatives wrt path progress."""
        theta = phase + direction * progress
        x = center_x + radius * np.cos(theta)
        y = center_y + radius * np.sin(theta)
        x_s = -radius * direction * np.sin(theta)
        y_s = radius * direction * np.cos(theta)
        x_ss = -radius * np.cos(theta)
        y_ss = -radius * np.sin(theta)
        x_sss = radius * direction * np.sin(theta)
        y_sss = -radius * direction * np.cos(theta)
        return float(x), float(y), float(x_s), float(y_s), float(x_ss), float(y_ss), float(x_sss), float(y_sss)

    # Calcola posizione e derivate analitiche della figura a otto usate da trajectory tracking e path following.
    @staticmethod
    def _figure8_geometry(
        progress: float,
        *,
        a: float,
        b: float,
        x0: float,
        y0: float,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Return figure-eight position and first three derivatives wrt progress."""
        x = x0 + a * np.sin(progress)
        y = y0 + 0.5 * b * np.sin(2.0 * progress)
        x_s = a * np.cos(progress)
        y_s = b * np.cos(2.0 * progress)
        x_ss = -a * np.sin(progress)
        y_ss = -2.0 * b * np.sin(2.0 * progress)
        x_sss = -a * np.cos(progress)
        y_sss = -4.0 * b * np.cos(2.0 * progress)
        return float(x), float(y), float(x_s), float(y_s), float(x_ss), float(y_ss), float(x_sss), float(y_sss)

    # Calcola il prodotto vettoriale scalare tra vettori planari, usato nelle formule di curvatura delle traiettorie
    # parametriche.
    @staticmethod
    def _cross2(a: np.ndarray, b: np.ndarray) -> float:
        return float(a[0] * b[1] - a[1] * b[0])

    # Verifica se il model bridge sa costruire direttamente un riferimento sull'output di look-ahead, scegliendo il
    # percorso di generazione più coerente con il modello.
    def _supports_output_reference(self) -> bool:
        """Tell whether the bridge/model can consume an output-chain reference directly."""
        return callable(getattr(self.model, "make_output_reference", None))

    # Combina geometria del path e legge temporale di avanzamento per ricavare posizione, velocità, accelerazione e
    # jerk cartesiani.
    def _compose_path_kinematics(
        self,
        geometry: tuple[float, float, float, float, float, float, float, float],
        progress_rate: float,
        progress_accel: float,
        progress_jerk: float,
    ) -> dict[str, Any]:
        """Convert path-geometry derivatives into body/output kinematics."""
        x, y, x_s, y_s, x_ss, y_ss, x_sss, y_sss = geometry
        z = np.array([x, y], dtype=float)
        z_dot = np.array([x_s * progress_rate, y_s * progress_rate], dtype=float)
        z_ddot = np.array(
            [
                x_ss * progress_rate**2 + x_s * progress_accel,
                y_ss * progress_rate**2 + y_s * progress_accel,
            ],
            dtype=float,
        )
        z_dddot = np.array(
            [
                x_sss * progress_rate**3 + 3.0 * x_ss * progress_rate * progress_accel + x_s * progress_jerk,
                y_sss * progress_rate**3 + 3.0 * y_ss * progress_rate * progress_accel + y_s * progress_jerk,
            ],
            dtype=float,
        )

        speed = float(np.hypot(z_dot[0], z_dot[1]))
        tangent = np.array([x_s, y_s], dtype=float)
        tangent_norm = float(np.hypot(tangent[0], tangent[1]))
        if speed > 1.0e-8:
            heading_vector = z_dot / speed
            yaw = float(np.arctan2(z_dot[1], z_dot[0]))
        elif tangent_norm > 1.0e-8:
            heading_vector = tangent / tangent_norm
            yaw = float(np.arctan2(tangent[1], tangent[0]))
        else:
            heading_vector = np.array([1.0, 0.0], dtype=float)
            yaw = 0.0

        # When the translational speed is small we fall back to tangent-based
        # quantities to avoid dividing by a nearly zero velocity norm.
        if speed > 1.0e-8:
            speed_sq = float(np.dot(z_dot, z_dot))
            a_x = float(np.dot(z_dot, z_ddot) / speed)
            omega_num = self._cross2(z_dot, z_ddot)
            omega_z = float(omega_num / max(speed_sq, 1.0e-9))
            omega_num_dot = self._cross2(z_dot, z_dddot)
            speed_sq_dot = 2.0 * float(np.dot(z_dot, z_ddot))
            alpha_z = float(
                (omega_num_dot * speed_sq - omega_num * speed_sq_dot) / max(speed_sq * speed_sq, 1.0e-9)
            )
        else:
            a_x = float(np.dot(heading_vector, z_ddot))
            omega_z = 0.0
            alpha_z = 0.0

        jerk_x = float(np.dot(heading_vector, z_dddot) + speed * omega_z * omega_z)
        return {
            "z": z,
            "z_dot": z_dot,
            "z_ddot": z_ddot,
            "z_dddot": z_dddot,
            "yaw": normalize_angle(yaw),
            "v_x": speed,
            "omega_z": omega_z,
            "a_x": a_x,
            "alpha_z": alpha_z,
            "jerk_x": jerk_x,
        }

    # Converte la cinematica cartesiana calcolata dal generatore nel formato di riferimento richiesto dal model
    # bridge.
    def _make_motion_reference(
        self,
        *,
        t: float,
        reference_mode: str,
        path_data: dict[str, Any],
        kinematics: dict[str, Any],
    ) -> ReferenceSample:
        """Create either an output-chain reference or a classic pose/body reference."""
        if self._supports_output_reference():
            # For Caracciolo path references we trust the output chain itself and
            # let the bridge reconstruct pose/body variables. Near the ramp start
            # the redundant explicit yaw/omega/alpha tuple becomes ill-conditioned
            # and can differ from the exact output chain by tiny floating-point
            # amounts even when the reference is theoretically correct.
            return self.model.make_output_reference(
                time=t,
                reference_mode=reference_mode,
                z=np.asarray(kinematics["z"], dtype=float),
                z_dot=np.asarray(kinematics["z_dot"], dtype=float),
                z_ddot=np.asarray(kinematics["z_ddot"], dtype=float),
                z_dddot=np.asarray(kinematics["z_dddot"], dtype=float),
                path_data=path_data,
            )
        return self.model.make_reference(
            time=t,
            reference_mode=reference_mode,
            x=float(kinematics["z"][0]),
            y=float(kinematics["z"][1]),
            yaw=float(kinematics["yaw"]),
            v_x=float(kinematics["v_x"]),
            omega_z=float(kinematics["omega_z"]),
            a_x=float(kinematics["a_x"]),
            alpha_z=float(kinematics["alpha_z"]),
            path_data=path_data,
        )

    # Valuta cerchio o figura a otto al tempo corrente e costruisce il campione completo di riferimento con derivate
    # coerenti.
    def _sample_parametric_path_reference(
        self,
        t: float,
        *,
        geometry_fn,
        nominal_rate: float,
        ramp_duration: float,
        reference_mode: str,
        path_data: dict[str, Any],
        start_delay: float = 0.0,
        initial_rate: float = 0.0,
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Sample a parametric path with a delayed smooth progress law.

        ``start_delay`` is intentionally a true hold interval: before it elapses
        the path parameter, its rate and all higher derivatives are zero.  This
        separates acquisition from periodic evaluation without changing the
        geometric path itself.
        """
        if self._motion_last_t is None or t < self._motion_last_t:
            self._reset_motion_cache()
        delay = max(float(start_delay), 0.0)
        active = float(t) >= delay
        local_t = max(float(t) - delay, 0.0)
        tau, tau_dot, tau_ddot, tau_dddot = self._smooth_time_law(local_t, ramp_duration)
        rate0 = float(initial_rate)
        rate_delta = float(nominal_rate) - rate0
        if active:
            progress = rate0 * local_t + rate_delta * tau
            progress_rate = rate0 + rate_delta * tau_dot
            progress_accel = rate_delta * tau_ddot
            progress_jerk = rate_delta * tau_dddot
        else:
            progress = 0.0
            progress_rate = 0.0
            progress_accel = 0.0
            progress_jerk = 0.0
        kinematics = self._compose_path_kinematics(
            geometry_fn(progress),
            progress_rate,
            progress_accel,
            progress_jerk,
        )
        self._motion_last_t = float(t)
        self._motion_progress = float(progress)
        self._motion_rate = float(progress_rate)
        self._motion_accel = float(progress_accel)
        self._motion_prev_omega_z = float(kinematics["omega_z"])
        resolved_path_data = dict(path_data)
        if reference_mode == "path":
            resolved_path_data["speed"] = abs(float(kinematics["v_x"]))
            resolved_path_data["progress"] = float(progress)
            resolved_path_data["progress_rate"] = float(progress_rate)
            resolved_path_data["progress_accel"] = float(progress_accel)
            resolved_path_data["progress_jerk"] = float(progress_jerk)
        reference = self._make_motion_reference(
            t=t,
            reference_mode=reference_mode,
            path_data=resolved_path_data,
            kinematics=kinematics,
        )
        return reference, resolved_path_data

    # Dispatcher interno che seleziona posture, circle, figure8 o relativi path e produce il riferimento del corpo
    # appropriato.
    def _sample_body_reference(
        self,
        t: float,
        state: np.ndarray | None = None,
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Main scenario dispatcher for all body/path/posture reference families."""
        params = self.config.params
        scenario_type = self.config.type

        if scenario_type == "circle":
            # "circle" is a body-space trajectory reference: the generator emits
            # the full pose/body chain along the circle.
            radius = self._require_float_param(params, "radius", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            phase = self._require_float_param(params, "phase", scenario_type)
            center_x = self._require_float_param(params, "center_x", scenario_type)
            center_y = self._require_float_param(params, "center_y", scenario_type)
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            start_delay = max(float(params.get("start_delay", 0.0)), 0.0)
            direction = self._require_float_param(params, "direction", scenario_type)
            path_data = {
                "path_kind": "circle",
                "radius": radius,
                "center_x": center_x,
                "center_y": center_y,
                "direction": direction,
                "phase": phase,
                "omega_nominal": abs(omega),
                "tracking_kind": "trajectory",
                "start_delay_s": start_delay,
                "ramp_duration_s": ramp_duration,
                "initial_rate_fraction": float(params.get("initial_rate_fraction", 0.0)),
                "lookahead_distance": 0.0,
                **self._zero_initial_offsets(),
                **initial_condition_path_data(params),
            }
            reference, path_data = self._sample_parametric_path_reference(
                t,
                geometry_fn=lambda s: self._circle_geometry(
                    s,
                    radius=radius,
                    phase=phase,
                    center_x=center_x,
                    center_y=center_y,
                    direction=direction,
                ),
                nominal_rate=abs(omega),
                ramp_duration=ramp_duration,
                reference_mode="body",
                path_data=path_data,
                start_delay=start_delay,
                initial_rate=abs(omega) * float(params.get("initial_rate_fraction", 0.0)),
            )
            return reference, path_data

        if scenario_type == "track_circle":
            # "track_*" scenarios expose path geometry and let the controller
            # close the loop around a path-following objective.
            radius = self._require_float_param(params, "radius", scenario_type)
            speed = self._require_float_param(params, "speed", scenario_type)
            direction = self._require_float_param(params, "direction", scenario_type)
            phase = self._require_float_param(params, "phase", scenario_type)
            center_x = self._require_float_param(params, "center_x", scenario_type)
            center_y = self._require_float_param(params, "center_y", scenario_type)
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            start_delay = max(float(params.get("start_delay", 0.0)), 0.0)
            omega = direction * speed / max(radius, 1.0e-9)
            path_data = {
                "path_kind": "circle",
                "center_x": center_x,
                "center_y": center_y,
                "radius": radius,
                "direction": direction,
                "speed": speed,
                "lookahead_distance": self._require_float_param(params, "lookahead_distance", scenario_type),
                "phase": phase,
                "omega_nominal": abs(omega),
                "tracking_kind": "path",
                "start_delay_s": start_delay,
                "ramp_duration_s": ramp_duration,
                "initial_rate_fraction": float(params.get("initial_rate_fraction", 0.0)),
                **self._zero_initial_offsets(),
                **initial_condition_path_data(params),
            }
            reference, resolved_path_data = self._sample_parametric_path_reference(
                t,
                geometry_fn=lambda s: self._circle_geometry(
                    s,
                    radius=radius,
                    phase=phase,
                    center_x=center_x,
                    center_y=center_y,
                    direction=direction,
                ),
                nominal_rate=abs(omega),
                ramp_duration=ramp_duration,
                reference_mode="path",
                path_data=path_data,
                start_delay=start_delay,
                initial_rate=abs(omega) * float(params.get("initial_rate_fraction", 0.0)),
            )
            return reference, resolved_path_data

        if scenario_type == "figure8":
            a = self._require_float_param(params, "a", scenario_type)
            b = self._require_float_param(params, "b", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            phase = float(params.get("phase", 0.0))
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            start_delay = max(float(params.get("start_delay", 0.0)), 0.0)
            path_data = {
                "path_kind": "figure8",
                "a": a,
                "b": b,
                "x0": x0,
                "y0": y0,
                "phase": phase,
                "omega_nominal": omega,
                "tracking_kind": "trajectory",
                "start_delay_s": start_delay,
                "ramp_duration_s": ramp_duration,
                "initial_rate_fraction": float(params.get("initial_rate_fraction", 0.0)),
                "projection_half_window": self._require_float_param(params, "projection_half_window", scenario_type),
                "lookahead_distance": 0.0,
                **self._zero_initial_offsets(),
                **initial_condition_path_data(params),
            }
            reference, path_data = self._sample_parametric_path_reference(
                t,
                geometry_fn=lambda s: self._figure8_geometry(
                    s + phase,
                    a=a,
                    b=b,
                    x0=x0,
                    y0=y0,
                ),
                nominal_rate=omega,
                ramp_duration=ramp_duration,
                reference_mode="body",
                path_data=path_data,
                start_delay=start_delay,
                initial_rate=omega * float(params.get("initial_rate_fraction", 0.0)),
            )
            return reference, path_data

        if scenario_type == "track_figure8":
            a = self._require_float_param(params, "a", scenario_type)
            b = self._require_float_param(params, "b", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            phase = float(params.get("phase", 0.0))
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            start_delay = max(float(params.get("start_delay", 0.0)), 0.0)
            path_data = {
                "path_kind": "figure8",
                "a": a,
                "b": b,
                "x0": x0,
                "y0": y0,
                "phase": phase,
                "omega_nominal": omega,
                "tracking_kind": "path",
                "start_delay_s": start_delay,
                "ramp_duration_s": ramp_duration,
                "initial_rate_fraction": float(params.get("initial_rate_fraction", 0.0)),
                "lookahead_distance": self._require_float_param(params, "lookahead_distance", scenario_type),
                "projection_half_window": self._require_float_param(params, "projection_half_window", scenario_type),
                "initial_offset_x": float(params.get("initial_offset_x", 0.0)),
                "initial_offset_y": float(params.get("initial_offset_y", 0.0)),
                "initial_offset_yaw": float(params.get("initial_offset_yaw", 0.0)),
                "initial_offset_eta1": float(params.get("initial_offset_eta1", 0.0)),
                "initial_offset_eta2": float(params.get("initial_offset_eta2", 0.0)),
                "initial_offset_xi": float(params.get("initial_offset_xi", 0.0)),
                **initial_condition_path_data(params),
            }
            reference, path_data = self._sample_parametric_path_reference(
                t,
                geometry_fn=lambda s: self._figure8_geometry(
                    s + phase,
                    a=a,
                    b=b,
                    x0=x0,
                    y0=y0,
                ),
                nominal_rate=omega,
                ramp_duration=ramp_duration,
                reference_mode="path",
                path_data=path_data,
                start_delay=start_delay,
                initial_rate=omega * float(params.get("initial_rate_fraction", 0.0)),
            )
            return reference, path_data

        if scenario_type == "posture":
            # Posture references can be purely geometric, open loop, or
            # state-dependent depending on the bridge/model capabilities.
            if bool(getattr(self.model, "_pure_posture_reference", False)):
                x = self._require_float_param(params, "x", scenario_type)
                y = self._require_float_param(params, "y", scenario_type)
                yaw = self._require_float_param(params, "yaw", scenario_type)
                v_x = 0.0
                omega_z = 0.0
                a_x = 0.0
                alpha_z = 0.0
            elif state is not None:
                x, y, yaw, v_x, omega_z, a_x, alpha_z = self._sample_posture_reference_stateful(t, state)
            else:
                x, y, yaw, v_x, omega_z, a_x, alpha_z = self._sample_posture_reference(t)
            reference = self.model.make_reference(
                time=t,
                x=x,
                y=y,
                yaw=yaw,
                v_x=v_x,
                omega_z=omega_z,
                a_x=a_x,
                alpha_z=alpha_z,
                path_data={
                    "task_kind": "posture",
                    "x_goal": self._require_float_param(params, "x", scenario_type),
                    "y_goal": self._require_float_param(params, "y", scenario_type),
                    "yaw_goal": self._require_float_param(params, "yaw", scenario_type),
                    **self._zero_initial_offsets(),
                    **initial_condition_path_data(params),
                },
            )
            return reference, dict(reference.path_data)

        raise ValueError(f"Unsupported scenario type: {scenario_type}")

    # Punto di ingresso usato dal simulatore: genera il campione di riferimento al tempo corrente, tenendo conto
    # dello stato reale quando il task è state-dependent.
    def sample(
        self,
        t: float,
        wheel_theta: np.ndarray | None = None,
        state: np.ndarray | None = None,
    ) -> ReferenceSample:
        """Return the reference required at time ``t``."""
        reference, path_data = self._sample_body_reference(t, state=state)
        if isinstance(reference, ReferenceSample):
            if wheel_theta is not None:
                reference.wheel_theta = np.asarray(wheel_theta, dtype=float)
            reference.path_data = dict(path_data)
        return reference
