# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Shared scenario-to-reference conversion utilities.

This module is the generic trajectory/reference generator used by both the
Trojnacki and Caracciolo scenario packages. It has three main responsibilities:

1. load one YAML scenario into a typed `ScenarioConfig`;
2. synthesize the corresponding reference trajectory or wheel-bench profile;
3. attach enough `path_data` metadata so controllers and bridges know how to
   interpret the reference (trajectory tracking, path following, posture, or
   identification excitation).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scout_controllers.common_math import normalize_angle
from scout_controllers.control_types import ReferenceSample


@dataclass
class ScenarioConfig:
    """Minimal typed view of one scenario YAML entry."""

    name: str
    type: str
    duration: float
    params: dict[str, Any]


class TrajectoryGenerator:
    """Common generator for nominal motion, path, posture, and bench scenarios."""

    def __init__(
        self,
        model: Any | None = None,
        config: ScenarioConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or ScenarioConfig(
            name="straight_default",
            type="straight",
            duration=8.0,
            params={"speed": 0.35, "yaw0": 0.0, "x0": 0.0, "y0": 0.0},
        )
        # Wheel-bench caches keep track of integrated wheel angle/state between
        # successive calls to `sample()`.
        self._wheel_bench_last_t: float | None = None
        self._wheel_bench_last_omega = np.zeros(4, dtype=float)
        self._wheel_bench_last_alpha = np.zeros(4, dtype=float)
        self._wheel_bench_last_body = np.zeros(2, dtype=float)
        self._wheel_bench_theta = np.zeros(4, dtype=float)
        self._wheel_bench_pose = np.zeros(3, dtype=float)
        # Motion caches store the current progress along a parametric path so
        # governed and modulated trajectories can evolve smoothly over time.
        self._motion_last_t: float | None = None
        self._motion_progress: float = 0.0
        self._motion_rate: float = 0.0
        self._motion_accel: float = 0.0
        self._motion_prev_current = np.zeros(4, dtype=float)
        self._motion_prev_omega_z: float = 0.0
        # Identification caches integrate the synthetic vehicle pose/body state
        # associated with reference excitations.
        self._identification_last_t: float | None = None
        self._identification_pose = np.zeros(3, dtype=float)
        self._identification_last_body = np.zeros(2, dtype=float)
        # Posture references use an explicit phase machine.
        self._posture_phase: str | None = None
        self._posture_phase_start_time: float = 0.0
        self._posture_phase_start_pose = np.zeros(3, dtype=float)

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

    @staticmethod
    def _require_param(params: dict[str, Any], key: str, scenario_type: str) -> Any:
        if key not in params:
            raise KeyError(f"Scenario '{scenario_type}' is missing required parameter '{key}'")
        return params[key]

    @classmethod
    def _require_float_param(cls, params: dict[str, Any], key: str, scenario_type: str) -> float:
        return float(cls._require_param(params, key, scenario_type))

    @classmethod
    def _require_bool_param(cls, params: dict[str, Any], key: str, scenario_type: str) -> bool:
        value = cls._require_param(params, key, scenario_type)
        if not isinstance(value, bool):
            raise TypeError(f"Scenario '{scenario_type}' parameter '{key}' must be a boolean")
        return value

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

    def _reset_motion_cache(self) -> None:
        """Reset path-progress memory for parametric-motion scenarios."""
        self._motion_last_t = None
        self._motion_progress = 0.0
        self._motion_rate = 0.0
        self._motion_accel = 0.0
        self._motion_prev_current.fill(0.0)
        self._motion_prev_omega_z = 0.0

    def _reset_posture_cache(self) -> None:
        """Reset the stateful phase machine used by posture scenarios."""
        self._posture_phase = None
        self._posture_phase_start_time = 0.0
        self._posture_phase_start_pose.fill(0.0)

    def _reset_identification_excitation_cache(self) -> None:
        """Reset synthetic pose/body integration for identification references."""
        self._identification_last_t = None
        self._identification_pose.fill(0.0)
        self._identification_last_body.fill(0.0)

    def _sample_identification_excitation_reference(
        self,
        t: float,
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Base-class guard for Caracciolo-only identification scenarios."""
        raise ValueError(
            "Scenario 'caracciolo_identification_excitation' is only supported by TrajectoryGeneratorCaracciolo."
        )

    @staticmethod
    def _identification_multisine(
        t: float,
        components: list[dict[str, Any]],
    ) -> tuple[float, float, float]:
        """Evaluate one multisine block together with its first two derivatives."""
        value = 0.0
        value_dot = 0.0
        value_ddot = 0.0
        for component in components:
            amplitude = float(component.get("amp", 0.0))
            frequency = float(component.get("freq", 0.0))
            phase = float(component.get("phase", 0.0))
            omega = 2.0 * np.pi * frequency
            arg = omega * float(t) + phase
            value += amplitude * np.sin(arg)
            value_dot += amplitude * omega * np.cos(arg)
            value_ddot -= amplitude * (omega**2) * np.sin(arg)
        return float(value), float(value_dot), float(value_ddot)

    @staticmethod
    def _identification_linear_chirp(
        t: float,
        chirp: dict[str, Any] | None,
        duration: float,
    ) -> tuple[float, float, float]:
        """Evaluate one linear chirp block and its first two derivatives."""
        if chirp is None:
            return 0.0, 0.0, 0.0
        amplitude = float(chirp.get("amp", 0.0))
        f0 = float(chirp.get("f0", 0.0))
        f1 = float(chirp.get("f1", f0))
        phase0 = float(chirp.get("phase", 0.0))
        chirp_duration = max(float(chirp.get("duration", duration)), 1.0e-6)
        tau = float(np.clip(t, 0.0, chirp_duration))
        slope = (f1 - f0) / chirp_duration
        phase = 2.0 * np.pi * (f0 * tau + 0.5 * slope * tau * tau) + phase0
        phase_dot = 2.0 * np.pi * (f0 + slope * tau)
        phase_ddot = 2.0 * np.pi * slope
        value = amplitude * np.sin(phase)
        value_dot = amplitude * np.cos(phase) * phase_dot
        value_ddot = amplitude * (-np.sin(phase) * phase_dot * phase_dot + np.cos(phase) * phase_ddot)
        return float(value), float(value_dot), float(value_ddot)

    def _identification_signal(
        self,
        t: float,
        *,
        bias: float,
        components: list[dict[str, Any]],
        chirp: dict[str, Any] | None,
        ramp_duration: float,
    ) -> tuple[float, float, float, float]:
        """Compose bias, multisine/chirp excitation, and smooth ramp into one signal."""
        duration = max(float(self.config.duration), 1.0e-6)
        multi, multi_dot, multi_ddot = self._identification_multisine(t, components)
        chirp_value, chirp_dot, chirp_ddot = self._identification_linear_chirp(t, chirp, duration)
        excitation = multi + chirp_value
        excitation_dot = multi_dot + chirp_dot
        excitation_ddot = multi_ddot + chirp_ddot
        scale, scale_dot, scale_ddot, _scale_dddot = self._quintic_progress(t, ramp_duration)
        value = float(bias + scale * excitation)
        value_dot = float(scale_dot * excitation + scale * excitation_dot)
        value_ddot = float(scale_ddot * excitation + 2.0 * scale_dot * excitation_dot + scale * excitation_ddot)
        return value, value_dot, value_ddot, excitation

    def _sample_trojnacki_identification_excitation_reference(
        self,
        t: float,
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Build rover-level Trojnacki identification references in body coordinates."""
        params = self.config.params
        scenario_type = self.config.type
        scenario_group = str(self._require_param(params, "scenario_group", scenario_type)).strip().lower()
        excitation_profile = str(self._require_param(params, "excitation_profile", scenario_type)).strip().lower()
        ramp_duration = max(float(params.get("ramp_duration", 0.0)), 0.0)
        x0 = float(params.get("x0", 0.0))
        y0 = float(params.get("y0", 0.0))
        yaw0 = float(params.get("yaw0", 0.0))
        common_bias = float(params.get("common_bias", 0.0))
        differential_bias = float(params.get("differential_bias", 0.0))
        common_components = list(params.get("common_components", []))
        differential_components = list(params.get("differential_components", []))
        common_chirp = params.get("common_chirp")
        differential_chirp = params.get("differential_chirp")

        if self._identification_last_t is None or t < self._identification_last_t:
            self._reset_identification_excitation_cache()
            self._identification_pose[:] = np.array([x0, y0, yaw0], dtype=float)

        v_x, a_x, _v_ddot_unused, common_component = self._identification_signal(
            t,
            bias=common_bias,
            components=common_components,
            chirp=common_chirp,
            ramp_duration=ramp_duration,
        )
        omega_z, alpha_z, _omega_ddot_unused, differential_component = self._identification_signal(
            t,
            bias=differential_bias,
            components=differential_components,
            chirp=differential_chirp,
            ramp_duration=ramp_duration,
        )

        # The synthetic body command is integrated into a pose trajectory so the
        # rest of the stack can consume it like any other reference.
        if self._identification_last_t is None:
            self._identification_last_t = float(t)
            self._identification_last_body[:] = np.array([v_x, omega_z], dtype=float)
        else:
            dt = float(t - self._identification_last_t)
            if dt > 0.0:
                v_prev = float(self._identification_last_body[0])
                v_now = float(v_x)
                omega_prev = float(self._identification_last_body[1])
                omega_now = float(omega_z)
                yaw_mid = float(self._identification_pose[2] + 0.25 * (omega_prev + omega_now) * dt)
                self._identification_pose[0] += 0.5 * (v_prev + v_now) * np.cos(yaw_mid) * dt
                self._identification_pose[1] += 0.5 * (v_prev + v_now) * np.sin(yaw_mid) * dt
                self._identification_pose[2] = normalize_angle(
                    float(self._identification_pose[2] + 0.5 * (omega_prev + omega_now) * dt)
                )
                self._identification_last_t = float(t)
                self._identification_last_body[:] = np.array([v_x, omega_z], dtype=float)

        path_data = {
            "task_kind": "identification_excitation",
            "tracking_kind": "trajectory",
            "excitation_group": scenario_group,
            "excitation_profile": excitation_profile,
            "common_component_ref": float(common_component),
            "differential_component_ref": float(differential_component),
            "common_bias_ref": common_bias,
            "differential_bias_ref": differential_bias,
            **self._zero_initial_offsets(),
        }
        reference = self.model.make_reference(
            time=t,
            reference_mode="body",
            x=float(self._identification_pose[0]),
            y=float(self._identification_pose[1]),
            yaw=float(self._identification_pose[2]),
            v_x=float(v_x),
            omega_z=float(omega_z),
            a_x=float(a_x),
            alpha_z=float(alpha_z),
            path_data=path_data,
        )
        return reference, path_data

    def _enter_posture_phase(self, phase: str, t: float, pose: np.ndarray) -> None:
        """Advance the posture phase machine and latch its new entry state."""
        self._posture_phase = str(phase)
        self._posture_phase_start_time = float(t)
        self._posture_phase_start_pose = np.asarray(pose, dtype=float).copy()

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

    @staticmethod
    def _cross2(a: np.ndarray, b: np.ndarray) -> float:
        return float(a[0] * b[1] - a[1] * b[0])

    def _supports_output_reference(self) -> bool:
        """Tell whether the bridge/model can consume an output-chain reference directly."""
        return callable(getattr(self.model, "make_output_reference", None))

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

    def _compose_body_reference(
        self,
        geometry: tuple[float, float, float, float, float, float, float, float],
        progress_rate: float,
        progress_accel: float,
        progress_jerk: float,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Lightweight tuple wrapper over `_compose_path_kinematics()`."""
        kinematics = self._compose_path_kinematics(
            geometry,
            progress_rate,
            progress_accel,
            progress_jerk,
        )
        return (
            float(kinematics["z"][0]),
            float(kinematics["z"][1]),
            float(kinematics["yaw"]),
            float(kinematics["v_x"]),
            float(kinematics["omega_z"]),
            float(kinematics["a_x"]),
            float(kinematics["alpha_z"]),
        )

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

    def _sample_parametric_path_reference(
        self,
        t: float,
        *,
        geometry_fn,
        nominal_rate: float,
        ramp_duration: float,
        reference_mode: str,
        path_data: dict[str, Any],
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Sample a parametric path with a smooth progress law and optional path metadata."""
        if self._motion_last_t is None or t < self._motion_last_t:
            self._reset_motion_cache()
        dt = 0.0 if self._motion_last_t is None else float(max(t - self._motion_last_t, 0.0))
        tau, tau_dot, tau_ddot, tau_dddot = self._smooth_time_law(t, ramp_duration)
        progress = nominal_rate * tau
        progress_rate = nominal_rate * tau_dot
        progress_accel = nominal_rate * tau_ddot
        progress_jerk = nominal_rate * tau_dddot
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

    def _estimate_reference_actuation(
        self,
        v_x: float,
        omega_z: float,
        a_x: float,
        alpha_z: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Estimate wheel/current/voltage demand implied by one body reference sample."""
        wheel_omega, wheel_alpha = self.model.body_to_wheel_reference(v_x, omega_z, a_x, alpha_z)
        cfg = self.model.config
        normal_force = np.full(4, cfg.m_R * 9.81 / 4.0, dtype=float)
        longitudinal_force = cfg.m_R * a_x / 4.0
        yaw_force_delta = 0.5 * cfg.I_Rz * alpha_z / max(cfg.W, 1.0e-9)
        f_left = longitudinal_force - yaw_force_delta
        f_right = longitudinal_force + yaw_force_delta
        f_aix = np.array([f_left, f_right, f_left, f_right], dtype=float)
        omega_sign = wheel_omega.copy()
        near_zero = np.abs(omega_sign) < 1.0e-6
        omega_sign[near_zero] = np.sign(wheel_alpha[near_zero]) * 1.0e-6
        tau_ref = self.model.wheel.compute_required_torque(
            wheel_alpha,
            f_aix,
            normal_force,
            cfg.wheel_radii,
            omega_sign,
        )
        current_ref = tau_ref / self.model.effective_torque_constant()
        if dt > 0.0:
            current_dot_ref = (current_ref - self._motion_prev_current) / dt
        else:
            current_dot_ref = np.zeros_like(current_ref)
        _, voltage_ref = self.model.drive.inverse_model(tau_ref, wheel_omega, current_dot_ref)
        return wheel_omega, wheel_alpha, current_ref, voltage_ref

    def _is_reference_feasible(
        self,
        v_x: float,
        omega_z: float,
        a_x: float,
        alpha_z: float,
        dt: float,
        *,
        margin: float,
    ) -> bool:
        """Check whether a reference sample stays inside nominal actuation envelopes."""
        wheel_omega, wheel_alpha, current_ref, voltage_ref = self._estimate_reference_actuation(
            v_x,
            omega_z,
            a_x,
            alpha_z,
            dt,
        )
        cfg = self.model.config
        speed_limit = margin * cfg.max_voltage / max(cfg.k_e * cfg.n_d, 1.0e-9)
        current_limit = margin * cfg.max_voltage / max(cfg.R_d, 1.0e-9)
        torque_limit = self.model.effective_torque_constant() * current_limit
        alpha_limit = torque_limit / max(cfg.I_Wy, 1.0e-9)
        voltage_limit = margin * cfg.max_voltage
        return bool(
            np.all(np.abs(wheel_omega) <= speed_limit + 1.0e-9)
            and np.all(np.abs(wheel_alpha) <= alpha_limit + 1.0e-9)
            and np.all(np.abs(current_ref) <= current_limit + 1.0e-9)
            and np.all(np.abs(voltage_ref) <= voltage_limit + 1.0e-9)
        )

    def _sample_governed_path_reference(
        self,
        t: float,
        *,
        geometry_fn,
        nominal_rate: float,
        nominal_rate_dot: float,
        feasibility_margin: float,
        reference_mode: str,
        path_data: dict[str, Any],
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Binary-search a feasible path-speed scale for governed path scenarios."""
        if self._motion_last_t is None or t < self._motion_last_t:
            self._reset_motion_cache()
        best_scale = 0.0
        best_candidate: tuple[float, float, float, float, float, float, float] | None = None
        best_current = np.zeros(4, dtype=float)
        high = 1.0
        low = 0.0
        # The governor searches only over a scalar speed scale, keeping the path
        # geometry fixed while shrinking its temporal evolution until the
        # implied wheel/current/voltage demands become feasible.
        for _ in range(24):
            scale = 0.5 * (low + high)
            target_rate = scale * nominal_rate
            if self._motion_last_t is not None:
                dt = float(max(t - self._motion_last_t, 0.0))
            else:
                dt = 0.0
            if dt > 0.0:
                actual_accel = (target_rate - self._motion_rate) / dt
                progress = self._motion_progress + 0.5 * (self._motion_rate + target_rate) * dt
                progress_jerk = (actual_accel - self._motion_accel) / dt
            else:
                actual_accel = scale * nominal_rate_dot
                progress = self._motion_progress
                progress_jerk = 0.0
            candidate = self._compose_body_reference(
                geometry_fn(progress),
                target_rate,
                actual_accel,
                progress_jerk,
            )
            feasible = self._is_reference_feasible(
                candidate[3],
                candidate[4],
                candidate[5],
                candidate[6],
                dt,
                margin=feasibility_margin,
            )
            if feasible:
                low = scale
                best_scale = scale
                best_candidate = candidate
            else:
                high = scale

        if self._motion_last_t is not None:
            dt = float(max(t - self._motion_last_t, 0.0))
        else:
            dt = 0.0

        if best_candidate is None:
            target_rate = 0.0
            actual_accel = -self._motion_rate / max(dt, 1.0e-6) if dt > 0.0 else 0.0
            progress = self._motion_progress
            progress_jerk = 0.0
            best_candidate = self._compose_body_reference(
                geometry_fn(progress),
                target_rate,
                actual_accel,
                progress_jerk,
            )
            best_current = np.zeros(4, dtype=float)
        else:
            target_rate = best_scale * nominal_rate
            if dt > 0.0:
                actual_accel = (target_rate - self._motion_rate) / dt
                progress = self._motion_progress + 0.5 * (self._motion_rate + target_rate) * dt
                progress_jerk = (actual_accel - self._motion_accel) / dt
            else:
                actual_accel = best_scale * nominal_rate_dot
                progress = self._motion_progress
                progress_jerk = 0.0
            best_candidate = self._compose_body_reference(
                geometry_fn(progress),
                target_rate,
                actual_accel,
                progress_jerk,
            )
            _, _, best_current, _ = self._estimate_reference_actuation(
                best_candidate[3],
                best_candidate[4],
                best_candidate[5],
                best_candidate[6],
                dt,
            )

        final_kinematics = self._compose_path_kinematics(
            geometry_fn(progress),
            target_rate,
            actual_accel,
            progress_jerk,
        )
        self._motion_last_t = float(t)
        self._motion_progress = float(progress)
        self._motion_rate = float(target_rate)
        self._motion_accel = float(actual_accel)
        self._motion_prev_current = best_current.copy()
        self._motion_prev_omega_z = float(final_kinematics["omega_z"])
        resolved_path_data = dict(path_data)
        if reference_mode == "path":
            resolved_path_data["speed"] = abs(float(final_kinematics["v_x"]))
            resolved_path_data["progress"] = float(progress)
            resolved_path_data["progress_rate"] = float(target_rate)
            resolved_path_data["progress_accel"] = float(actual_accel)
            resolved_path_data["progress_jerk"] = float(progress_jerk)

        reference = self._make_motion_reference(
            t=t,
            reference_mode=reference_mode,
            path_data=resolved_path_data,
            kinematics=final_kinematics,
        )
        return reference, resolved_path_data

    def _sample_body_reference(
        self,
        t: float,
        state: np.ndarray | None = None,
    ) -> tuple[ReferenceSample, dict[str, Any]]:
        """Main scenario dispatcher for all body/path/posture reference families."""
        params = self.config.params
        scenario_type = self.config.type
        if scenario_type == "straight":
            speed = self._require_float_param(params, "speed", scenario_type)
            yaw0 = self._require_float_param(params, "yaw0", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            path_data = {
                "path_kind": "line",
                "point_x": x0,
                "point_y": y0,
                "direction_x": float(np.cos(yaw0)),
                "direction_y": float(np.sin(yaw0)),
                "speed": abs(speed),
                "tracking_kind": "trajectory",
                **self._zero_initial_offsets(),
            }
            x = x0 + speed * t * np.cos(yaw0)
            y = y0 + speed * t * np.sin(yaw0)
            reference = self.model.make_reference(
                time=t,
                x=x,
                y=y,
                yaw=yaw0,
                v_x=speed,
                omega_z=0.0,
                a_x=0.0,
                alpha_z=0.0,
                path_data=path_data,
            )
            return reference, path_data

        if scenario_type == "straight_accel_decel":
            # The translational progress is integrated analytically so the
            # reference remains self-consistent with its commanded speed law.
            speed_bias = self._require_float_param(params, "speed_bias", scenario_type)
            speed_amplitude = self._require_float_param(params, "speed_amplitude", scenario_type)
            yaw0 = self._require_float_param(params, "yaw0", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            duration = max(float(self.config.duration), 1.0e-6)
            omega_mod = 2.0 * np.pi / duration
            phase = omega_mod * t
            speed = max(speed_bias + speed_amplitude * np.sin(phase), 0.0)
            a_x = speed_amplitude * omega_mod * np.cos(phase)
            jerk_x = -speed_amplitude * (omega_mod**2) * np.sin(phase)
            progress = speed_bias * t + (speed_amplitude / omega_mod) * (1.0 - np.cos(phase))
            path_data = {
                "path_kind": "line",
                "point_x": x0,
                "point_y": y0,
                "direction_x": float(np.cos(yaw0)),
                "direction_y": float(np.sin(yaw0)),
                "speed_bias": speed_bias,
                "speed_amplitude": speed_amplitude,
                "tracking_kind": "trajectory",
                **self._zero_initial_offsets(),
            }
            reference_kwargs = {
                "time": t,
                "x": x0 + progress * np.cos(yaw0),
                "y": y0 + progress * np.sin(yaw0),
                "yaw": yaw0,
                "v_x": speed,
                "omega_z": 0.0,
                "a_x": a_x,
                "alpha_z": 0.0,
                "path_data": path_data,
            }
            if self._supports_output_reference():
                reference_kwargs["jerk_x"] = jerk_x
            reference = self.model.make_reference(
                **reference_kwargs,
            )
            return reference, path_data

        if scenario_type == "in_place_turn":
            yaw_rate = self._require_float_param(params, "yaw_rate", scenario_type)
            yaw0 = self._require_float_param(params, "yaw0", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            path_data = {
                "path_kind": "turn",
                "tracking_kind": "trajectory",
                "lookahead_distance": 0.0,
                **self._zero_initial_offsets(),
            }
            reference = self.model.make_reference(
                time=t,
                x=x0,
                y=y0,
                yaw=yaw0 + yaw_rate * t,
                v_x=0.0,
                omega_z=yaw_rate,
                a_x=0.0,
                alpha_z=0.0,
                path_data=path_data,
            )
            return reference, path_data

        if scenario_type == "circle":
            # "circle" is a body-space trajectory reference: the generator emits
            # the full pose/body chain along the circle.
            radius = self._require_float_param(params, "radius", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            phase = self._require_float_param(params, "phase", scenario_type)
            center_x = self._require_float_param(params, "center_x", scenario_type)
            center_y = self._require_float_param(params, "center_y", scenario_type)
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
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
                "lookahead_distance": 0.0,
                **self._zero_initial_offsets(),
            }
            if self._require_bool_param(params, "use_governor", scenario_type):
                ramp_scale, ramp_scale_dot, _ramp_scale_ddot, _ramp_scale_dddot = self._quintic_progress(t, ramp_duration)
                reference, path_data = self._sample_governed_path_reference(
                    t,
                    geometry_fn=lambda s: self._circle_geometry(
                        s,
                        radius=radius,
                        phase=phase,
                        center_x=center_x,
                        center_y=center_y,
                        direction=direction,
                    ),
                    nominal_rate=abs(omega) * ramp_scale,
                    nominal_rate_dot=abs(omega) * ramp_scale_dot,
                    feasibility_margin=self._require_float_param(params, "feasibility_margin", scenario_type),
                    reference_mode="body",
                    path_data=path_data,
                )
            else:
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
                **self._zero_initial_offsets(),
            }
            if self._require_bool_param(params, "use_governor", scenario_type):
                ramp_scale, ramp_scale_dot, _ramp_scale_ddot, _ramp_scale_dddot = self._quintic_progress(t, ramp_duration)
                reference, resolved_path_data = self._sample_governed_path_reference(
                    t,
                    geometry_fn=lambda s: self._circle_geometry(
                        s,
                        radius=radius,
                        phase=phase,
                        center_x=center_x,
                        center_y=center_y,
                        direction=direction,
                    ),
                    nominal_rate=abs(omega) * ramp_scale,
                    nominal_rate_dot=abs(omega) * ramp_scale_dot,
                    feasibility_margin=self._require_float_param(params, "feasibility_margin", scenario_type),
                    reference_mode="path",
                    path_data=path_data,
                )
            else:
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
                )
            return reference, resolved_path_data

        if scenario_type == "figure8":
            a = self._require_float_param(params, "a", scenario_type)
            b = self._require_float_param(params, "b", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            path_data = {
                "path_kind": "figure8",
                "a": a,
                "b": b,
                "x0": x0,
                "y0": y0,
                "omega_nominal": omega,
                "tracking_kind": "trajectory",
                "projection_half_window": self._require_float_param(params, "projection_half_window", scenario_type),
                "lookahead_distance": 0.0,
                **self._zero_initial_offsets(),
            }
            if self._require_bool_param(params, "use_governor", scenario_type):
                ramp_scale, ramp_scale_dot, _ramp_scale_ddot, _ramp_scale_dddot = self._quintic_progress(t, ramp_duration)
                reference, path_data = self._sample_governed_path_reference(
                    t,
                    geometry_fn=lambda s: self._figure8_geometry(
                        s,
                        a=a,
                        b=b,
                        x0=x0,
                        y0=y0,
                    ),
                    nominal_rate=omega * (ramp_scale if ramp_duration > 0.0 else 1.0),
                    nominal_rate_dot=omega * ramp_scale_dot if ramp_duration > 0.0 else 0.0,
                    feasibility_margin=self._require_float_param(params, "feasibility_margin", scenario_type),
                    reference_mode="body",
                    path_data=path_data,
                )
            else:
                reference, path_data = self._sample_parametric_path_reference(
                    t,
                    geometry_fn=lambda s: self._figure8_geometry(
                        s,
                        a=a,
                        b=b,
                        x0=x0,
                        y0=y0,
                    ),
                    nominal_rate=omega,
                    ramp_duration=ramp_duration,
                    reference_mode="body",
                    path_data=path_data,
                )
            return reference, path_data

        if scenario_type == "track_figure8":
            a = self._require_float_param(params, "a", scenario_type)
            b = self._require_float_param(params, "b", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            path_data = {
                "path_kind": "figure8",
                "a": a,
                "b": b,
                "x0": x0,
                "y0": y0,
                "omega_nominal": omega,
                "tracking_kind": "path",
                "lookahead_distance": self._require_float_param(params, "lookahead_distance", scenario_type),
                "projection_half_window": self._require_float_param(params, "projection_half_window", scenario_type),
                "initial_offset_x": self._require_float_param(params, "initial_offset_x", scenario_type),
                "initial_offset_y": self._require_float_param(params, "initial_offset_y", scenario_type),
                "initial_offset_yaw": self._require_float_param(params, "initial_offset_yaw", scenario_type),
                "initial_offset_eta1": self._require_float_param(params, "initial_offset_eta1", scenario_type),
                "initial_offset_eta2": self._require_float_param(params, "initial_offset_eta2", scenario_type),
                "initial_offset_xi": self._require_float_param(params, "initial_offset_xi", scenario_type),
            }
            if self._require_bool_param(params, "use_governor", scenario_type):
                ramp_scale, ramp_scale_dot, _ramp_scale_ddot, _ramp_scale_dddot = self._quintic_progress(t, ramp_duration)
                reference, path_data = self._sample_governed_path_reference(
                    t,
                    geometry_fn=lambda s: self._figure8_geometry(
                        s,
                        a=a,
                        b=b,
                        x0=x0,
                        y0=y0,
                    ),
                    nominal_rate=omega * (ramp_scale if ramp_duration > 0.0 else 1.0),
                    nominal_rate_dot=omega * ramp_scale_dot if ramp_duration > 0.0 else 0.0,
                    feasibility_margin=self._require_float_param(params, "feasibility_margin", scenario_type),
                    reference_mode="path",
                    path_data=path_data,
                )
            else:
                reference, path_data = self._sample_parametric_path_reference(
                    t,
                    geometry_fn=lambda s: self._figure8_geometry(
                        s,
                        a=a,
                        b=b,
                        x0=x0,
                        y0=y0,
                    ),
                    nominal_rate=omega,
                    ramp_duration=ramp_duration,
                    reference_mode="path",
                    path_data=path_data,
                )
            return reference, path_data

        if scenario_type == "figure8_speed_modulated":
            # Here the geometry is still the same figure-eight, but progress
            # itself is modulated so the local speed varies over the path.
            if self._motion_last_t is None or t < self._motion_last_t:
                self._reset_motion_cache()
            dt = 0.0 if self._motion_last_t is None else float(max(t - self._motion_last_t, 0.0))
            a = self._require_float_param(params, "a", scenario_type)
            b = self._require_float_param(params, "b", scenario_type)
            omega = self._require_float_param(params, "omega", scenario_type)
            x0 = self._require_float_param(params, "x0", scenario_type)
            y0 = self._require_float_param(params, "y0", scenario_type)
            ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
            modulation_amplitude = self._require_float_param(params, "speed_modulation", scenario_type)
            modulation_multiplier = self._require_float_param(params, "modulation_multiplier", scenario_type)
            tau, tau_dot, tau_ddot, tau_dddot = self._smooth_time_law(t, ramp_duration)
            base_progress = omega * tau
            base_rate = omega * tau_dot
            base_accel = omega * tau_ddot
            base_jerk = omega * tau_dddot
            mod_freq = modulation_multiplier * 2.0 * np.pi / max(float(self.config.duration), 1.0e-6)
            modulation = modulation_amplitude * (1.0 - np.cos(mod_freq * t)) / max(mod_freq, 1.0e-6)
            modulation_rate = modulation_amplitude * np.sin(mod_freq * t)
            modulation_accel = modulation_amplitude * mod_freq * np.cos(mod_freq * t)
            modulation_jerk = -modulation_amplitude * (mod_freq**2) * np.sin(mod_freq * t)
            progress = base_progress + modulation
            progress_rate = base_rate + modulation_rate
            progress_accel = base_accel + modulation_accel
            progress_jerk = base_jerk + modulation_jerk
            kinematics = self._compose_path_kinematics(
                self._figure8_geometry(progress, a=a, b=b, x0=x0, y0=y0),
                progress_rate,
                progress_accel,
                progress_jerk,
            )
            self._motion_last_t = float(t)
            self._motion_progress = float(progress)
            self._motion_rate = float(progress_rate)
            self._motion_accel = float(progress_accel)
            self._motion_prev_omega_z = float(kinematics["omega_z"])
            path_data = {
                "path_kind": "figure8",
                "a": a,
                "b": b,
                "x0": x0,
                "y0": y0,
                "omega_nominal": omega,
                "speed_modulation": modulation_amplitude,
                "modulation_multiplier": modulation_multiplier,
                "tracking_kind": "trajectory",
                "projection_half_window": self._require_float_param(params, "projection_half_window", scenario_type),
                "lookahead_distance": 0.0,
                **self._zero_initial_offsets(),
            }
            reference = self._make_motion_reference(
                t=t,
                reference_mode="body",
                path_data=path_data,
                kinematics=kinematics,
            )
            return reference, path_data

        if scenario_type == "trojnacki_identification_excitation":
            reference, path_data = self._sample_trojnacki_identification_excitation_reference(t)
            return reference, path_data

        if scenario_type == "caracciolo_identification_excitation":
            reference, path_data = self._sample_identification_excitation_reference(t)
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
                },
            )
            return reference, dict(reference.path_data)

        raise ValueError(f"Unsupported scenario type: {scenario_type}")

    @staticmethod
    def _as_wheel_vector(value: Any, *, default: float = 0.0) -> np.ndarray:
        """Broadcast scalar or axle-symmetric values to the 4-wheel convention."""
        if value is None:
            return np.full(4, default, dtype=float)
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            return np.full(4, float(array), dtype=float)
        if array.shape == (2,):
            return np.array([array[0], array[1], array[0], array[1]], dtype=float)
        if array.shape == (4,):
            return array.astype(float, copy=False)
        raise ValueError(f"Expected scalar, 2-vector or 4-vector wheel parameter, got shape {array.shape}")

    @staticmethod
    def _smooth_ramp(t: float, duration: float) -> tuple[float, float]:
        """Cubic ramp used by wheel-bench profiles for a simpler start-up."""
        if duration <= 0.0:
            return 1.0, 0.0
        if t <= 0.0:
            return 0.0, 0.0
        if t >= duration:
            return 1.0, 0.0
        xi = t / duration
        scale = 3.0 * xi**2 - 2.0 * xi**3
        scale_dot = (6.0 * xi - 6.0 * xi**2) / duration
        return scale, scale_dot

    def _reset_wheel_bench_cache(self) -> None:
        """Reset integrated bench wheel state when time restarts."""
        self._wheel_bench_last_t = None
        self._wheel_bench_last_omega.fill(0.0)
        self._wheel_bench_last_alpha.fill(0.0)
        self._wheel_bench_last_body.fill(0.0)
        self._wheel_bench_theta.fill(0.0)
        self._wheel_bench_pose.fill(0.0)

    def _wheel_bench_command_mode(self) -> str:
        """Return whether the bench scenario is specified in wheel or current mode."""
        return str(self.config.params.get("bench_command_mode", "wheel")).strip().lower()

    def _sample_wheel_bench_speed_profile(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Generate wheel-speed and wheel-acceleration references for bench mode."""
        params = self.config.params
        scenario_type = self.config.type
        excitation_profile = str(params.get("excitation_profile", "")).strip().lower()
        profile_omega = self._require_float_param(params, "profile_omega", scenario_type)
        harmonic_multiplier = self._require_float_param(params, "harmonic_multiplier", scenario_type)
        ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
        wheel_bias = self._as_wheel_vector(self._require_param(params, "wheel_bias", scenario_type))
        wheel_amplitude = self._as_wheel_vector(self._require_param(params, "wheel_amplitude", scenario_type))
        wheel_phase = self._as_wheel_vector(self._require_param(params, "wheel_phase", scenario_type))
        harmonic_amplitude = self._as_wheel_vector(self._require_param(params, "harmonic_amplitude", scenario_type))
        harmonic_phase = self._as_wheel_vector(self._require_param(params, "harmonic_phase", scenario_type))
        if "reversal" in excitation_profile:
            # Reversal profiles use a tanh-shaped carrier so the command changes
            # sign smoothly but still spends time near the two saturation-like
            # plateaus.
            reversal_sharpness = float(np.clip(params.get("reversal_sharpness", 3.5), 1.0, 8.0))
            carrier = np.sin(profile_omega * t + wheel_phase)
            reversal_base = np.tanh(reversal_sharpness * carrier)
            reversal_base_dot = (
                reversal_sharpness
                * profile_omega
                * np.cos(profile_omega * t + wheel_phase)
                / np.cosh(reversal_sharpness * carrier) ** 2
            )
            base = (
                wheel_bias
                + wheel_amplitude * reversal_base
                + harmonic_amplitude * np.sin(harmonic_multiplier * profile_omega * t + harmonic_phase)
            )
            base_dot = (
                wheel_amplitude * reversal_base_dot
                + harmonic_amplitude
                * harmonic_multiplier
                * profile_omega
                * np.cos(harmonic_multiplier * profile_omega * t + harmonic_phase)
            )
            ramp, ramp_dot = self._smooth_ramp(t, ramp_duration)
            wheel_omega = ramp * base
            wheel_alpha = ramp_dot * base + ramp * base_dot
        else:
            # Non-reversal profiles are simple bias + sinusoid + harmonic sums.
            oscillatory = (
                wheel_amplitude * np.sin(profile_omega * t + wheel_phase)
                + harmonic_amplitude * np.sin(harmonic_multiplier * profile_omega * t + harmonic_phase)
            )
            oscillatory_dot = (
                wheel_amplitude * profile_omega * np.cos(profile_omega * t + wheel_phase)
                + harmonic_amplitude
                * harmonic_multiplier
                * profile_omega
                * np.cos(harmonic_multiplier * profile_omega * t + harmonic_phase)
            )
            ramp, ramp_dot = self._smooth_ramp(t, ramp_duration)
            # Keep the high-speed operating point active from t=0 and ramp only the
            # modulation around it. This avoids a large identification-irrelevant
            # spin-up transient in the wheel-drive bench scenarios.
            wheel_omega = wheel_bias + ramp * oscillatory
            wheel_alpha = ramp_dot * oscillatory + ramp * oscillatory_dot
        return np.asarray(wheel_omega, dtype=float), np.asarray(wheel_alpha, dtype=float)

    def _sample_wheel_bench_current_profile(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Generate direct current-reference and current-derivative profiles."""
        params = self.config.params
        scenario_type = self.config.type
        excitation_profile = str(params.get("excitation_profile", "")).strip().lower()
        profile_omega = self._require_float_param(params, "profile_omega", scenario_type)
        harmonic_multiplier = self._require_float_param(params, "harmonic_multiplier", scenario_type)
        ramp_duration = self._require_float_param(params, "ramp_duration", scenario_type)
        current_bias = self._as_wheel_vector(self._require_param(params, "current_bias", scenario_type))
        current_amplitude = self._as_wheel_vector(self._require_param(params, "current_amplitude", scenario_type))
        current_phase = self._as_wheel_vector(self._require_param(params, "current_phase", scenario_type))
        harmonic_current_amplitude = self._as_wheel_vector(
            self._require_param(params, "harmonic_current_amplitude", scenario_type)
        )
        harmonic_current_phase = self._as_wheel_vector(
            self._require_param(params, "harmonic_current_phase", scenario_type)
        )

        if "reversal" in excitation_profile:
            reversal_sharpness = float(np.clip(params.get("reversal_sharpness", 3.5), 1.0, 8.0))
            carrier = np.sin(profile_omega * t + current_phase)
            reversal_base = np.tanh(reversal_sharpness * carrier)
            reversal_base_dot = (
                reversal_sharpness
                * profile_omega
                * np.cos(profile_omega * t + current_phase)
                / np.cosh(reversal_sharpness * carrier) ** 2
            )
            base = (
                current_bias
                + current_amplitude * reversal_base
                + harmonic_current_amplitude
                * np.sin(harmonic_multiplier * profile_omega * t + harmonic_current_phase)
            )
            base_dot = (
                current_amplitude * reversal_base_dot
                + harmonic_current_amplitude
                * harmonic_multiplier
                * profile_omega
                * np.cos(harmonic_multiplier * profile_omega * t + harmonic_current_phase)
            )
        else:
            base = (
                current_bias
                + current_amplitude * np.sin(profile_omega * t + current_phase)
                + harmonic_current_amplitude
                * np.sin(harmonic_multiplier * profile_omega * t + harmonic_current_phase)
            )
            base_dot = (
                current_amplitude * profile_omega * np.cos(profile_omega * t + current_phase)
                + harmonic_current_amplitude
                * harmonic_multiplier
                * profile_omega
                * np.cos(harmonic_multiplier * profile_omega * t + harmonic_current_phase)
            )
        ramp, ramp_dot = self._smooth_ramp(t, ramp_duration)
        current_ref = ramp * base
        current_ref_dot = ramp_dot * base + ramp * base_dot
        return np.asarray(current_ref, dtype=float), np.asarray(current_ref_dot, dtype=float)

    def _sample_wheel_bench_reference(self, t: float) -> ReferenceSample:
        """Convert one bench profile sample into a wheel-mode `ReferenceSample`."""
        params = self.config.params
        command_mode = self._wheel_bench_command_mode()

        if self._wheel_bench_last_t is None or t < self._wheel_bench_last_t:
            self._reset_wheel_bench_cache()

        wheel_bench_current_reference = np.zeros(4, dtype=float)
        wheel_bench_current_reference_dot = np.zeros(4, dtype=float)

        if command_mode == "current":
            # In current mode the generator integrates the implied wheel motion
            # approximately from the drive gain so the rest of the stack still
            # receives consistent wheel-angle/wheel-speed signals.
            wheel_bench_current_reference, wheel_bench_current_reference_dot = self._sample_wheel_bench_current_profile(t)
            actuation_gain = (
                float(self.model.plant.drive.eta_d)
                * float(self.model.plant.drive.n_d)
                * float(self.model.plant.drive.k_m)
                / max(float(self.model.plant.wheel.I_Wy), 1.0e-9)
            )
            wheel_alpha = actuation_gain * wheel_bench_current_reference
            if self._wheel_bench_last_t is None:
                wheel_omega = self._wheel_bench_last_omega.copy()
                self._wheel_bench_last_t = float(t)
                self._wheel_bench_last_alpha = wheel_alpha.copy()
            else:
                dt = float(t - self._wheel_bench_last_t)
                if dt > 0.0:
                    wheel_omega = self._wheel_bench_last_omega + 0.5 * (
                        self._wheel_bench_last_alpha + wheel_alpha
                    ) * dt
                    self._wheel_bench_theta = self._wheel_bench_theta + 0.5 * (
                        self._wheel_bench_last_omega + wheel_omega
                    ) * dt
                    self._wheel_bench_last_t = float(t)
                    self._wheel_bench_last_omega = wheel_omega.copy()
                    self._wheel_bench_last_alpha = wheel_alpha.copy()
                else:
                    wheel_omega = self._wheel_bench_last_omega.copy()
        else:
            # In wheel mode the profile directly defines wheel omega/alpha.
            wheel_omega, wheel_alpha = self._sample_wheel_bench_speed_profile(t)
            if self._wheel_bench_last_t is None:
                self._wheel_bench_last_t = float(t)
                self._wheel_bench_last_omega = wheel_omega.copy()
                self._wheel_bench_last_alpha = wheel_alpha.copy()
            else:
                dt = float(t - self._wheel_bench_last_t)
                if dt > 0.0:
                    self._wheel_bench_theta = self._wheel_bench_theta + 0.5 * (
                        self._wheel_bench_last_omega + wheel_omega
                    ) * dt
                    self._wheel_bench_last_t = float(t)
                    self._wheel_bench_last_omega = wheel_omega.copy()
                    self._wheel_bench_last_alpha = wheel_alpha.copy()

        return self.model.make_reference(
            time=t,
            reference_mode="wheel",
            x=0.0,
            y=0.0,
            yaw=0.0,
            v_x=0.0,
            omega_z=0.0,
            a_x=0.0,
            alpha_z=0.0,
            wheel_theta=self._wheel_bench_theta.copy(),
            wheel_omega=wheel_omega,
            wheel_alpha=wheel_alpha,
            path_data={
                "task_kind": str(params.get("task_kind", "wheel_bench")),
                "tracking_kind": "wheel",
                "excitation_group": str(params.get("scenario_group", "")).strip().lower(),
                "excitation_profile": str(params.get("excitation_profile", "")).strip().lower(),
                "bench_command_mode": command_mode,
                "wheel_bench_current_reference": wheel_bench_current_reference.copy(),
                "wheel_bench_current_reference_dot": wheel_bench_current_reference_dot.copy(),
                **self._zero_initial_offsets(),
            },
        )

    def sample(
        self,
        t: float,
        wheel_theta: np.ndarray | None = None,
        state: np.ndarray | None = None,
    ) -> ReferenceSample:
        """Public entry point used by scenario consumers at each sample time."""
        if self.config.type == "wheel_bench":
            return self._sample_wheel_bench_reference(t)
        reference, path_data = self._sample_body_reference(t, state=state)
        if isinstance(reference, ReferenceSample):
            reference.wheel_theta = np.asarray(wheel_theta, dtype=float) if wheel_theta is not None else reference.wheel_theta
            reference.path_data = dict(path_data)
        return reference
