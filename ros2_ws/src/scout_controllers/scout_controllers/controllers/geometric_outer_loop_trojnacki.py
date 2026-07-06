# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Geometric outer-loop utilities for the Trojnacki controller family.

This file converts high-level references into body commands
`[v_x, omega_z]` and their derivatives for the Trojnacki branch.
Unlike the Caracciolo outer loop, the geometry here is written directly around
the chassis pose `(x, y, yaw)` and body velocities `(v_Rx, omega_z)`.

Besides pure trajectory tracking, this layer also implements:
- path following with projection and progress smoothing
- terminal posture regulation / hold logic
- shared scaffolding for wheel-voltage controllers built on top of it
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.gains import require_gain
from scout_model_trojnacki.reference_manager_trojnacki import TrojnackiReferenceSample
from scout_model_trojnacki.state_trojnacki import TrojnackiState


class TrojnackiGeometricOuterLoopBase:
    """Trojnacki-only outer-loop scaffold.

    This layer is deliberately independent from the Caracciolo branch. It
    converts posture / trajectory / path tasks into body references
    `[v_x, omega_z]` and their derivatives.
    """

    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        if gains is None:
            raise ValueError(f"{self.__class__.__name__} requires an explicit Trojnacki gains mapping")
        self.model = model
        self.gains = dict(gains)
        controller_name = self.__class__.__name__
        # Tracking gains for generic moving references.
        self.max_vx = require_gain(self.gains, "max_vx", controller_name)
        self.max_omega = require_gain(self.gains, "max_omega", controller_name)
        self.lambda_track_x = require_gain(self.gains, "lambda_track_x", controller_name)
        self.lambda_track_y = require_gain(self.gains, "lambda_track_y", controller_name)
        self.lambda_track_yaw = require_gain(self.gains, "lambda_track_yaw", controller_name)
        # Path-following gains: tangent progress, lateral convergence, heading
        # alignment, and smoothing/governor action on the projected progress.
        self.k_path_tangent = require_gain(self.gains, "k_path_tangent", controller_name)
        self.k_path_lateral = require_gain(self.gains, "k_path_lateral", controller_name)
        self.k_path_heading = require_gain(self.gains, "k_path_heading", controller_name)
        self.k_path_progress_correction = require_gain(self.gains, "k_path_progress_correction", controller_name)
        self.path_speed_epsilon = require_gain(self.gains, "path_speed_epsilon", controller_name)
        # Posture-regulation gains near terminal goals / hold references.
        self.posture_lambda = require_gain(self.gains, "posture_lambda", controller_name)
        self.posture_k1 = require_gain(self.gains, "posture_k1", controller_name)
        self.posture_k2 = require_gain(self.gains, "posture_k2", controller_name)
        self.posture_k_yaw = require_gain(self.gains, "posture_k_yaw", controller_name)
        self.posture_yaw_blend_radius = require_gain(self.gains, "posture_yaw_blend_radius", controller_name)
        self.posture_hold_radius = require_gain(self.gains, "posture_hold_radius", controller_name)
        self.posture_hold_yaw = require_gain(self.gains, "posture_hold_yaw", controller_name)
        self.posture_motion_threshold = require_gain(self.gains, "posture_motion_threshold", controller_name)
        self._wheel_theta = np.zeros(4, dtype=float)
        self._wheel_theta_ref = np.zeros(4, dtype=float)
        self._prev_wheel_omega: np.ndarray | None = None
        self._prev_wheel_omega_ref: np.ndarray | None = None
        self._path_progress_hint: float | None = None
        self._path_progress_rate_hint: float | None = None
        self._prev_path_body_cmd: np.ndarray | None = None

    def reset(self) -> None:
        """Reset the controller-side integrators and path-following memory."""
        self._wheel_theta.fill(0.0)
        self._wheel_theta_ref.fill(0.0)
        self._prev_wheel_omega = None
        self._prev_wheel_omega_ref = None
        self._path_progress_hint = None
        self._path_progress_rate_hint = None
        self._prev_path_body_cmd = None

    @staticmethod
    def _require_reference(reference: TrojnackiReferenceSample) -> TrojnackiReferenceSample:
        """Enforce the reference type expected by the Trojnacki controllers."""
        if not isinstance(reference, TrojnackiReferenceSample):
            raise TypeError("Trojnacki controllers require a TrojnackiReferenceSample")
        return reference

    @staticmethod
    def _state_from_input(state: np.ndarray | TrojnackiState) -> TrojnackiState:
        """Accept either a raw state vector or an already unpacked state object."""
        if isinstance(state, TrojnackiState):
            return state
        return TrojnackiState.from_vector(state)

    def _update_actual_wheel_positions(self, omega_i: np.ndarray, dt: float) -> np.ndarray:
        """Integrate measured wheel speeds into wheel angles with trapezoidal integration."""
        dt = max(float(dt), 1.0e-6)
        omega_i = np.asarray(omega_i, dtype=float)
        if self._prev_wheel_omega is not None:
            self._wheel_theta = self._wheel_theta + 0.5 * dt * (self._prev_wheel_omega + omega_i)
        self._prev_wheel_omega = omega_i.copy()
        return self._wheel_theta.copy()

    def _update_reference_wheel_positions(self, omega_ref: np.ndarray, dt: float) -> np.ndarray:
        """Integrate reference wheel speeds into reference wheel angles."""
        dt = max(float(dt), 1.0e-6)
        omega_ref = np.asarray(omega_ref, dtype=float)
        if self._prev_wheel_omega_ref is not None:
            self._wheel_theta_ref = self._wheel_theta_ref + 0.5 * dt * (self._prev_wheel_omega_ref + omega_ref)
        self._prev_wheel_omega_ref = omega_ref.copy()
        return self._wheel_theta_ref.copy()

    @staticmethod
    def _body_frame_pose_error(
        troj_state: TrojnackiState,
        x_ref: float,
        y_ref: float,
        yaw_ref: float,
    ) -> np.ndarray:
        """Pose error expressed in the robot body frame."""
        dx = float(x_ref - troj_state.x)
        dy = float(y_ref - troj_state.y)
        c = float(np.cos(troj_state.yaw))
        s = float(np.sin(troj_state.yaw))
        e1 = c * dx + s * dy
        e2 = -s * dx + c * dy
        e3 = normalize_angle(yaw_ref - troj_state.yaw)
        return np.array([e1, e2, e3], dtype=float)

    def _lookahead_body_error(
        self,
        troj_state: TrojnackiState,
        z_ref: np.ndarray,
        yaw_ref: float,
    ) -> np.ndarray:
        """Tracking error for the point followed by the Trojnacki outer loop.

        In this branch the tracked point is the chassis planar position itself,
        so the helper delegates to `_body_frame_pose_error`.
        """
        return self._body_frame_pose_error(
            troj_state,
            float(z_ref[0]),
            float(z_ref[1]),
            float(yaw_ref),
        )

    def _tracking_error_rates_from_signals(
        self,
        troj_state: TrojnackiState,
        pose_error: np.ndarray,
        body_ref: np.ndarray,
    ) -> np.ndarray:
        """Time derivative of the body-frame tracking errors."""
        e1, e2, e3 = np.asarray(pose_error, dtype=float)
        body_ref = np.asarray(body_ref, dtype=float).reshape(2)
        v = float(troj_state.v_Rx)
        omega = float(troj_state.omega_z)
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

    @staticmethod
    def _wrap_to_near(angle: float, target: float) -> float:
        """Wrap `angle` by multiples of `2*pi` so it stays near `target`."""
        angle = float(angle)
        target = float(target)
        while angle - target > np.pi:
            angle -= 2.0 * np.pi
        while angle - target < -np.pi:
            angle += 2.0 * np.pi
        return angle

    @staticmethod
    def _require_path_value(path_data: dict[str, Any], key: str, *, context: str) -> Any:
        """Fetch a mandatory path parameter with a context-rich error message."""
        if key not in path_data:
            raise KeyError(f"{context} requires path_data['{key}']")
        return path_data[key]

    @staticmethod
    def _cross2(a: np.ndarray, b: np.ndarray) -> float:
        """2D scalar cross product `a_x b_y - a_y b_x`."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return float(a[0] * b[1] - a[1] * b[0])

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
        point, d1, d2, _d3 = TrojnackiGeometricOuterLoopBase._circle_geometry_with_third_derivative(
            angle,
            center_x=center_x,
            center_y=center_y,
            radius=radius,
            direction=direction,
        )
        return point, d1, d2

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
        point, d1, d2, _d3 = TrojnackiGeometricOuterLoopBase._figure8_geometry_with_third_derivative(
            progress,
            a=a,
            b=b,
            x0=x0,
            y0=y0,
        )
        return point, d1, d2

    @staticmethod
    def _figure8_geometry_with_third_derivative(
        progress: float,
        *,
        a: float,
        b: float,
        x0: float,
        y0: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Figure-eight geometry up to the third derivative."""
        c1 = float(np.cos(progress))
        s1 = float(np.sin(progress))
        c2 = float(np.cos(2.0 * progress))
        s2 = float(np.sin(2.0 * progress))
        point = np.array([x0 + a * s1, y0 + 0.5 * b * s2], dtype=float)
        d1 = np.array([a * c1, b * c2], dtype=float)
        d2 = np.array([-a * s1, -2.0 * b * s2], dtype=float)
        d3 = np.array([-a * c1, -4.0 * b * c2], dtype=float)
        return point, d1, d2, d3

    @staticmethod
    def _path_body_kinematics(
        d1: np.ndarray,
        d2: np.ndarray,
        d3: np.ndarray,
        progress_rate: float,
        progress_accel: float,
        progress_jerk: float,
        *,
        yaw_fallback: float,
        path_direction: float,
    ) -> dict[str, np.ndarray | float]:
        """Convert path derivatives into kinematic signals meaningful to the controller.

        Starting from derivatives with respect to path progress, this helper
        reconstructs time derivatives of the path point together with the
        implied heading, speed, longitudinal acceleration, yaw rate and yaw
        acceleration.
        """
        z_dot = np.asarray(d1, dtype=float) * float(progress_rate)
        z_ddot = (
            np.asarray(d2, dtype=float) * float(progress_rate) ** 2
            + np.asarray(d1, dtype=float) * float(progress_accel)
        )
        z_dddot = (
            np.asarray(d3, dtype=float) * float(progress_rate) ** 3
            + 3.0 * np.asarray(d2, dtype=float) * float(progress_rate) * float(progress_accel)
            + np.asarray(d1, dtype=float) * float(progress_jerk)
        )

        speed = float(np.linalg.norm(z_dot))
        tangent_norm = float(np.linalg.norm(d1))
        if speed > 1.0e-8:
            yaw_ref = float(np.arctan2(z_dot[1], z_dot[0]))
            speed_sq = float(np.dot(z_dot, z_dot))
            a_x = float(np.dot(z_dot, z_ddot) / max(speed, 1.0e-9))
            # Planar curvature/yaw-rate identity:
            # omega = cross(z_dot, z_ddot) / ||z_dot||^2
            omega_num = TrojnackiGeometricOuterLoopBase._cross2(z_dot, z_ddot)
            omega_z = float(omega_num / max(speed_sq, 1.0e-9))
            omega_num_dot = TrojnackiGeometricOuterLoopBase._cross2(z_dot, z_dddot)
            speed_sq_dot = 2.0 * float(np.dot(z_dot, z_ddot))
            alpha_z = float(
                (omega_num_dot * speed_sq - omega_num * speed_sq_dot) / max(speed_sq * speed_sq, 1.0e-9)
            )
        else:
            # Near zero speed the path heading is reconstructed from geometry
            # only, to avoid dividing by a vanishing `||z_dot||`.
            if tangent_norm > 1.0e-8:
                tangent = path_direction * np.asarray(d1, dtype=float) / tangent_norm
                yaw_ref = float(np.arctan2(tangent[1], tangent[0]))
                a_x = float(np.dot(tangent, z_ddot))
            else:
                yaw_ref = float(yaw_fallback)
                a_x = 0.0
            omega_z = 0.0
            alpha_z = 0.0

        return {
            "z_dot": z_dot,
            "z_ddot": z_ddot,
            "z_dddot": z_dddot,
            "yaw": yaw_ref,
            "speed": speed,
            "a_x": a_x,
            "omega_z": omega_z,
            "alpha_z": alpha_z,
        }

    def _path_direction(self, reference: TrojnackiReferenceSample, *, context: str) -> float:
        """Recover the intended direction of travel along the path."""
        progress_rate = float(self._require_path_value(reference.path_data, "progress_rate", context=context))
        path_kind = str(self._require_path_value(reference.path_data, "path_kind", context=context))
        if abs(progress_rate) > 1.0e-9:
            direction = float(np.sign(progress_rate))
        elif path_kind == "circle":
            direction = float(
                np.sign(
                    float(self._require_path_value(reference.path_data, "direction", context=f"{context} circle"))
                )
            )
        elif path_kind == "figure8":
            direction = float(
                np.sign(
                    float(self._require_path_value(reference.path_data, "omega_nominal", context=f"{context} figure8"))
                )
            )
        else:
            raise ValueError(f"{context} requires a nonzero path direction")
        if direction == 0.0:
            raise ValueError(f"{context} requires a nonzero path direction")
        return direction

    def _project_path_geometry(
        self,
        z: np.ndarray,
        reference: TrojnackiReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Project the current chassis position onto the commanded path geometry."""
        path_kind = str(self._require_path_value(reference.path_data, "path_kind", context="Trojnacki path projection"))

        if path_kind == "circle":
            center_x = float(self._require_path_value(reference.path_data, "center_x", context="Trojnacki circle path"))
            center_y = float(self._require_path_value(reference.path_data, "center_y", context="Trojnacki circle path"))
            radius = max(float(self._require_path_value(reference.path_data, "radius", context="Trojnacki circle path")), 1.0e-9)
            direction = float(self._require_path_value(reference.path_data, "direction", context="Trojnacki circle path"))
            phase = float(self._require_path_value(reference.path_data, "phase", context="Trojnacki circle path"))
            nominal_progress = float(self._require_path_value(reference.path_data, "progress", context="Trojnacki circle path"))
            delta = np.asarray(z, dtype=float) - np.array([center_x, center_y], dtype=float)
            if float(np.linalg.norm(delta)) <= 1.0e-9:
                angle = phase + direction * nominal_progress
            else:
                # For a circle the closest progress follows directly from the
                # polar angle around the center.
                raw_angle = float(np.arctan2(delta[1], delta[0]))
                nominal_angle = phase + direction * nominal_progress
                angle = self._wrap_to_near(raw_angle, nominal_angle)
            projected_progress = direction * (angle - phase)
            point, d1, d2, d3 = self._path_geometry_from_progress(reference, projected_progress)
            return point, d1, d2, d3, projected_progress

        if path_kind == "figure8":
            a = float(self._require_path_value(reference.path_data, "a", context="Trojnacki figure8 path"))
            b = float(self._require_path_value(reference.path_data, "b", context="Trojnacki figure8 path"))
            x0 = float(self._require_path_value(reference.path_data, "x0", context="Trojnacki figure8 path"))
            y0 = float(self._require_path_value(reference.path_data, "y0", context="Trojnacki figure8 path"))
            reference_progress = float(self._require_path_value(reference.path_data, "progress", context="Trojnacki figure8 path"))
            progress_seed = self._path_progress_hint
            half_window = float(
                self._require_path_value(
                    reference.path_data,
                    "projection_half_window",
                    context="Trojnacki figure8 path",
                )
            )
            half_window = min(max(half_window, 0.2 * np.pi), np.pi - 1.0e-3)
            if progress_seed is None or abs(float(progress_seed) - reference_progress) > half_window:
                progress_seed = reference_progress
            center = float(progress_seed)
            # The figure-eight path is not globally one-to-one in progress, so
            # a local search is used and then refined around the best sample.
            samples = np.linspace(center - half_window, center + half_window, 721)
            best_progress = reference_progress
            best_distance = float("inf")
            z = np.asarray(z, dtype=float)
            for progress in samples:
                point, _d1, _d2 = self._figure8_geometry(progress, a=a, b=b, x0=x0, y0=y0)
                distance = float(np.sum((point - z) ** 2))
                if distance < best_distance:
                    best_distance = distance
                    best_progress = float(progress)
            refine_window = min(0.5, 0.5 * half_window)
            for _ in range(4):
                samples = np.linspace(best_progress - refine_window, best_progress + refine_window, 121)
                for progress in samples:
                    point, _d1, _d2 = self._figure8_geometry(progress, a=a, b=b, x0=x0, y0=y0)
                    distance = float(np.sum((point - z) ** 2))
                    if distance < best_distance:
                        best_distance = distance
                        best_progress = float(progress)
                refine_window *= 0.25
            point, d1, d2, d3 = self._path_geometry_from_progress(reference, best_progress)
            return point, d1, d2, d3, best_progress

        raise ValueError(f"Unsupported Trojnacki path kind: {path_kind!r}")

    def _path_geometry_from_progress(
        self,
        reference: TrojnackiReferenceSample,
        progress: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return path geometry derivatives evaluated at a chosen progress."""
        path_kind = str(self._require_path_value(reference.path_data, "path_kind", context="Trojnacki path geometry"))
        if path_kind == "circle":
            center_x = float(self._require_path_value(reference.path_data, "center_x", context="Trojnacki circle path"))
            center_y = float(self._require_path_value(reference.path_data, "center_y", context="Trojnacki circle path"))
            radius = max(float(self._require_path_value(reference.path_data, "radius", context="Trojnacki circle path")), 1.0e-9)
            direction = float(self._require_path_value(reference.path_data, "direction", context="Trojnacki circle path"))
            phase = float(self._require_path_value(reference.path_data, "phase", context="Trojnacki circle path"))
            angle = phase + direction * float(progress)
            return self._circle_geometry_with_third_derivative(
                angle,
                center_x=center_x,
                center_y=center_y,
                radius=radius,
                direction=direction,
            )
        if path_kind == "figure8":
            a = float(self._require_path_value(reference.path_data, "a", context="Trojnacki figure8 path"))
            b = float(self._require_path_value(reference.path_data, "b", context="Trojnacki figure8 path"))
            x0 = float(self._require_path_value(reference.path_data, "x0", context="Trojnacki figure8 path"))
            y0 = float(self._require_path_value(reference.path_data, "y0", context="Trojnacki figure8 path"))
            return self._figure8_geometry_with_third_derivative(
                float(progress),
                a=a,
                b=b,
                x0=x0,
                y0=y0,
            )
        raise ValueError(f"Unsupported Trojnacki path kind: {path_kind!r}")

    def _smoothed_projected_path_geometry(
        self,
        z: np.ndarray,
        reference: TrojnackiReferenceSample,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Smooth the projected path progress over time.

        Instead of jumping directly to the raw projection at each step, the
        controller keeps a filtered progress / progress-rate pair. This reduces
        chatter in path mode and keeps the resulting body command derivative
        better behaved for the wheel-level inner loop.
        """
        _raw_point, _raw_d1, _raw_d2, _raw_d3, raw_progress = self._project_path_geometry(z, reference)
        nominal_progress = float(self._require_path_value(reference.path_data, "progress", context="Trojnacki path smoothing"))
        nominal_progress_rate = float(
            self._require_path_value(reference.path_data, "progress_rate", context="Trojnacki path smoothing")
        )
        dt = max(float(dt), 1.0e-6)
        if self._path_progress_hint is None or self._path_progress_rate_hint is None:
            filtered_progress = raw_progress
            filtered_progress_rate = nominal_progress_rate
        else:
            reinit_gap = max(0.5, 20.0 * abs(nominal_progress_rate) * dt)
            if abs(raw_progress - self._path_progress_hint) > reinit_gap and abs(raw_progress - nominal_progress) > reinit_gap:
                filtered_progress = raw_progress
                filtered_progress_rate = nominal_progress_rate
            else:
                # First-order correction on progress rate toward the raw
                # projected point, with sign-preserving travel direction.
                correction_rate = self.k_path_progress_correction * (raw_progress - self._path_progress_hint)
                filtered_progress_rate = nominal_progress_rate + correction_rate
                if abs(nominal_progress_rate) > 1.0e-9:
                    direction = float(np.sign(nominal_progress_rate))
                    filtered_progress_rate = direction * max(direction * filtered_progress_rate, 0.0)
                filtered_progress = self._path_progress_hint + dt * filtered_progress_rate
        self._path_progress_hint = float(filtered_progress)
        self._path_progress_rate_hint = float(filtered_progress_rate)
        point, d1, d2, d3 = self._path_geometry_from_progress(reference, filtered_progress)
        return point, d1, d2, d3, float(filtered_progress), float(filtered_progress_rate)

    def _projected_path_tracking_reference(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
    ) -> dict[str, np.ndarray]:
        """Rebuild the path-tracking reference from the smoothed projected progress."""
        if self._path_progress_hint is None or self._path_progress_rate_hint is None:
            z_now = np.array([troj_state.x, troj_state.y], dtype=float)
            projected_point, d1, d2, d3, projected_progress = self._project_path_geometry(z_now, reference)
            progress_rate = float(
                self._require_path_value(reference.path_data, "progress_rate", context="Trojnacki projected path rate")
            )
        else:
            projected_progress = float(self._path_progress_hint)
            progress_rate = float(self._path_progress_rate_hint)
            projected_point, d1, d2, d3 = self._path_geometry_from_progress(reference, projected_progress)
        progress_accel = float(reference.path_data.get("progress_accel", 0.0))
        progress_jerk = float(reference.path_data.get("progress_jerk", 0.0))
        path_direction = self._path_direction(reference, context="Trojnacki projected path heading")
        kinematics = self._path_body_kinematics(
            d1,
            d2,
            d3,
            progress_rate,
            progress_accel,
            progress_jerk,
            yaw_fallback=float(reference.yaw),
            path_direction=path_direction,
        )
        return {
            "pose": np.array([projected_point[0], projected_point[1], float(kinematics["yaw"])], dtype=float),
            "body": np.array([float(kinematics["speed"]), float(kinematics["omega_z"])], dtype=float),
            "body_dot": np.array([float(kinematics["a_x"]), float(kinematics["alpha_z"])], dtype=float),
            "z": np.asarray(projected_point, dtype=float).copy(),
            "z_dot": np.asarray(kinematics["z_dot"], dtype=float).copy(),
            "z_ddot": np.asarray(kinematics["z_ddot"], dtype=float).copy(),
        }

    def _consistent_path_body_command_derivative(
        self,
        body_cmd: np.ndarray,
        nominal_body_cmd_dot: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Keep the commanded derivative consistent with the emitted path command.

        In path mode the command may be shaped by projection and saturation, so
        the safest derivative for the wheel controller is the finite-difference
        derivative of the actual emitted body command.
        """
        body_cmd = np.asarray(body_cmd, dtype=float).reshape(2)
        nominal_body_cmd_dot = np.asarray(nominal_body_cmd_dot, dtype=float).reshape(2)
        dt = max(float(dt), 1.0e-6)
        if self._prev_path_body_cmd is None:
            body_cmd_dot = nominal_body_cmd_dot.copy()
        else:
            # Use the actual commanded body signal so the inner wheel controller
            # receives a feedforward derivative consistent with the path law.
            body_cmd_dot = (body_cmd - self._prev_path_body_cmd) / dt
        self._prev_path_body_cmd = body_cmd.copy()
        return body_cmd_dot

    def _saturate_body_command(self, body_cmd: np.ndarray, body_cmd_dot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Clip body commands to controller limits.

        Unlike the Caracciolo branch, this helper leaves the provided derivative
        unchanged; some callers later replace it with a command-consistent
        finite-difference derivative.
        """
        saturated = np.asarray(body_cmd, dtype=float).copy()
        saturated[0] = float(np.clip(saturated[0], -self.max_vx, self.max_vx))
        saturated[1] = float(np.clip(saturated[1], -self.max_omega, self.max_omega))
        return saturated, np.asarray(body_cmd_dot, dtype=float).copy()

    def _trajectory_body_command_from_signals(
        self,
        troj_state: TrojnackiState,
        *,
        z_ref: np.ndarray,
        yaw_ref: float,
        body_ref: np.ndarray,
        body_dot_ref: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trajectory-tracking law in body coordinates."""
        pose_error = self._lookahead_body_error(troj_state, z_ref, yaw_ref)
        e1_dot, e2_dot, e3_dot = self._tracking_error_rates_from_signals(troj_state, pose_error, body_ref)
        body_ref = np.asarray(body_ref, dtype=float).reshape(2)
        body_dot_ref = np.asarray(body_dot_ref, dtype=float).reshape(2)
        e1, e2, e3 = pose_error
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
        # Analytic derivative of the command above.
        body_cmd_dot = np.array(
            [
                a_ref * np.cos(e3) - v_ref * np.sin(e3) * e3_dot + self.lambda_track_x * e1_dot,
                alpha_ref
                + self.lambda_track_y * (a_ref * e2 + v_ref * e2_dot)
                + self.lambda_track_yaw * np.cos(e3) * e3_dot,
            ],
            dtype=float,
        )
        return self._saturate_body_command(body_cmd, body_cmd_dot) + (pose_error,)

    def _trajectory_body_command(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Apply the generic trajectory-tracking law to a reference sample."""
        body_cmd, body_cmd_dot, pose_error = self._trajectory_body_command_from_signals(
            troj_state,
            z_ref=np.asarray(reference.z, dtype=float),
            yaw_ref=float(reference.yaw),
            body_ref=np.array([reference.v_x, reference.omega_z], dtype=float),
            body_dot_ref=np.array([reference.a_x, reference.alpha_z], dtype=float),
        )
        return body_cmd, body_cmd_dot, pose_error, "trajectory"

    def _posture_coordinates(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
    ) -> tuple[float, float, float, np.ndarray]:
        """Polar posture coordinates around the chassis center."""
        dx = float(reference.x - troj_state.x)
        dy = float(reference.y - troj_state.y)
        rho = float(np.hypot(dx, dy))
        gamma = float(np.arctan2(dy, dx)) if rho > 1.0e-9 else float(reference.yaw)
        alpha = normalize_angle(gamma - troj_state.yaw)
        beta = normalize_angle(reference.yaw - gamma)
        pose_error = self._body_frame_pose_error(troj_state, reference.x, reference.y, reference.yaw)
        return rho, beta, alpha, pose_error

    def _posture_body_command(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Terminal posture regulation branch for quasi-static posture commands."""
        rho, beta, alpha, pose_error = self._posture_coordinates(troj_state, reference)
        yaw_error = normalize_angle(float(reference.yaw - troj_state.yaw))
        if rho <= self.posture_hold_radius and abs(yaw_error) <= self.posture_hold_yaw:
            return np.zeros(2, dtype=float), np.zeros(2, dtype=float), pose_error, "posture_hold"

        v = float(troj_state.v_Rx)
        omega = float(troj_state.omega_z)
        rho_safe = max(rho, 1.0e-9)
        rho_dot = -v * np.cos(alpha)
        alpha_dot = (v / rho_safe) * np.sin(alpha) - omega
        beta_dot = -(v / rho_safe) * np.sin(alpha)

        # Classical polar posture regulation together with the explicit time
        # derivatives of the resulting command.
        v_cmd = self.posture_k1 * rho * np.cos(alpha)
        v_cmd_dot = self.posture_k1 * (rho_dot * np.cos(alpha) - rho * np.sin(alpha) * alpha_dot)

        omega_geom = self.posture_k_yaw * alpha - self.posture_lambda * beta
        omega_geom_dot = self.posture_k_yaw * alpha_dot - self.posture_lambda * beta_dot
        blend_radius = max(self.posture_yaw_blend_radius, 1.0e-9)
        blend_raw = 1.0 - rho / blend_radius
        blend = float(np.clip(blend_raw, 0.0, 1.0))
        blend_dot = 0.0 if not (0.0 < blend_raw < 1.0) else -rho_dot / blend_radius
        yaw_error_dot = -omega

        omega_cmd = (1.0 - blend) * omega_geom + blend * self.posture_k_yaw * yaw_error
        omega_cmd_dot = (
            (1.0 - blend) * omega_geom_dot
            - blend_dot * omega_geom
            + blend_dot * self.posture_k_yaw * yaw_error
            + blend * self.posture_k_yaw * yaw_error_dot
        )

        body_cmd, body_cmd_dot = self._saturate_body_command(
            np.array([v_cmd, omega_cmd], dtype=float),
            np.array([v_cmd_dot, omega_cmd_dot], dtype=float),
        )
        return body_cmd, body_cmd_dot, pose_error, "posture_regulation"

    def _path_body_command(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Generic geometric path-following law based on a smoothed projected point."""
        z_now = np.array([troj_state.x, troj_state.y], dtype=float)
        projected_point, d1, d2, _d3, projected_progress, projected_progress_rate = self._smoothed_projected_path_geometry(
            z_now,
            reference,
            dt,
        )
        tangent_norm = float(np.linalg.norm(d1))
        if tangent_norm > 1.0e-9:
            tangent = np.asarray(d1, dtype=float) / tangent_norm
        else:
            tangent = np.array([np.cos(reference.yaw), np.sin(reference.yaw)], dtype=float)
        path_direction = self._path_direction(reference, context="Trojnacki path command")
        tangent = path_direction * tangent
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        tangent_heading = float(np.arctan2(tangent[1], tangent[0]))
        nominal_speed = max(abs(float(reference.v_x)), self.path_speed_epsilon)
        projected_speed = max(abs(tangent_norm * projected_progress_rate), self.path_speed_epsilon)
        nominal_accel = float(reference.a_x)
        curvature_base = float(self._cross2(d1, d2) / max(tangent_norm**3, 1.0e-9))
        curvature = path_direction * curvature_base
        omega_path = curvature * projected_speed

        # Errors expressed in the Frenet-like frame attached to the projected
        # path point: tangent direction + left normal direction.
        delta = np.asarray(projected_point, dtype=float) - z_now
        tangential_error = float(np.dot(tangent, delta))
        lateral_error = float(np.dot(normal, delta))
        tangent_heading_error = normalize_angle(tangent_heading - float(troj_state.yaw))
        v = float(troj_state.v_Rx)
        omega = float(troj_state.omega_z)
        tangential_error_dot = omega_path * lateral_error + nominal_speed - v * np.cos(tangent_heading_error)
        lateral_error_dot = -omega_path * tangential_error + v * np.sin(tangent_heading_error)

        # Bounded steering-style correction: the arctangent prevents the
        # lateral term from requesting arbitrarily large heading offsets.
        heading_offset = float(np.arctan(self.k_path_lateral * lateral_error))
        heading_offset_dot = float(
            self.k_path_lateral * lateral_error_dot / (1.0 + (self.k_path_lateral * lateral_error) ** 2)
        )
        desired_heading = tangent_heading + heading_offset
        desired_heading_dot = omega_path + heading_offset_dot
        heading_error = normalize_angle(desired_heading - float(troj_state.yaw))
        heading_error_dot = desired_heading_dot - omega

        body_cmd = np.array(
            [
                nominal_speed * np.cos(heading_error) + self.k_path_tangent * tangential_error,
                desired_heading_dot + self.k_path_heading * np.sin(heading_error),
            ],
            dtype=float,
        )
        nominal_body_cmd_dot = np.array(
            [
                nominal_accel * np.cos(heading_error)
                - nominal_speed * np.sin(heading_error) * heading_error_dot
                + self.k_path_tangent * tangential_error_dot,
                float(reference.alpha_z) + self.k_path_heading * np.cos(heading_error) * heading_error_dot,
            ],
            dtype=float,
        )
        if float(body_cmd[0]) < 0.0:
            # Path following is constrained to nonnegative forward speed here.
            body_cmd[0] = 0.0
            nominal_body_cmd_dot[0] = 0.0
        body_cmd, nominal_body_cmd_dot = self._saturate_body_command(body_cmd, nominal_body_cmd_dot)
        body_cmd_dot = self._consistent_path_body_command_derivative(body_cmd, nominal_body_cmd_dot, dt)
        pose_error = self._body_frame_pose_error(
            troj_state,
            float(projected_point[0]),
            float(projected_point[1]),
            tangent_heading,
        )
        return body_cmd, body_cmd_dot, pose_error, "path_generic"

    def _outer_loop_command(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Select the appropriate outer-loop branch for the current task."""
        task_kind = str(reference.path_data.get("task_kind", "")).strip().lower()
        if task_kind == "posture":
            self._prev_path_body_cmd = None
            return self._posture_body_command(troj_state, reference)
        if str(reference.reference_mode).strip().lower() == "path":
            return self._path_body_command(troj_state, reference, dt)
        self._prev_path_body_cmd = None
        return self._trajectory_body_command(troj_state, reference)

    def _tracking_reference_signals(
        self,
        troj_state: TrojnackiState,
        reference: TrojnackiReferenceSample,
        outer_mode: str,
    ) -> dict[str, np.ndarray]:
        """Return the reference signals that should be compared to controller outputs."""
        if outer_mode == "path_generic":
            return self._projected_path_tracking_reference(troj_state, reference)
        return {
            "pose": np.array([reference.x, reference.y, reference.yaw], dtype=float),
            "body": np.array([reference.v_x, reference.omega_z], dtype=float),
            "body_dot": np.array([reference.a_x, reference.alpha_z], dtype=float),
            "z": np.asarray(reference.z, dtype=float).copy(),
            "z_dot": np.asarray(reference.z_dot, dtype=float).copy(),
            "z_ddot": np.asarray(reference.z_ddot, dtype=float).copy(),
        }


class TrojnackiWheelVoltageControllerBase(TrojnackiGeometricOuterLoopBase):
    """Shared scaffold for Trojnacki controllers that ultimately command voltages."""

    def __init__(self, model, gains: dict[str, Any] | None = None) -> None:
        super().__init__(model, gains)
        controller_name = self.__class__.__name__
        self.k_current_tracking = require_gain(self.gains, "k_current_tracking", controller_name)
        self.max_torque = require_gain(self.gains, "max_torque", controller_name)
        self.max_voltage = require_gain(self.gains, "max_voltage", controller_name)

    def _runtime_signals(
        self,
        state: np.ndarray,
        reference: TrojnackiReferenceSample | None = None,
    ) -> dict[str, np.ndarray]:
        """Expose plant/runtime signals used by higher-level diagnostics."""
        return self.model.compute_signals(state, reference)

    def _command_from_torque(
        self,
        troj_state: TrojnackiState,
        torque_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Map wheel torque commands to current and voltage commands.

        The chain is:
        `tau_ref -> i_ref -> di/dt_ref -> u_ref`,
        using the drive-unit inverse relations supplied by the Trojnacki model.
        """
        torque_cmd = np.asarray(torque_cmd, dtype=float).reshape(4)
        torque_cmd = np.clip(torque_cmd, -self.max_torque, self.max_torque)
        current_cmd = self.model.plant.drive.eq_29_inverse_current(torque_cmd)
        current_rate_cmd = self.k_current_tracking * (current_cmd - troj_state.current)
        voltage_cmd = self.model.plant.drive.eq_29_inverse_voltage(
            di_i_dt=current_rate_cmd,
            i_i=troj_state.current,
            omega_id=troj_state.wheel_omega,
        )
        voltage_cmd = np.clip(np.asarray(voltage_cmd, dtype=float), -self.max_voltage, self.max_voltage)
        return torque_cmd, current_cmd, voltage_cmd, current_rate_cmd

    def _common_step_diagnostics(
        self,
        *,
        controller_name: str,
        outer_mode: str,
        pose_error: np.ndarray,
        body_cmd: np.ndarray,
        body_cmd_dot: np.ndarray,
        tracking_reference: dict[str, np.ndarray],
        theta_i: np.ndarray,
        theta_ref: np.ndarray,
        e_theta: np.ndarray,
        e_omega: np.ndarray,
        wheel_omega_ref: np.ndarray,
        wheel_alpha_ref: np.ndarray,
        runtime_signals: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray | str]:
        """Assemble the common diagnostics shared by the Trojnacki controllers."""
        diagnostics: dict[str, np.ndarray | str] = {
            "controller": controller_name,
            "outer_mode": outer_mode,
            "pose_error": np.asarray(pose_error, dtype=float).copy(),
            "body_cmd": np.asarray(body_cmd, dtype=float).copy(),
            "body_cmd_dot": np.asarray(body_cmd_dot, dtype=float).copy(),
            "tracking_reference_pose": tracking_reference["pose"].copy(),
            "tracking_reference_body": tracking_reference["body"].copy(),
            "tracking_reference_body_dot": tracking_reference["body_dot"].copy(),
            "tracking_reference_z": tracking_reference["z"].copy(),
            "tracking_reference_z_dot": tracking_reference["z_dot"].copy(),
            "tracking_reference_z_ddot": tracking_reference["z_ddot"].copy(),
            "theta_i": np.asarray(theta_i, dtype=float).copy(),
            "theta_ref": np.asarray(theta_ref, dtype=float).copy(),
            "e_theta": np.asarray(e_theta, dtype=float).copy(),
            "e_omega": np.asarray(e_omega, dtype=float).copy(),
            "wheel_omega_ref": np.asarray(wheel_omega_ref, dtype=float).copy(),
            "wheel_alpha_ref": np.asarray(wheel_alpha_ref, dtype=float).copy(),
        }
        for key in ("lambda_i", "alpha_i", "F_Aix", "F_Aiy", "F_Aiz", "tau_i", "p_i", "solver_residual"):
            if key in runtime_signals:
                diagnostics[key] = np.asarray(runtime_signals[key], dtype=float).copy()
        return diagnostics


__all__ = [
    "TrojnackiGeometricOuterLoopBase",
    "TrojnackiWheelVoltageControllerBase",
]
