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
from scout_model_caracciolo.outputs import lookahead_output, lookahead_velocity
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.state import CaraccioloReducedState, CaraccioloState


# The outer-loop only needs the kinematic quantities common to both the
# reduced and extended Caracciolo state views.
CaraccioloKinematicState = CaraccioloReducedState | CaraccioloState


class CaraccioloGeometricOuterLoopBase:
    """Shared geometric outer-loop logic for Caracciolo controllers.

    This base intentionally stays at the kinematic/reduced geometry level:
    it produces smooth body commands `[v_x, omega_z]` and their derivatives,
    but it does not decide how those commands are actuated. Controllers built
    on the reduced torque-level model and controllers built on the extended FL
    plant can therefore reuse the same task-law layer without mixing their
    inner-loop architectures.
    """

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
        self._prev_posture_body_cmd: np.ndarray | None = None
        self._path_progress_hint: float | None = None

    def reset(self) -> None:
        """Reset reference-manager and controller-side integration buffers."""
        self.reference_manager.reset()
        self._wheel_theta.fill(0.0)
        self._wheel_theta_ref.fill(0.0)
        self._prev_wheel_omega = None
        self._prev_wheel_omega_ref = None
        self._prev_posture_body_cmd = None
        self._path_progress_hint = None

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
    def _sinc(x: float) -> float:
        """Numerically safe `sin(x) / x`."""
        x = float(x)
        if abs(x) <= 1.0e-6:
            return 1.0 - (x * x) / 6.0
        return float(np.sin(x) / x)

    @staticmethod
    def _dsinc(x: float) -> float:
        """Derivative of `sinc(x)` with a small-angle expansion near zero."""
        x = float(x)
        if abs(x) <= 1.0e-6:
            return -x / 3.0
        return float((x * np.cos(x) - np.sin(x)) / (x * x))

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
    def _require_caracciolo_reference(reference: CaraccioloReferenceSample) -> CaraccioloReferenceSample:
        """Enforce the reference type expected by the Caracciolo controllers."""
        if not isinstance(reference, CaraccioloReferenceSample):
            raise TypeError("Caracciolo controllers require a CaraccioloReferenceSample")
        return reference

    @staticmethod
    def _body_frame_pose_error(
        car_state: CaraccioloKinematicState,
        x_ref: float,
        y_ref: float,
        yaw_ref: float,
    ) -> np.ndarray:
        """Pose error expressed in the robot body frame.

        The result is `[e_x_body, e_y_body, e_yaw]`, which is the natural
        coordinate set used by the geometric tracking laws below.
        """
        dx = float(x_ref - car_state.X)
        dy = float(y_ref - car_state.Y)
        c = float(np.cos(car_state.theta))
        s = float(np.sin(car_state.theta))
        e1 = c * dx + s * dy
        e2 = -s * dx + c * dy
        e3 = normalize_angle(yaw_ref - car_state.theta)
        return np.array([e1, e2, e3], dtype=float)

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

    def _tracking_error_rates(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
        pose_error: np.ndarray,
    ) -> np.ndarray:
        """Convenience wrapper using the body reference stored in the sample."""
        return self._tracking_error_rates_from_signals(
            car_state,
            pose_error,
            np.array([reference.v_x, reference.omega_z], dtype=float),
        )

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
    def _path_body_kinematics(
        d1: np.ndarray,
        d2: np.ndarray,
        progress_rate: float,
        progress_accel: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        """Convert path derivatives into body-meaningful kinematic signals.

        From the path derivatives with respect to progress, this helper derives
        the output velocity/acceleration together with tangent heading, scalar
        speed, yaw rate along the path, and tangential acceleration.
        """
        z_dot = np.asarray(d1, dtype=float) * float(progress_rate)
        z_ddot = np.asarray(d2, dtype=float) * float(progress_rate) ** 2 + np.asarray(d1, dtype=float) * float(
            progress_accel
        )
        speed = float(np.linalg.norm(z_dot))
        tangent_norm = float(np.linalg.norm(d1))
        if speed > 1.0e-9:
            tangent_heading = float(np.arctan2(z_dot[1], z_dot[0]))
            omega_path = float((z_dot[0] * z_ddot[1] - z_dot[1] * z_ddot[0]) / max(speed * speed, 1.0e-9))
            path_accel = float(np.dot(z_dot, z_ddot) / max(speed, 1.0e-9))
        else:
            tangent_heading = float(np.arctan2(d1[1], d1[0])) if tangent_norm > 1.0e-9 else 0.0
            omega_path = 0.0
            path_accel = 0.0
        return z_dot, z_ddot, tangent_heading, speed, omega_path, path_accel

    @staticmethod
    def _cross2(a: np.ndarray, b: np.ndarray) -> float:
        """2D scalar cross product `a_x b_y - a_y b_x`."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return float(a[0] * b[1] - a[1] * b[0])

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
        projected_point, _d1_projection, _d2_projection, projected_progress = self._project_path_geometry(z_now, reference)
        del projected_point, _d1_projection, _d2_projection

        path_data = reference.path_data
        path_kind = str(self._require_path_value(path_data, "path_kind", context="Caracciolo projected path reference"))
        if path_kind == "circle":
            center_x = float(self._require_path_value(path_data, "center_x", context="Caracciolo projected circle path"))
            center_y = float(self._require_path_value(path_data, "center_y", context="Caracciolo projected circle path"))
            radius = max(
                float(self._require_path_value(path_data, "radius", context="Caracciolo projected circle path")),
                1.0e-9,
            )
            direction = float(self._require_path_value(path_data, "direction", context="Caracciolo projected circle path"))
            phase = float(self._require_path_value(path_data, "phase", context="Caracciolo projected circle path"))
            angle = phase + direction * projected_progress
            z_ref, d1, d2, d3 = self._circle_geometry_with_third_derivative(
                angle,
                center_x=center_x,
                center_y=center_y,
                radius=radius,
                direction=direction,
            )
        elif path_kind == "figure8":
            a = float(self._require_path_value(path_data, "a", context="Caracciolo projected figure8 path"))
            b = float(self._require_path_value(path_data, "b", context="Caracciolo projected figure8 path"))
            x0 = float(self._require_path_value(path_data, "x0", context="Caracciolo projected figure8 path"))
            y0 = float(self._require_path_value(path_data, "y0", context="Caracciolo projected figure8 path"))
            z_ref, d1, d2, d3 = self._figure8_geometry_with_third_derivative(
                projected_progress,
                a=a,
                b=b,
                x0=x0,
                y0=y0,
            )
        else:
            raise ValueError(f"Unsupported projected Caracciolo path kind: {path_kind!r}")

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

    def _project_path_geometry(
        self,
        z: np.ndarray,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Project the current look-ahead point onto the commanded path geometry."""
        path_kind = str(self._require_path_value(reference.path_data, "path_kind", context="Caracciolo path projection"))

        if path_kind == "circle":
            center_x = float(self._require_path_value(reference.path_data, "center_x", context="Caracciolo circle path"))
            center_y = float(self._require_path_value(reference.path_data, "center_y", context="Caracciolo circle path"))
            radius = max(float(self._require_path_value(reference.path_data, "radius", context="Caracciolo circle path")), 1.0e-9)
            direction = float(self._require_path_value(reference.path_data, "direction", context="Caracciolo circle path"))
            phase = float(self._require_path_value(reference.path_data, "phase", context="Caracciolo circle path"))
            nominal_progress = float(self._require_path_value(reference.path_data, "progress", context="Caracciolo circle path"))
            delta = np.asarray(z, dtype=float) - np.array([center_x, center_y], dtype=float)
            if float(np.linalg.norm(delta)) <= 1.0e-9:
                angle = phase + direction * nominal_progress
            else:
                # For a circle the closest progress can be recovered directly
                # from the polar angle around the center.
                raw_angle = float(np.arctan2(delta[1], delta[0]))
                nominal_angle = phase + direction * nominal_progress
                angle = self._wrap_to_near(raw_angle, nominal_angle)
            projected_progress = direction * (angle - phase)
            self._path_progress_hint = projected_progress
            point, d1, d2 = self._circle_geometry(
                angle,
                center_x=center_x,
                center_y=center_y,
                radius=radius,
                direction=direction,
            )
            return point, d1, d2, projected_progress

        if path_kind == "figure8":
            a = float(self._require_path_value(reference.path_data, "a", context="Caracciolo figure8 path"))
            b = float(self._require_path_value(reference.path_data, "b", context="Caracciolo figure8 path"))
            x0 = float(self._require_path_value(reference.path_data, "x0", context="Caracciolo figure8 path"))
            y0 = float(self._require_path_value(reference.path_data, "y0", context="Caracciolo figure8 path"))
            reference_progress = float(self._require_path_value(reference.path_data, "progress", context="Caracciolo figure8 path"))
            progress_seed = self._path_progress_hint
            half_window = float(
                self._require_path_value(
                    reference.path_data,
                    "projection_half_window",
                    context="Caracciolo figure8 path",
                )
            )
            half_window = min(max(half_window, 0.2 * np.pi), np.pi - 1.0e-3)
            if progress_seed is None or abs(float(progress_seed) - reference_progress) > half_window:
                progress_seed = reference_progress
            center = float(progress_seed)
            # The figure-eight path is not globally one-to-one in progress, so
            # we search locally around a seeded progress and refine it.
            samples = np.linspace(center - half_window, center + half_window, 721)
            best_progress = reference_progress
            best_distance = float("inf")
            for progress in samples:
                point, _, _ = self._figure8_geometry(progress, a=a, b=b, x0=x0, y0=y0)
                distance = float(np.sum((point - z) ** 2))
                if distance < best_distance:
                    best_distance = distance
                    best_progress = float(progress)
            refine_window = min(0.5, 0.5 * half_window)
            for _ in range(4):
                samples = np.linspace(best_progress - refine_window, best_progress + refine_window, 121)
                for progress in samples:
                    point, _, _ = self._figure8_geometry(progress, a=a, b=b, x0=x0, y0=y0)
                    distance = float(np.sum((point - z) ** 2))
                    if distance < best_distance:
                        best_distance = distance
                        best_progress = float(progress)
                refine_window *= 0.25
            self._path_progress_hint = best_progress
            point, d1, d2 = self._figure8_geometry(best_progress, a=a, b=b, x0=x0, y0=y0)
            return point, d1, d2, best_progress

        raise ValueError(f"Unsupported Caracciolo path kind: {path_kind!r}")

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
        projected_point, d1, d2, projected_progress = self._project_path_geometry(z, reference)
        tangent_norm = float(np.linalg.norm(d1))
        if tangent_norm > 1.0e-9:
            tangent = np.asarray(d1, dtype=float) / tangent_norm
        else:
            tangent = np.array([np.cos(reference.yaw), np.sin(reference.yaw)], dtype=float)
        path_direction = self._path_direction(reference, context="Caracciolo path command")
        tangent = path_direction * tangent
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        tangent_heading = float(np.arctan2(tangent[1], tangent[0]))
        nominal_speed = max(abs(float(reference.v_x)), self.path_speed_epsilon)
        nominal_accel = float(reference.a_x)
        curvature_base = float((d1[0] * d2[1] - d1[1] * d2[0]) / max(tangent_norm**3, 1.0e-9))
        curvature = path_direction * curvature_base
        omega_path = curvature * nominal_speed

        # Errors expressed in the Frenet-like frame attached to the projected
        # path point: tangent direction + left normal direction.
        delta = np.asarray(projected_point, dtype=float) - z
        tangential_error = float(np.dot(tangent, delta))
        lateral_error = float(np.dot(normal, delta))
        tangent_heading_error = normalize_angle(tangent_heading - float(car_state.theta))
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

    def _posture_coordinates(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[float, float, float, np.ndarray]:
        """Polar posture coordinates built around the look-ahead point.

        `rho` is the distance to the goal output, `alpha` is the heading from
        the robot to the goal, and `beta` is the terminal yaw mismatch once the
        line-of-sight has been reached.
        """
        z, _, _ = self._lookahead_state(car_state)
        dx = float(reference.z[0] - z[0])
        dy = float(reference.z[1] - z[1])
        rho = float(np.hypot(dx, dy))
        gamma = float(np.arctan2(dy, dx)) if rho > 1.0e-9 else float(reference.yaw)
        alpha = normalize_angle(gamma - float(car_state.theta))
        beta = normalize_angle(float(reference.yaw) - gamma)
        c = float(np.cos(car_state.theta))
        s = float(np.sin(car_state.theta))
        x_err = c * dx + s * dy
        y_err = -s * dx + c * dy
        return rho, beta, alpha, np.array([x_err, y_err], dtype=float)

    def _posture_body_command(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Terminal posture regulation branch for quasi-static posture tasks."""
        rho, phi, alpha, _xy_error = self._posture_coordinates(car_state, reference)
        yaw_error = normalize_angle(float(reference.yaw - car_state.theta))
        pose_error = self._lookahead_body_error(car_state, reference.z, reference.yaw)
        if rho <= self.posture_hold_radius and abs(yaw_error) <= self.posture_hold_yaw:
            # Inside the terminal tolerance we explicitly hold zero command.
            return np.zeros(2, dtype=float), np.zeros(2, dtype=float), pose_error, "posture_hold"

        # Classical polar posture regulation: forward motion is tied to the
        # distance-to-go, while yaw control combines pointing-to-target and
        # terminal-heading objectives.
        v_cmd = self.posture_k1 * rho * np.cos(alpha)
        omega_geom = self.posture_k_yaw * alpha - self.posture_lambda * phi
        # Near the goal we smoothly blend from "point to target" geometry to a
        # pure terminal-yaw correction, avoiding abrupt heading flips.
        blend = float(
            np.clip(
                1.0 - rho / max(self.posture_yaw_blend_radius, 1.0e-9),
                0.0,
                1.0,
            )
        )
        omega_cmd = (1.0 - blend) * omega_geom + blend * self.posture_k_yaw * yaw_error

        body_cmd = np.array([v_cmd, omega_cmd], dtype=float)
        body_cmd_dot = np.zeros(2, dtype=float)
        return body_cmd, body_cmd_dot, pose_error, "posture_regulation"

    def _posture_reference_is_dynamic(self, reference: CaraccioloReferenceSample) -> bool:
        """Detect whether a posture-tagged reference is actually moving."""
        threshold = max(self.posture_motion_threshold, 1.0e-9)
        return (
            abs(float(reference.v_x)) > threshold
            or abs(float(reference.omega_z)) > threshold
            or abs(float(reference.a_x)) > threshold
            or abs(float(reference.alpha_z)) > threshold
            or float(np.linalg.norm(np.asarray(reference.z_dot, dtype=float))) > threshold
        )

    def _outer_loop_command(
        self,
        car_state: CaraccioloKinematicState,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Select the appropriate outer-loop branch and enforce command bounds.

        Branch selection is task-driven:
        - `posture_tracking` for moving posture-tagged references,
        - `posture_regulation` / `posture_hold` for terminal posture commands,
        - `path_generic` for path following,
        - `trajectory` for ordinary moving references.
        """
        if "task_kind" in reference.path_data and reference.path_data["task_kind"] == "posture":
            if self._posture_reference_is_dynamic(reference):
                body_cmd, body_cmd_dot, pose_error, _ = self._trajectory_body_command(car_state, reference)
                mode = "posture_tracking"
            else:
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
