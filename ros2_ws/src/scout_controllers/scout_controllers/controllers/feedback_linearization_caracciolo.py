# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Protected feedback-linearization controller for the Caracciolo FL plant.

This file is not just the exact FL law from the model package. It wraps that
law with the project-level supervision needed to use it robustly in practice:

- reference rebuilding directly in the output space `z`
- path progress governing near singular or ill-conditioned regions
- posture supervision when the exact FL chart is a poor choice near the goal
- safe fallback commands when the raw FL input leaves the valid operating set
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.gains import require_gain
from scout_model_caracciolo.controller_law import CaraccioloTrackingControllerLaw
from scout_model_caracciolo.control_step import CaraccioloExtendedFLControlStep
from scout_model_caracciolo.decoupling import decoupling_determinant, decoupling_matrix
from scout_model_caracciolo.extended_fl_model_bridge import CaraccioloExtendedFLModelBridge
from scout_model_caracciolo.outputs import lookahead_acceleration, lookahead_output, lookahead_velocity
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.state import CaraccioloState
from scout_model_caracciolo.validity import evaluate_validity


@dataclass
class _PathGovernorState:
    """Runtime state of the path-progress governor."""

    mode: str
    progress: float
    projected_progress: float
    rate: float
    accel: float


class FeedbackLinearizationCaraccioloController:
    """Protected FL wrapper for the extended Caracciolo model.

    The inner law is the exact input-output feedback linearization on the
    dynamically-extended Caracciolo plant. Around that exact law we keep the
    engineering wrapper needed by the project tasks: path-governed references,
    posture supervision near singular/terminal regions, and a safe fallback when
    the exact FL command leaves the valid operating region.
    """

    _TASK_MODE_CODES = {
        "trajectory": 0.0,
        "posture": 1.0,
        "path_circle": 2.0,
        "path_figure8": 3.0,
    }

    def __init__(self, model: CaraccioloExtendedFLModelBridge, gains: dict[str, Any] | None = None) -> None:
        if gains is None:
            raise ValueError(f"{self.__class__.__name__} requires an explicit Caracciolo gains mapping")
        self.model = model
        self.gains = dict(gains)
        self._controller_name = self.__class__.__name__
        # `law` is the exact dynamic-feedback / feedback-linearization layer
        # defined by the Caracciolo model package. Everything else in this file
        # is an engineering wrapper around that exact core.
        self.law = CaraccioloTrackingControllerLaw(model.config)
        self.reference_manager = CaraccioloReferenceManager(model.config)
        self.lookahead = float(model.config.physical.d0)
        self._wheel_theta_ref = np.zeros(4, dtype=float)
        self._prev_wheel_omega_ref: np.ndarray | None = None
        self._path_state: _PathGovernorState | None = None
        self._active_task_key: str | None = None

    def reset(self) -> None:
        self.reference_manager.reset()
        self._wheel_theta_ref.fill(0.0)
        self._prev_wheel_omega_ref = None
        self._path_state = None
        self._active_task_key = None

    @staticmethod
    def _require_path_value(path_data: dict[str, Any], key: str, *, context: str) -> Any:
        if key not in path_data:
            raise KeyError(f"{context} requires path_data['{key}']")
        return path_data[key]

    def _posture_goal(self, reference: CaraccioloReferenceSample) -> tuple[np.ndarray, np.ndarray]:
        path_data = dict(reference.path_data)
        goal_pose = np.array(
            [
                float(self._require_path_value(path_data, "x_goal", context="Caracciolo posture supervision")),
                float(self._require_path_value(path_data, "y_goal", context="Caracciolo posture supervision")),
                float(self._require_path_value(path_data, "yaw_goal", context="Caracciolo posture supervision")),
            ],
            dtype=float,
        )
        goal_output = np.array(
            [
                goal_pose[0] + self.lookahead * np.cos(goal_pose[2]),
                goal_pose[1] + self.lookahead * np.sin(goal_pose[2]),
            ],
            dtype=float,
        )
        return goal_pose, goal_output

    @staticmethod
    def _require_caracciolo_reference(reference: CaraccioloReferenceSample) -> CaraccioloReferenceSample:
        if not isinstance(reference, CaraccioloReferenceSample):
            raise TypeError("FeedbackLinearizationCaraccioloController requires a CaraccioloReferenceSample")
        return reference

    def _task_key(self, reference: CaraccioloReferenceSample) -> str:
        if "task_kind" in reference.path_data and reference.path_data["task_kind"] == "posture":
            return "posture"
        if str(reference.reference_mode) == "path":
            path_kind = str(self._require_path_value(reference.path_data, "path_kind", context="Caracciolo FL task selection"))
            return f"path:{path_kind}"
        return "trajectory"

    def _reset_task_state_if_needed(self, task_key: str) -> None:
        if task_key == self._active_task_key:
            return
        self._path_state = None
        self._active_task_key = task_key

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

    def _posture_supervision_input(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """Build a safe non-FL posture command near terminal/singular regions.

        When the rover is close to the posture goal or the longitudinal speed
        coordinate is too small, it is safer to temporarily supervise the task
        in a simpler geometric way than to insist on the exact FL chart.
        """
        car_state = CaraccioloState.from_vector(state)
        goal_pose, goal_output = self._posture_goal(reference)
        dx = float(goal_pose[0] - car_state.X)
        dy = float(goal_pose[1] - car_state.Y)
        rho = float(np.hypot(dx, dy))
        yaw_error = float(normalize_angle(goal_pose[2] - car_state.theta))
        c = float(np.cos(car_state.theta))
        s = float(np.sin(car_state.theta))
        e_x_body = c * dx + s * dy
        e_y_body = -s * dx + c * dy

        stop_radius = require_gain(self.gains, "posture_stop_radius", self._controller_name)
        stop_yaw = require_gain(self.gains, "posture_stop_yaw", self._controller_name)
        kv = require_gain(self.gains, "k_posture_rho", self._controller_name)
        ky = require_gain(self.gains, "k_posture_heading", self._controller_name)
        kyaw = require_gain(self.gains, "k_posture_yaw", self._controller_name)
        max_v = require_gain(self.gains, "posture_bootstrap_max_v", self._controller_name)
        max_omega = require_gain(self.gains, "posture_bootstrap_max_omega", self._controller_name)

        if rho <= stop_radius and abs(yaw_error) <= stop_yaw:
            v_des = 0.0
            omega_des = 0.0
            supervision_mode = "posture_hold"
        else:
            v_des = float(np.clip(kv * e_x_body, -max_v, max_v))
            omega_des = float(np.clip(ky * e_y_body + kyaw * yaw_error, -max_omega, max_omega))
            supervision_mode = "posture_supervision"

        eta1_des = float(v_des)
        eta2_des = -self.lookahead * float(omega_des)
        xi_des = require_gain(self.gains, "k_eta1", self._controller_name) * (eta1_des - float(car_state.eta1))
        v1 = require_gain(self.gains, "k_xi", self._controller_name) * (xi_des - float(car_state.xi))
        v2 = require_gain(self.gains, "k_eta2", self._controller_name) * (eta2_des - float(car_state.eta2))
        virtual_input = np.array([v1, v2], dtype=float)

        z = lookahead_output(car_state, self.model.config)
        z_dot = lookahead_velocity(car_state)
        heading = float(car_state.theta)
        z_dot_des = np.array([v_des * np.cos(heading), v_des * np.sin(heading)], dtype=float)
        z_ddot_des = np.array(
            [
                -v_des * omega_des * np.sin(heading),
                v_des * omega_des * np.cos(heading),
            ],
            dtype=float,
        )
        e = goal_output - z
        e_dot = z_dot_des - z_dot
        e_ddot = z_ddot_des - lookahead_acceleration(car_state, self.model.config)
        body_cmd = np.array([v_des, omega_des], dtype=float)
        body_cmd_dot = np.zeros(2, dtype=float)
        return virtual_input, e, e_dot, e_ddot, body_cmd, body_cmd_dot, goal_pose, goal_output, supervision_mode

    @staticmethod
    def _circle_geometry(
        progress: float,
        *,
        radius: float,
        phase: float,
        center_x: float,
        center_y: float,
        direction: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        theta = phase + direction * progress
        pos = np.array([center_x + radius * np.cos(theta), center_y + radius * np.sin(theta)], dtype=float)
        d1 = np.array([-radius * direction * np.sin(theta), radius * direction * np.cos(theta)], dtype=float)
        d2 = np.array([-radius * np.cos(theta), -radius * np.sin(theta)], dtype=float)
        d3 = np.array([radius * direction * np.sin(theta), -radius * direction * np.cos(theta)], dtype=float)
        return pos, d1, d2, d3

    @staticmethod
    def _figure8_geometry(
        progress: float,
        *,
        a: float,
        b: float,
        x0: float,
        y0: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = np.array([x0 + a * np.sin(progress), y0 + 0.5 * b * np.sin(2.0 * progress)], dtype=float)
        d1 = np.array([a * np.cos(progress), b * np.cos(2.0 * progress)], dtype=float)
        d2 = np.array([-a * np.sin(progress), -2.0 * b * np.sin(2.0 * progress)], dtype=float)
        d3 = np.array([-a * np.cos(progress), -4.0 * b * np.cos(2.0 * progress)], dtype=float)
        return pos, d1, d2, d3

    @staticmethod
    def _unwrap_periodic(value: float, anchor: float, period: float) -> float:
        if not np.isfinite(anchor):
            return float(value)
        wrapped = float(value)
        while wrapped - anchor > 0.5 * period:
            wrapped -= period
        while wrapped - anchor < -0.5 * period:
            wrapped += period
        return wrapped

    def _project_circle_progress(self, z: np.ndarray, path_data: dict[str, Any], anchor: float) -> float:
        center_x = float(self._require_path_value(path_data, "center_x", context="Caracciolo FL circle projection"))
        center_y = float(self._require_path_value(path_data, "center_y", context="Caracciolo FL circle projection"))
        phase = float(self._require_path_value(path_data, "phase", context="Caracciolo FL circle projection"))
        direction = float(self._require_path_value(path_data, "direction", context="Caracciolo FL circle projection"))
        theta = float(np.arctan2(z[1] - center_y, z[0] - center_x))
        progress = direction * (theta - phase)
        return self._unwrap_periodic(progress, anchor, 2.0 * np.pi)

    def _project_figure8_progress(self, z: np.ndarray, path_data: dict[str, Any], anchor: float) -> float:
        a = float(self._require_path_value(path_data, "a", context="Caracciolo FL figure8 projection"))
        b = float(self._require_path_value(path_data, "b", context="Caracciolo FL figure8 projection"))
        x0 = float(self._require_path_value(path_data, "x0", context="Caracciolo FL figure8 projection"))
        y0 = float(self._require_path_value(path_data, "y0", context="Caracciolo FL figure8 projection"))
        search_center = anchor if np.isfinite(anchor) else float(
            self._require_path_value(path_data, "progress", context="Caracciolo FL figure8 projection")
        )
        # The figure-8 crosses itself every pi radians of progress. A local
        # search window strictly smaller than pi keeps the projection on the
        # current branch and avoids branch jumps near the crossing.
        half_window = float(
            self._require_path_value(path_data, "projection_half_window", context="Caracciolo FL figure8 projection")
        )
        half_window = min(max(half_window, 0.2 * np.pi), np.pi - 1.0e-3)
        samples = np.linspace(search_center - half_window, search_center + half_window, num=721)
        sample_points = np.column_stack(
            [
                x0 + a * np.sin(samples),
                y0 + 0.5 * b * np.sin(2.0 * samples),
            ]
        )
        delta = sample_points - np.asarray(z, dtype=float)
        idx = int(np.argmin(np.sum(delta * delta, axis=1)))
        return float(samples[idx])

    def _explicit_reference_kinematics(
        self,
        *,
        z: np.ndarray,
        z_dot: np.ndarray,
        z_ddot: np.ndarray,
        z_dddot: np.ndarray,
        tangent_hint: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recover pose/body kinematics from an output-space reference chain."""
        speed_eps = float(self.model.config.fl.reference_speed_epsilon)
        d0 = float(self.model.config.physical.d0)
        z = np.asarray(z, dtype=float).reshape(2)
        z_dot = np.asarray(z_dot, dtype=float).reshape(2)
        z_ddot = np.asarray(z_ddot, dtype=float).reshape(2)
        z_dddot = np.asarray(z_dddot, dtype=float).reshape(2)
        tangent = np.asarray(tangent_hint if tangent_hint is not None else z_dot, dtype=float).reshape(2)
        speed_sq = float(np.dot(z_dot, z_dot))
        speed = float(np.sqrt(speed_sq))
        tangent_norm = float(np.linalg.norm(tangent))

        if tangent_norm > speed_eps:
            heading = float(np.arctan2(tangent[1], tangent[0]))
        elif speed > speed_eps:
            heading = float(np.arctan2(z_dot[1], z_dot[0]))
        else:
            heading = 0.0

        if speed > speed_eps:
            numerator = float(z_dot[0] * z_ddot[1] - z_dot[1] * z_ddot[0])
            omega_z = numerator / max(speed_sq, speed_eps * speed_eps)
            numerator_dot = float(z_dot[0] * z_dddot[1] - z_dot[1] * z_dddot[0])
            speed_sq_dot = 2.0 * float(np.dot(z_dot, z_ddot))
            alpha_z = (
                numerator_dot * speed_sq - numerator * speed_sq_dot
            ) / max(speed_sq * speed_sq, speed_eps**4)
            a_x = float(np.dot(z_dot, z_ddot) / max(speed, speed_eps))
        else:
            omega_z = 0.0
            alpha_z = 0.0
            a_x = 0.0

        pose = np.array(
            [
                float(z[0] - d0 * np.cos(heading)),
                float(z[1] - d0 * np.sin(heading)),
                heading,
            ],
            dtype=float,
        )
        body = np.array([speed, omega_z], dtype=float)
        body_dot = np.array([a_x, alpha_z], dtype=float)
        return pose, body, body_dot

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
        if path_kind == "circle":
            projected_progress = self._project_circle_progress(z_now, path_data, anchor)
            geometry_fn = lambda s: self._circle_geometry(
                s,
                radius=float(self._require_path_value(path_data, "radius", context="Caracciolo FL circle path")),
                phase=float(self._require_path_value(path_data, "phase", context="Caracciolo FL circle path")),
                center_x=float(self._require_path_value(path_data, "center_x", context="Caracciolo FL circle path")),
                center_y=float(self._require_path_value(path_data, "center_y", context="Caracciolo FL circle path")),
                direction=float(self._require_path_value(path_data, "direction", context="Caracciolo FL circle path")),
            )
        elif path_kind == "figure8":
            projected_progress = self._project_figure8_progress(z_now, path_data, anchor)
            geometry_fn = lambda s: self._figure8_geometry(
                s,
                a=float(self._require_path_value(path_data, "a", context="Caracciolo FL figure8 path")),
                b=float(self._require_path_value(path_data, "b", context="Caracciolo FL figure8 path")),
                x0=float(self._require_path_value(path_data, "x0", context="Caracciolo FL figure8 path")),
                y0=float(self._require_path_value(path_data, "y0", context="Caracciolo FL figure8 path")),
            )
        else:
            raise ValueError(f"Unsupported FL path kind: {path_kind}")

        pos_proj, tangent_proj, _, _ = geometry_fn(projected_progress)
        tangent_norm = float(np.linalg.norm(tangent_proj))
        del pos_proj, tangent_proj, tangent_norm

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

    def _build_tracking_reference(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> tuple[CaraccioloReferenceSample, str, float]:
        task_key = self._task_key(reference)
        self._reset_task_state_if_needed(task_key)
        if task_key == "posture":
            del state, dt, t
            return reference, "posture", 1.0
        if task_key.startswith("path:"):
            tracking_ref, governor_scale = self._path_reference(state, reference, dt, t)
            path_kind = str(self._require_path_value(reference.path_data, "path_kind", context="Caracciolo FL task mode"))
            return tracking_ref, f"path_{path_kind}", governor_scale
        return reference, "trajectory", 1.0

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

    def update(
        self,
        state: np.ndarray,
        reference: CaraccioloReferenceSample,
        dt: float,
        t: float,
    ) -> CaraccioloExtendedFLControlStep:
        car_ref = self._require_caracciolo_reference(reference)
        # First decide which reference branch should be active: plain
        # trajectory, path-governed output tracking, or posture handling.
        tracking_ref, task_mode, governor_scale = self._build_tracking_reference(state, car_ref, dt, t)
        fallback_active = False
        supervision_active = False
        supervision_mode = ""
        goal_pose_override: np.ndarray | None = None
        goal_output_override: np.ndarray | None = None
        body_cmd_override = np.zeros(2, dtype=float)
        body_cmd_dot_override = np.zeros(2, dtype=float)
        posture_goal_body = np.zeros(2, dtype=float)
        posture_goal_body_dot = np.zeros(2, dtype=float)
        raw_virtual_input = np.full(2, np.nan, dtype=float)
        input_clipped = False

        use_posture_supervision = False
        if task_mode == "posture":
            goal_pose, goal_output = self._posture_goal(car_ref)
            goal_pose_override = goal_pose.copy()
            goal_output_override = goal_output.copy()
            pose_now = self.model.pose_from_state(state)
            rho_goal = float(np.hypot(goal_pose[0] - pose_now[0], goal_pose[1] - pose_now[1]))
            yaw_goal = abs(float(normalize_angle(goal_pose[2] - pose_now[2])))
            eta1_abs = abs(float(CaraccioloState.from_vector(state).eta1))
            if (
                eta1_abs <= 1.25 * float(self.model.config.fl.eta1_min)
                or rho_goal <= require_gain(self.gains, "posture_switch_radius", self._controller_name)
                or yaw_goal <= require_gain(self.gains, "posture_switch_yaw", self._controller_name)
            ):
                use_posture_supervision = True

        if use_posture_supervision:
            # Replace exact FL with the dedicated posture-supervision branch.
            supervision_active = True
            (
                virtual_input,
                e,
                e_dot,
                e_ddot,
                body_cmd_override,
                body_cmd_dot_override,
                goal_pose_override,
                goal_output_override,
                supervision_mode,
            ) = self._posture_supervision_input(state, car_ref)
            validity = evaluate_validity(state, None, self.model.config)
            jerk_command = np.asarray(tracking_ref.z_dddot, dtype=float)
        else:
            try:
                # Nominal path: run the exact FL law and only then validate the
                # resulting command against the model-side admissibility checks.
                result = self.law.compute(state, tracking_ref)
                raw_virtual_input = result.virtual_input.copy()
                validity = evaluate_validity(state, raw_virtual_input, self.model.config)
                if not validity.valid:
                    raise ValueError(",".join(validity.reasons) if validity.reasons else "invalid_decoupling_region")
                limit = np.asarray(self.model.config.fl.max_virtual_input, dtype=float)
                virtual_input = np.clip(raw_virtual_input, -limit, limit)
                input_clipped = not np.allclose(virtual_input, raw_virtual_input)
                jerk_command = result.jerk_command.copy()
                e = result.e.copy()
                e_dot = result.e_dot.copy()
                e_ddot = result.e_ddot.copy()
            except ValueError:
                # Any loss of validity in the FL channel redirects control to a
                # safer virtual input instead of sending an exact-but-invalid
                # command to the extended plant.
                fallback_active = True
                virtual_input, e, e_dot, e_ddot, input_clipped = self._safe_virtual_input(state, tracking_ref)
                validity = evaluate_validity(state, None, self.model.config)
                jerk_command = np.asarray(tracking_ref.z_dddot, dtype=float)

        alpha = decoupling_matrix(state, self.model.config)
        tracking_pose = np.array([tracking_ref.x, tracking_ref.y, tracking_ref.yaw], dtype=float)
        tracking_body = np.array([tracking_ref.v_x, tracking_ref.omega_z], dtype=float)
        tracking_body_dot = np.array([tracking_ref.a_x, tracking_ref.alpha_z], dtype=float)
        tracking_z = np.asarray(tracking_ref.z, dtype=float)
        if task_mode == "posture" and goal_pose_override is not None and goal_output_override is not None:
            tracking_pose = goal_pose_override.copy()
            tracking_z = goal_output_override.copy()
            tracking_body = posture_goal_body.copy()
            tracking_body_dot = posture_goal_body_dot.copy()
        command_body = body_cmd_override.copy() if supervision_active else tracking_body.copy()
        command_body_dot = body_cmd_dot_override.copy() if supervision_active else tracking_body_dot.copy()
        wheel_omega_ref, wheel_alpha_ref = self.model.body_to_wheel_reference(
            float(command_body[0]),
            float(command_body[1]),
            float(command_body_dot[0]),
            float(command_body_dot[1]),
        )
        if self._prev_wheel_omega_ref is not None:
            self._wheel_theta_ref = self._wheel_theta_ref + 0.5 * max(float(dt), 1.0e-6) * (
                self._prev_wheel_omega_ref + wheel_omega_ref
            )
        self._prev_wheel_omega_ref = wheel_omega_ref.copy()
        wheel_theta_ref = self._wheel_theta_ref.copy()
        # Diagnostics make the control-layer decisions explicit: exact FL valid,
        # supervised posture branch, or safe fallback branch.
        diagnostics: dict[str, Any] = {
            "virtual_input": virtual_input.copy(),
            "virtual_input_raw": raw_virtual_input.copy(),
            "decoupling_condition": np.array([float(np.linalg.cond(alpha))], dtype=float),
            "decoupling_rank": np.array([float(np.linalg.matrix_rank(alpha))], dtype=float),
            "decoupling_determinant": np.array([decoupling_determinant(state, self.model.config)], dtype=float),
            "fl_validity_flag": np.array([1.0 if validity.valid and not fallback_active and not supervision_active else 0.0], dtype=float),
            "fl_fallback_flag": np.array([1.0 if fallback_active else 0.0], dtype=float),
            "fl_input_clipped_flag": np.array([1.0 if input_clipped else 0.0], dtype=float),
            "fl_error_0": e.copy(),
            "fl_error_1": e_dot.copy(),
            "fl_error_2": e_ddot.copy(),
            "body_cmd": command_body.copy(),
            "body_cmd_dot": command_body_dot.copy(),
            "jerk_command": jerk_command.copy(),
            "governor_scale": np.array([float(governor_scale)], dtype=float),
            "task_mode_code": np.array([self._TASK_MODE_CODES[task_mode]], dtype=float),
            "task_supervision_flag": np.array([1.0 if supervision_active else 0.0], dtype=float),
            "tracking_reference_pose": tracking_pose.copy(),
            "tracking_reference_body": tracking_body.copy(),
            "tracking_reference_body_dot": tracking_body_dot.copy(),
            "tracking_reference_z": tracking_z.copy(),
            "tracking_reference_z_dot": np.asarray(tracking_ref.z_dot, dtype=float),
            "tracking_reference_z_ddot": np.asarray(tracking_ref.z_ddot, dtype=float),
        }
        if supervision_active:
            diagnostics["posture_supervision_mode"] = supervision_mode
        if task_mode.startswith("path_"):
            diagnostics["path_progress"] = np.array(
                [float(self._require_path_value(tracking_ref.path_data, "progress", context="Caracciolo FL diagnostics"))],
                dtype=float,
            )
            diagnostics["path_projected_progress"] = np.array(
                [
                    float(
                        self._require_path_value(
                            tracking_ref.path_data,
                            "projected_progress",
                            context="Caracciolo FL diagnostics",
                        )
                    )
                ],
                dtype=float,
            )

        return CaraccioloExtendedFLControlStep(
            virtual_input=virtual_input.copy(),
            wheel_theta_ref=wheel_theta_ref,
            wheel_omega_ref=wheel_omega_ref,
            wheel_alpha_ref=wheel_alpha_ref,
            body_reference=command_body.copy(),
            body_reference_dot=command_body_dot.copy(),
            diagnostics=diagnostics,
        )
