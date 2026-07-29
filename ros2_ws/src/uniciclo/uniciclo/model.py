# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .math_utils import wrap_angle


@dataclass(frozen=True)
class PlantParameters:
    # Scout Mini bare chassis values used in the unicycle reduction.
    # mass comes from the AgileX user manual; inertia is estimated from
    # the rectangular footprint L x W because the datasheet does not provide Iz.
    mass: float = 20.0
    inertia: float = 0.6780066666666668
    linear_drag: float = 2.0
    yaw_drag: float = 0.25


@dataclass(frozen=True)
class Geometry:
    wheelbase: float = 0.452
    track_width: float = 0.450
    wheel_radius: float = 0.0825


@dataclass
class AdaptiveEstimates:
    mass: float
    inertia: float
    linear_drag: float = 1.0
    yaw_drag: float = 0.25


@dataclass(frozen=True)
class Command:
    first: float
    second: float


@dataclass(frozen=True)
class ReducedReference:
    v: float
    omega: float
    a: float
    alpha: float
    x: float
    y: float
    theta: float


@dataclass(frozen=True)
class PathFrame:
    x: float
    y: float
    theta: float
    curvature: float
    cross_track: float
    heading_error: float
    normal_x: float
    normal_y: float
    tangent_x: float
    tangent_y: float


def kinematic_derivative(state: np.ndarray, command: Command) -> np.ndarray:
    _x, _y, theta = state[:3]
    return np.array(
        [command.first * math.cos(theta), command.first * math.sin(theta), command.second],
        dtype=float,
    )


def dynamic_derivative(
    state: np.ndarray,
    command: Command,
    plant: PlantParameters,
    disturbance: Command = Command(0.0, 0.0),
) -> np.ndarray:
    _x, _y, theta, v, omega = state
    force = command.first + disturbance.first - plant.linear_drag * v
    yaw_torque = command.second + disturbance.second - plant.yaw_drag * omega
    return np.array(
        [
            v * math.cos(theta),
            v * math.sin(theta),
            omega,
            force / plant.mass,
            yaw_torque / plant.inertia,
        ],
        dtype=float,
    )


def normalize_state_angles(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=float).copy()
    state[2] = wrap_angle(float(state[2]))
    return state


def body_pose_error(state: np.ndarray, reference: ReducedReference) -> np.ndarray:
    x, y, theta = state[:3]
    dx = reference.x - x
    dy = reference.y - y
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array(
        [c * dx + s * dy, -s * dx + c * dy, wrap_angle(reference.theta - theta)],
        dtype=float,
    )


def posture_coordinates(state: np.ndarray, goal: np.ndarray) -> tuple[float, float, float]:
    x, y, theta = state[:3]
    gx, gy, gtheta = goal
    dx = gx - x
    dy = gy - y
    rho = math.hypot(dx, dy)
    gamma = math.atan2(dy, dx)
    alpha = wrap_angle(gamma - theta)
    beta = wrap_angle(gtheta - gamma)
    return rho, alpha, beta


def wheel_lateral_residuals(vy: float, omega: float, geometry: Geometry) -> np.ndarray:
    half_length = 0.5 * geometry.wheelbase
    x_coordinates = np.array([half_length, half_length, -half_length, -half_length])
    return float(vy) + float(omega) * x_coordinates


def wheel_longitudinal_speeds(vx: float, omega: float, geometry: Geometry) -> np.ndarray:
    half_track = 0.5 * geometry.track_width
    y_coordinates = np.array([half_track, -half_track, half_track, -half_track])
    return float(vx) - float(omega) * y_coordinates
