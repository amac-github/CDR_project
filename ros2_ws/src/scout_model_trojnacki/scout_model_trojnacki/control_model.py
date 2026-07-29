# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Smooth control model derived from the Trojnacki wheel-drive chain.

The paper plant is kept in :mod:`scout_model_trojnacki.plant` and is used for
structural analysis.  Controller synthesis uses the differentiable nominal
closure implemented here.  The state remains the complete 14-state vector

    x = [q, nu, omega_w, i_w]

and the physical cascade remains explicit:

    voltage -> current -> motor torque -> wheel acceleration -> body -> pose.

The contact closure is written through the velocity defect
``s = H omega_w - nu``.  It is the regularized version used to make exact
inversion and Lyapunov backstepping well posed in the nominal experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np

Array = np.ndarray


def wrap_angle(angle: float | Array) -> float | Array:
    wrapped = (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


@dataclass(frozen=True)
class ControlModelParameters:
    wheel_radius: float = 0.0965
    track_width: float = 0.52
    lateral_gain: float = 0.060
    wheel_inertia: float = 0.018
    torque_gain: float = 1.28048
    wheel_damping: float = 0.040
    slip_stiffness: float = 7.0
    body_slip_gain: float = 18.0
    inductance: float = 0.020
    resistance: float = 0.317
    back_emf_gear: float = 1.5953

    def with_electrical_parameters(self, *, resistance: float, back_emf_gear: float) -> "ControlModelParameters":
        return replace(self, resistance=float(resistance), back_emf_gear=float(back_emf_gear))


class ControlOrientedTrojnackiPlant:
    """Nominal 14-state model used by the three Trojnacki controllers."""

    state_size = 14
    input_size = 4

    def __init__(self, parameters: ControlModelParameters | None = None) -> None:
        self.p = parameters or ControlModelParameters()
        r = self.p.wheel_radius
        w = self.p.track_width
        lg = self.p.lateral_gain
        # Wheel order: front-left, front-right, rear-left, rear-right.
        self.H = np.array(
            [
                [r / 4.0, r / 4.0, r / 4.0, r / 4.0],
                [lg, -lg, -lg, lg],
                [-r / w, r / w, -r / w, r / w],
            ],
            dtype=float,
        )
        self.H_pinv = np.linalg.pinv(self.H)

    @staticmethod
    def pack(pose: Array, body_velocity: Array, wheel_speed: Array, current: Array) -> Array:
        return np.concatenate(
            [
                np.asarray(pose, dtype=float).reshape(3),
                np.asarray(body_velocity, dtype=float).reshape(3),
                np.asarray(wheel_speed, dtype=float).reshape(4),
                np.asarray(current, dtype=float).reshape(4),
            ]
        )

    @staticmethod
    def unpack(state: Array) -> tuple[Array, Array, Array, Array]:
        x = np.asarray(state, dtype=float).reshape(14)
        return x[:3], x[3:6], x[6:10], x[10:14]

    def clone_with_electrical_parameters(self, *, resistance: float, back_emf_gear: float) -> "ControlOrientedTrojnackiPlant":
        return ControlOrientedTrojnackiPlant(
            self.p.with_electrical_parameters(resistance=resistance, back_emf_gear=back_emf_gear)
        )

    def input_field(self, wheel_index: int) -> Array:
        field = np.zeros(14)
        field[10 + int(wheel_index)] = 1.0 / self.p.inductance
        return field

    def slip(self, state: Array) -> Array:
        _q, nu, omega, _current = self.unpack(state)
        return self.H @ omega - nu

    def wheel_load(self, state: Array) -> Array:
        _q, _nu, omega, _current = self.unpack(state)
        return self.p.wheel_damping * omega + self.H.T @ (self.p.slip_stiffness * self.slip(state))

    def wheel_terms(self, state: Array, voltage: Array) -> tuple[Array, Array, Array, Array, Array]:
        _q, _nu, omega, current = self.unpack(state)
        u = np.asarray(voltage, dtype=float).reshape(4)
        slip = self.slip(state)
        load = self.wheel_load(state)
        torque = self.p.torque_gain * current
        omega_dot = (torque - load) / self.p.wheel_inertia
        current_dot = (
            u - self.p.resistance * current - self.p.back_emf_gear * omega
        ) / self.p.inductance
        return omega_dot, current_dot, slip, torque, load

    def dynamics(self, state: Array, voltage: Array) -> Array:
        pose, nu, _omega, _current = self.unpack(state)
        psi = float(pose[2])
        rotation = np.array(
            [
                [math.cos(psi), -math.sin(psi), 0.0],
                [math.sin(psi), math.cos(psi), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        omega_dot, current_dot, slip, _torque, _load = self.wheel_terms(state, voltage)
        nu_dot = self.H @ omega_dot + self.p.body_slip_gain * slip
        pose_dot = rotation @ nu
        return self.pack(pose_dot, nu_dot, omega_dot, current_dot)

    def drift(self, state: Array) -> Array:
        return self.dynamics(state, np.zeros(4))

    def trim_from_body(self, pose: Array, body_velocity: Array) -> tuple[Array, Array, Array]:
        omega = self.H_pinv @ np.asarray(body_velocity, dtype=float).reshape(3)
        temporary = self.pack(pose, body_velocity, omega, np.zeros(4))
        current = self.wheel_load(temporary) / self.p.torque_gain
        voltage = self.p.resistance * current + self.p.back_emf_gear * omega
        return omega, current, voltage

    def rk4(self, state: Array, voltage: Array, dt: float) -> Array:
        x = np.asarray(state, dtype=float)
        u = np.asarray(voltage, dtype=float)
        k1 = self.dynamics(x, u)
        k2 = self.dynamics(x + 0.5 * dt * k1, u)
        k3 = self.dynamics(x + 0.5 * dt * k2, u)
        k4 = self.dynamics(x + dt * k3, u)
        next_state = x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        next_state[2] = wrap_angle(next_state[2])
        return next_state


__all__ = [
    "ControlModelParameters",
    "ControlOrientedTrojnackiPlant",
    "wrap_angle",
]
