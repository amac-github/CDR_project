# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Shared lightweight data containers for controller I/O.

These types provide a package-local, controller-oriented view of references and
commands. They are intentionally simpler than the model-specific bridge/control
step classes and capture only the common contract needed by the generic
controller layer.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ReferenceSample:
    """Generic controller-side reference sample.

    The fields describe the reference simultaneously in:

    - chassis/body form: pose, forward speed, yaw rate, and their derivatives
    - wheel form: per-wheel position, speed, and acceleration references
    - optional path metadata: extra scenario-specific information used by
      path-following, posture, or identification branches
    """

    time: float = 0.0
    # Typical values are "body", "wheel", or "path", depending on which part
    # of the controller stack is expected to consume the reference directly.
    reference_mode: str = "body"
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v_x: float = 0.0
    omega_z: float = 0.0
    a_x: float = 0.0
    alpha_z: float = 0.0
    wheel_theta: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    wheel_omega: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    wheel_alpha: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    # `path_data` carries task-specific annotations such as path geometry,
    # posture goals, staged identification labels, or progress variables.
    path_data: dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "ReferenceSample":
        """Return a deep-enough copy for controller runtime usage.

        Numpy arrays and the `path_data` mapping are copied so downstream code
        can mutate the returned sample without aliasing the original container.
        """
        return ReferenceSample(
            time=self.time,
            reference_mode=self.reference_mode,
            x=self.x,
            y=self.y,
            yaw=self.yaw,
            v_x=self.v_x,
            omega_z=self.omega_z,
            a_x=self.a_x,
            alpha_z=self.alpha_z,
            wheel_theta=self.wheel_theta.copy(),
            wheel_omega=self.wheel_omega.copy(),
            wheel_alpha=self.wheel_alpha.copy(),
            path_data=dict(self.path_data),
        )


@dataclass
class ControlStep:
    """Generic controller output shared by voltage/torque-level branches.

    The command bundles both the actuation-oriented quantities actually sent to
    the plant and the intermediate references useful for logging, plotting, and
    hierarchical controller integration.
    """

    voltage: np.ndarray
    wheel_theta_ref: np.ndarray
    wheel_omega_ref: np.ndarray
    wheel_alpha_ref: np.ndarray
    torque_cmd: np.ndarray
    current_cmd: np.ndarray
    body_reference: np.ndarray
    body_reference_dot: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def body_cmd(self) -> np.ndarray:
        """Backward-compatible alias for the commanded body reference."""
        return self.body_reference

    @property
    def body_cmd_dot(self) -> np.ndarray:
        """Backward-compatible alias for the commanded body-reference derivative."""
        return self.body_reference_dot


__all__ = ["ControlStep", "ReferenceSample"]
