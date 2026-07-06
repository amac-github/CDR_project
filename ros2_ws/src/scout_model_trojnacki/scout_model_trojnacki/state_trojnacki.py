# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Structured view of the Trojnacki 14-dimensional plant state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class TrojnackiState:
    """Dataclass wrapper around the canonical Trojnacki state vector.

    State layout used across the Trojnacki package:

    - indices 0:3   -> world-frame pose `[x, y, yaw]`
    - indices 3:6   -> body-frame velocities `[v_Rx, v_Ry, omega_z]`
    - indices 6:10  -> wheel angular speeds for the 4 wheels
    - indices 10:14 -> drive currents for the 4 wheels

    The 4-wheel order follows the package kinematic convention:
    front-left, front-right, back-left, back-right.
    """

    # Pose of the rover in the inertial/world frame.
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    # Planar body velocities expressed in frame {R}.
    v_Rx: float = 0.0
    v_Ry: float = 0.0
    omega_z: float = 0.0

    # Per-wheel internal states, ordered as:
    # [front_left, front_right, back_left, back_right].
    wheel_omega: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    current: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))

    @classmethod
    def from_vector(cls, state: Sequence[float]) -> "TrojnackiState":
        """Build the structured state from the canonical 14-entry vector."""

        vector = np.asarray(state, dtype=float)
        if vector.shape != (14,):
            raise ValueError("Trojnacki state must be shape (14,)")
        return cls(
            x=float(vector[0]),
            y=float(vector[1]),
            yaw=float(vector[2]),
            v_Rx=float(vector[3]),
            v_Ry=float(vector[4]),
            omega_z=float(vector[5]),
            wheel_omega=np.asarray(vector[6:10], dtype=float).copy(),
            current=np.asarray(vector[10:14], dtype=float).copy(),
        )

    def as_vector(self) -> np.ndarray:
        """Pack the dataclass fields back into the canonical 14-entry vector."""

        vector = np.zeros(14, dtype=float)
        vector[0] = self.x
        vector[1] = self.y
        vector[2] = self.yaw
        vector[3] = self.v_Rx
        vector[4] = self.v_Ry
        vector[5] = self.omega_z
        vector[6:10] = np.asarray(self.wheel_omega, dtype=float)
        vector[10:14] = np.asarray(self.current, dtype=float)
        return vector

    @property
    def pose(self) -> np.ndarray:
        """Return only the pose block `[x, y, yaw]`."""

        return np.array([self.x, self.y, self.yaw], dtype=float)

    @property
    def body(self) -> np.ndarray:
        """Return the reduced body state `[v_Rx, omega_z]`.

        This compact 2D view is useful when only forward speed and yaw rate
        matter, for example in body-level reference tracking.
        """

        return np.array([self.v_Rx, self.omega_z], dtype=float)

    @property
    def body_full(self) -> np.ndarray:
        """Return the full planar body-velocity block `[v_Rx, v_Ry, omega_z]`."""

        return np.array([self.v_Rx, self.v_Ry, self.omega_z], dtype=float)


__all__ = ["TrojnackiState"]
