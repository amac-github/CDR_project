# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Reference data shared by the Caracciolo scenario and controller packages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Struttura dati comune che raccoglie posa, velocità, accelerazioni e metadati del riferimento passato ai diversi
# controllori.
@dataclass
class ReferenceSample:
    """Reference pose, body motion and wheel motion at one simulation instant."""

    time: float = 0.0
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
    path_data: dict[str, Any] = field(default_factory=dict)

    # Crea una copia indipendente del campione di riferimento, duplicando gli array per evitare modifiche
    # accidentali condivise tra generatori e controllori.
    def copy(self) -> "ReferenceSample":
        """Return an independent copy of the mutable arrays and path metadata."""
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


__all__ = ["ReferenceSample"]
