# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Small command containers exchanged by Caracciolo controllers and plants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CaraccioloExtendedFLControlStep:
    """Virtual input and wheel-speed reference for the extended FL plant."""

    virtual_input: np.ndarray
    wheel_omega_ref: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CaraccioloTorqueControlStep:
    """Wheel torques and wheel-speed reference for the reduced plant."""

    torque_cmd: np.ndarray
    wheel_omega_ref: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
