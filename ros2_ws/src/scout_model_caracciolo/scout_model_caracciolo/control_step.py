# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Control-step containers for the Caracciolo model branches.

This module does not implement controller logic itself. Instead it defines the
data shapes used to pass one controller evaluation downstream to the
corresponding plant/bridge layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CaraccioloExtendedFLControlStep:
    """Controller step for the dynamically-extended FL plant.

    This is the control-step shape used by the feedback-linearization branch
    on the extended Caracciolo plant.

    The primary command is `virtual_input`, i.e. the 2D input of the exact FL
    chart. The remaining fields carry synchronized references and diagnostics so
    the bridge can forward both commands and context together.
    """

    # Virtual input produced by the Caracciolo FL inversion.
    virtual_input: np.ndarray
    # Wheel-level references synthesized from the current reference sample.
    wheel_theta_ref: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    wheel_omega_ref: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    wheel_alpha_ref: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    # Body/pseudo-velocity reference views used by higher-level tooling.
    body_reference: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    body_reference_dot: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    # Open-ended diagnostic payload attached by the controller/bridge.
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CaraccioloTorqueControlStep:
    """Controller step for the reduced torque-level Caracciolo model.

    Here the primary actuation variable is `torque_cmd`, while `u_cmd` stores
    the associated reduced-model virtual/body command when available.
    """

    # Left/right wheel torque command for the reduced torque plant.
    torque_cmd: np.ndarray
    # Auxiliary 2D reduced-model command associated with the torque request.
    u_cmd: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    # Wheel-level references mirrored across front/rear axles in the planar model.
    wheel_theta_ref: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    wheel_omega_ref: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    wheel_alpha_ref: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=float))
    # Body/pseudo-velocity reference views used for logging and supervision.
    body_reference: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    body_reference_dot: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    # Open-ended diagnostic payload attached by the controller/bridge.
    diagnostics: dict[str, Any] = field(default_factory=dict)
