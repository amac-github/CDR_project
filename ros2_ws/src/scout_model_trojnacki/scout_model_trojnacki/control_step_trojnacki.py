# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Data container for one controller output sample in the Trojnacki branch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TrojnackiControlStep:
    """
    Voltage-level control packet for the Trojnacki branch.

    A single control step can carry both:
    - the command actually sent to the plant (typically ``voltage``)
    - the internal references and intermediate commands used to produce it
    - arbitrary diagnostics consumed by bridges, loggers and analysis code
    """

    # Final actuator-space command applied to the four drive units.
    voltage: np.ndarray
    # Wheel-space references associated with the current step.
    wheel_theta_ref: np.ndarray
    wheel_omega_ref: np.ndarray
    wheel_alpha_ref: np.ndarray
    # Intermediate commands produced by the controller before voltage mapping.
    torque_cmd: np.ndarray
    current_cmd: np.ndarray
    # Reduced body-level reference and its time derivative, usually
    # ``[v_Rx, omega_z]`` and ``[a_Rx, alpha_z]`` for the Trojnacki branch.
    body_reference: np.ndarray
    body_reference_dot: np.ndarray
    # Optional legacy/auxiliary command channel kept for compatibility.
    u_cmd: np.ndarray | None = None
    # Free-form diagnostic payload used by special modes and instrumentation.
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def body_cmd(self) -> np.ndarray:
        """Compatibility alias for ``body_reference``."""
        return self.body_reference

    @property
    def body_cmd_dot(self) -> np.ndarray:
        """Compatibility alias for ``body_reference_dot``."""
        return self.body_reference_dot


__all__ = ["TrojnackiControlStep"]
