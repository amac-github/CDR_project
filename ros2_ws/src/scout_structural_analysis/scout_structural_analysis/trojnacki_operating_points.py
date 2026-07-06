# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Canonical operating points for the reduced Trojnacki wheel-drive model.

The structural-analysis package does not use the full 14-state Trojnacki rover
here. Instead, it studies the reduced two-state wheel-drive subsystem

    x = [i, omega]

where:
- ``i`` is the motor current of the representative drive unit;
- ``omega`` is the wheel angular speed.

The operating points below are chosen to excite different columns of the local
regressors and observability/reachability maps:
- ``rest`` isolates the trivial origin;
- ``current_rich`` emphasizes the resistive/current-dependent channel;
- ``speed_rich`` emphasizes the back-EMF / speed-dependent channel;
- ``mixed_excitation`` activates both channels together.
"""

import numpy as np

from scout_structural_analysis.trojnacki_wheel_drive_model import (
    TrojnackiWheelDriveNominalParameters,
    trojnacki_wheel_drive_nominal_parameters,
)


def trojnacki_wheel_drive_rest_state() -> np.ndarray:
    """Return the zero-current, zero-speed reference operating point."""
    return np.array([0.0, 0.0], dtype=float)


def trojnacki_wheel_drive_current_rich_state(
    parameters: TrojnackiWheelDriveNominalParameters | None = None,
) -> np.ndarray:
    """Return a state with current excitation and negligible wheel speed.

    The chosen magnitude is a moderate fraction of the stall current so the
    structural studies probe the electrical channel without pushing the toy
    operating point to unrealistic extremes.
    """
    params = trojnacki_wheel_drive_nominal_parameters() if parameters is None else parameters
    return np.array([0.30 * params.stall_current, 0.0], dtype=float)


def trojnacki_wheel_drive_speed_rich_state(
    parameters: TrojnackiWheelDriveNominalParameters | None = None,
) -> np.ndarray:
    """Return a state with speed excitation and negligible current.

    This regime highlights the observability/identifiability contribution of
    the back-EMF term, which scales with wheel speed.
    """
    params = trojnacki_wheel_drive_nominal_parameters() if parameters is None else parameters
    return np.array([0.0, 0.40 * params.wheel_omega_no_load], dtype=float)


def trojnacki_wheel_drive_mixed_excitation_state(
    parameters: TrojnackiWheelDriveNominalParameters | None = None,
) -> np.ndarray:
    """Return a state where both current and speed channels are active.

    This is often the most informative local regime because both parameter
    directions ``R_d`` and ``k_e n_d`` appear simultaneously in the reduced
    wheel-drive equations.
    """
    params = trojnacki_wheel_drive_nominal_parameters() if parameters is None else parameters
    return np.array([0.25 * params.stall_current, 0.35 * params.wheel_omega_no_load], dtype=float)


def trojnacki_wheel_drive_operating_points(
    parameters: TrojnackiWheelDriveNominalParameters | None = None,
) -> dict[str, np.ndarray]:
    """Collect the canonical operating points for the reduced Trojnacki model.

    The returned dictionary is reused across observability, accessibility and
    parameter-identifiability reports so all structural studies compare the same
    small set of representative regimes.
    """
    params = trojnacki_wheel_drive_nominal_parameters() if parameters is None else parameters
    return {
        "rest": trojnacki_wheel_drive_rest_state(),
        "current_rich": trojnacki_wheel_drive_current_rich_state(params),
        "speed_rich": trojnacki_wheel_drive_speed_rich_state(params),
        "mixed_excitation": trojnacki_wheel_drive_mixed_excitation_state(params),
    }
