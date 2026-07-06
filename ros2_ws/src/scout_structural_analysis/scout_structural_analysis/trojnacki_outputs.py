# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Output-set definitions for the reduced Trojnacki wheel-drive model.

The structural observability studies do not assume one unique sensor suite.
Instead, they compare multiple measurement scenarios on the same 2-state model:

- `I`: current-only measurement;
- `W`: wheel-speed-only measurement;
- `Z`: full-state measurement baseline.

This file provides the names, output matrices and callable output maps for
those scenarios.
"""

import numpy as np


def trojnacki_wheel_drive_supported_output_sets() -> tuple[str, ...]:
    """Return the supported Trojnacki wheel-drive output-set identifiers."""
    return ("I", "W", "Z")


def trojnacki_wheel_drive_output_names(output_set: str) -> list[str]:
    """Return human-readable names for one chosen output set.

    Conventions:

    - `I` -> current only
    - `W` -> wheel speed only
    - `Z` -> full reduced state `[current, wheel_omega]`
    """
    key = str(output_set).strip().upper()
    if key == "I":
        return ["current"]
    if key == "W":
        return ["wheel_omega"]
    if key == "Z":
        return ["current", "wheel_omega"]
    raise KeyError(f"Unsupported Trojnacki wheel-drive output set: {output_set}")


def trojnacki_wheel_drive_output_matrix(output_set: str) -> np.ndarray:
    """Return the linear output matrix `C` associated with one output set.

    Since the reduced wheel-drive state is `x = [current, wheel_omega]`, each
    supported output set corresponds to a simple selector matrix.
    """
    key = str(output_set).strip().upper()
    if key == "I":
        return np.array([[1.0, 0.0]], dtype=float)
    if key == "W":
        return np.array([[0.0, 1.0]], dtype=float)
    if key == "Z":
        return np.eye(2, dtype=float)
    raise KeyError(f"Unsupported Trojnacki wheel-drive output set: {output_set}")


def trojnacki_wheel_drive_output_map(output_set: str):
    """Return the callable output map `h(x) = Cx` for one output set."""
    C = trojnacki_wheel_drive_output_matrix(output_set)
    # The reduced wheel-drive outputs are linear in the state, so the output
    # map is simply a matrix-vector product with the corresponding selector `C`.
    return lambda x: C @ np.asarray(x, dtype=float).reshape(-1)
