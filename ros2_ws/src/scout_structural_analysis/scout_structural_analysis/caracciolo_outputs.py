# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Output-set definitions for the Caracciolo structural-analysis branch.

The Caracciolo model is studied under multiple possible measurement choices:

- `Y1`: full extended state;
- `Y2`: pose plus reduced pseudo-velocities;
- `Y3`: pose only;
- `Z`: look-ahead output used by the feedback-linearization formulation.

These output sets are reused by observability and identifiability analyses to
compare how much structural information is available under different sensing
hypotheses.
"""

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.outputs import lookahead_output
from scout_model_caracciolo.state import CaraccioloState


# Human-readable labels for each supported Caracciolo output set.
OUTPUT_NAMES: dict[str, tuple[str, ...]] = {
    "Y1": ("X", "Y", "theta", "eta1", "eta2", "xi"),
    "Y2": ("X", "Y", "theta", "eta1", "eta2"),
    "Y3": ("X", "Y", "theta"),
    "Z": ("z1", "z2"),
}


def _state(x: np.ndarray) -> CaraccioloState:
    """Normalize a raw vector into the extended Caracciolo state container."""
    return CaraccioloState.from_vector(np.asarray(x, dtype=float).reshape(-1))


def output_y1_full_state(
    x: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the full extended-state output `Y1 = [X, Y, theta, eta1, eta2, xi]`."""
    del config
    return _state(x).as_vector()


def output_y2_pose_pseudovelocity(
    x: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return `Y2 = [X, Y, theta, eta1, eta2]`.

    This output removes only the dynamic-extension state `xi`, while retaining
    the reduced pseudo-velocity coordinates.
    """
    del config
    state = _state(x)
    return np.array([state.X, state.Y, state.theta, state.eta1, state.eta2], dtype=float)


def output_y3_pose(
    x: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the pose-only output `Y3 = [X, Y, theta]`."""
    del config
    return _state(x).pose


def output_z_lookahead(
    x: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the Caracciolo look-ahead output `Z = [z1, z2]`.

    Unlike `Y1/Y2/Y3`, this is not a simple state selector: it is the
    geometric output associated with the point located at distance `d0` ahead
    of the chassis center, which is the key output used by the Caracciolo
    feedback-linearization construction.
    """
    cfg = load_config() if config is None else config
    return lookahead_output(_state(x), cfg)


def caracciolo_output_names(name: str) -> tuple[str, ...]:
    """Return the component labels associated with one named output set."""
    key = str(name).strip().upper()
    if key not in OUTPUT_NAMES:
        raise KeyError(f"Unknown Caracciolo output set: {name}")
    return OUTPUT_NAMES[key]


def caracciolo_supported_output_sets() -> tuple[str, ...]:
    """Return the supported Caracciolo output-set identifiers."""
    return tuple(OUTPUT_NAMES.keys())


def caracciolo_output_map(name: str):
    """Return the callable output map associated with one named output set."""
    key = str(name).strip().upper()
    if key == "Y1":
        return output_y1_full_state
    if key == "Y2":
        return output_y2_pose_pseudovelocity
    if key == "Y3":
        return output_y3_pose
    if key == "Z":
        return output_z_lookahead
    raise KeyError(f"Unknown Caracciolo output set: {name}")
