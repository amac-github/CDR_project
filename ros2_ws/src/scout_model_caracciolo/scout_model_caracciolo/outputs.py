# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Output-space quantities for the Caracciolo formulation.

The Caracciolo branch does not regulate the chassis center directly. Instead it
works with a look-ahead point placed at distance `d0` along the heading
direction:

    z = [X + d0 cos(theta), Y + d0 sin(theta)]

This module provides the corresponding output, velocity, acceleration and jerk
relations used by the reference manager, controller law and FL decoupling.
"""

from __future__ import annotations

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.decoupling import beta_vector, decoupling_matrix
from scout_model_caracciolo.state import CaraccioloReducedState, CaraccioloState


def _state(state: CaraccioloState | np.ndarray) -> CaraccioloState:
    """Normalize an input into the full extended Caracciolo state."""
    return state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)


def _kinematic_state(state: CaraccioloReducedState | CaraccioloState | np.ndarray) -> CaraccioloReducedState:
    """Normalize an input into the reduced kinematic state view.

    Output position and output velocity only need pose plus pseudo-velocities,
    so both reduced and extended states are accepted here.
    """
    if isinstance(state, CaraccioloReducedState):
        return state
    if isinstance(state, CaraccioloState):
        return state.reduced
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] == 5:
        return CaraccioloReducedState.from_vector(arr)
    if arr.shape[0] == 6:
        return CaraccioloState.from_vector(arr).reduced
    raise ValueError("Caracciolo kinematic outputs expect a 5- or 6-element state vector")


def _d0(config: CaraccioloConfig | None) -> float:
    """Return the configured look-ahead distance `d0`.

    A `None` config means: load the package default configuration.
    """
    if config is None:
        return load_config().physical.d0
    return config.physical.d0


def lookahead_output(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the 2D output point used by the Caracciolo model.

    Geometrically this is the point obtained by moving from the chassis center
    by distance `d0` along the current heading `theta`.
    """
    state = _kinematic_state(state)
    d0 = _d0(config)
    return np.array(
        [
            state.X + d0 * np.cos(state.theta),
            state.Y + d0 * np.sin(state.theta),
        ],
        dtype=float,
    )


def lookahead_velocity(state: CaraccioloReducedState | CaraccioloState | np.ndarray) -> np.ndarray:
    """Return the first derivative of the look-ahead output.

    In this formulation the output velocity is aligned with heading and scaled
    by `eta1`, so:

    - `eta1` plays the role of forward speed of the output point;
    - `eta2` does not appear directly in `z_dot`, but influences higher
      derivatives through the turning dynamics.
    """
    state = _kinematic_state(state)
    return np.array(
        [
            np.cos(state.theta) * state.eta1,
            np.sin(state.theta) * state.eta1,
        ],
        dtype=float,
    )


def lookahead_acceleration(state: CaraccioloState | np.ndarray, config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the second derivative of the look-ahead output.

    The acceleration splits into:

    - a component driven by the dynamic-extension state `xi`;
    - a coupling term proportional to `(eta1 * eta2) / d0`, which captures the
      curvature-induced interaction between forward pseudo-speed and turning
      pseudo-velocity.

    This quantity requires the full extended state because `xi` is part of the
    FL-oriented model.
    """
    state = _state(state)
    d0 = _d0(config)
    # This is the characteristic Caracciolo coupling term that appears when the
    # look-ahead point acceleration is written in output coordinates.
    coupling = (state.eta1 * state.eta2) / d0
    return np.array(
        [
            np.cos(state.theta) * state.xi + np.sin(state.theta) * coupling,
            np.sin(state.theta) * state.xi - np.cos(state.theta) * coupling,
        ],
        dtype=float,
    )


def lookahead_jerk_terms(
    state: CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the affine jerk map terms `(alpha, beta)`.

    The output jerk is represented as:

        z''' = alpha(x) * v + beta(x)

    where `v` is the 2D virtual input used by the feedback-linearized
    controller.
    """
    state = _state(state)
    return decoupling_matrix(state, config), beta_vector(state, config)


def lookahead_jerk(
    state: CaraccioloState | np.ndarray,
    control: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Evaluate the output jerk generated by a given virtual input."""
    state = _state(state)
    v = np.asarray(control, dtype=float).reshape(-1)
    if v.shape[0] != 2:
        raise ValueError("control must contain exactly two elements")
    alpha, beta = lookahead_jerk_terms(state, config)
    # Apply the exact affine FL map from virtual input to output jerk.
    return alpha @ v + beta
