# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Feedback-linearization decoupling relations for the Caracciolo model.

This module provides the affine map between the virtual input `v` and the jerk
of the look-ahead output:

    z''' = alpha(x) v + beta(x)

The central object is therefore the decoupling matrix `alpha(x)`. Its
invertibility determines whether the exact FL control law can be applied.
"""

from __future__ import annotations

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.state import CaraccioloState


def _state(state: CaraccioloState | np.ndarray) -> CaraccioloState:
    """Normalize an input into the full Caracciolo state."""
    return state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)


def _config(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Return an explicit configuration, loading the default if needed."""
    return load_config() if config is None else config


def decoupling_matrix(state: CaraccioloState | np.ndarray, config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the Caracciolo decoupling matrix `alpha(x)`.

    This is the matrix that maps the virtual input `v = [v1, v2]` into the
    output jerk channels once the drift term `beta(x)` is separated out.

    A key structural fact of the model is that the second column scales with
    `eta1 / d0`, which is why small `eta1` pushes the FL map toward
    singularity.
    """
    state = _state(state)
    cfg = _config(config)
    d0 = cfg.physical.d0
    eta1 = state.eta1
    theta = state.theta
    return np.array(
        [
            [np.cos(theta), (eta1 / d0) * np.sin(theta)],
            [np.sin(theta), -(eta1 / d0) * np.cos(theta)],
        ],
        dtype=float,
    )


def beta_vector(state: CaraccioloState | np.ndarray, config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the drift/nonlinear term `beta(x)` of the jerk map.

    `beta(x)` collects the state-only contributions that remain in `z'''` even
    when the virtual input is zero. In practice these terms come from the
    nonlinear coupling between:

    - heading;
    - pseudo-speeds `eta1`, `eta2`;
    - dynamic-extension state `xi`;
    - look-ahead distance `d0`.
    """
    state = _state(state)
    cfg = _config(config)
    d0 = cfg.physical.d0
    theta = state.theta
    eta1 = state.eta1
    eta2 = state.eta2
    xi = state.xi
    return np.array(
        [
            (2.0 / d0) * xi * eta2 * np.sin(theta) - (eta1 * eta2 * eta2 / (d0 * d0)) * np.cos(theta),
            -(2.0 / d0) * xi * eta2 * np.cos(theta) - (eta1 * eta2 * eta2 / (d0 * d0)) * np.sin(theta),
        ],
        dtype=float,
    )


def decoupling_determinant(state: CaraccioloState | np.ndarray, config: CaraccioloConfig | None = None) -> float:
    """Return `det(alpha(x))`.

    For this model:

        det(alpha) = -eta1 / d0

    so the exact FL inversion loses rank when `eta1 -> 0`.
    """
    state = _state(state)
    cfg = _config(config)
    return float(-state.eta1 / cfg.physical.d0)


def solve_dynamic_feedback(
    state: CaraccioloState | np.ndarray,
    jerk_reference: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Solve the exact FL inversion using linear algebra.

    Given a desired jerk reference `r`, the law solves:

        alpha(x) v = r - beta(x)

    for the virtual input `v`.
    """
    state = _state(state)
    cfg = _config(config)
    # Near eta1 = 0 the decoupling matrix becomes singular in the Caracciolo
    # formulation, so the exact inversion is intentionally rejected.
    if abs(state.eta1) < cfg.fl.eta1_min:
        raise ValueError("decoupling matrix is singular or too close to singular because eta1 is too small")

    alpha = decoupling_matrix(state, cfg)
    beta = beta_vector(state, cfg)
    r = np.asarray(jerk_reference, dtype=float).reshape(-1)
    if r.shape[0] != 2:
        raise ValueError("jerk_reference must contain exactly two elements")
    return np.linalg.solve(alpha, r - beta)


def explicit_dynamic_feedback(
    state: CaraccioloState | np.ndarray,
    jerk_reference: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the closed-form FL inversion formula.

    This function implements the analytic inverse of the 2x2 decoupling map.
    It should match `solve_dynamic_feedback()` whenever the model is inside the
    valid FL operating region.
    """
    state = _state(state)
    cfg = _config(config)
    if abs(state.eta1) < cfg.fl.eta1_min:
        raise ValueError("dynamic feedback is singular because eta1 is too small")

    d0 = cfg.physical.d0
    r = np.asarray(jerk_reference, dtype=float).reshape(-1)
    if r.shape[0] != 2:
        raise ValueError("jerk_reference must contain exactly two elements")

    r1 = float(r[0])
    r2 = float(r[1])
    theta = state.theta
    eta1 = state.eta1
    eta2 = state.eta2
    xi = state.xi

    # `v1` is the channel aligned with the body heading after compensating the
    # nonlinear curvature term.
    v1 = np.cos(theta) * r1 + np.sin(theta) * r2 + (eta1 * eta2 * eta2) / (d0 * d0)
    # `v2` is the channel that inverts the lateral/yaw coupling and therefore
    # explicitly divides by eta1.
    v2 = (d0 / eta1) * (np.sin(theta) * r1 - np.cos(theta) * r2) - (2.0 * xi * eta2) / eta1
    return np.array([v1, v2], dtype=float)
