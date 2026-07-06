# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Canonical operating points for the structural analyses of the Caracciolo model.

The state convention used here is the extended six-dimensional state adopted by
the structural-analysis package:

    x = [X, Y, theta, eta1, eta2, xi]

where:
- ``X, Y`` are the Cartesian coordinates of the chassis reference point;
- ``theta`` is the chassis yaw angle;
- ``eta1`` is the longitudinal pseudovelocity used by the reduced model;
- ``eta2`` is the lateral/look-ahead pseudovelocity term linked to yaw motion;
- ``xi`` is the dynamic-extension state used by the feedback-linearized plant.

These helpers do not solve trim equations numerically. They provide a small set
of representative states used consistently across accessibility,
observability, controllability and Gramian-based studies.
"""

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config


def rest_state(
    *,
    x: float = 0.0,
    y: float = 0.0,
    theta: float = 0.0,
) -> np.ndarray:
    """Return the zero-motion operating point.

    This is the natural baseline equilibrium candidate:
    - position and heading are arbitrary;
    - pseudovelocities are zero;
    - the dynamic-extension state ``xi`` is zero.
    """
    return np.array([x, y, theta, 0.0, 0.0, 0.0], dtype=float)


def straight_cruise_state(
    eta1: float = 0.8,
    *,
    x: float = 0.0,
    y: float = 0.0,
    theta: float = 0.0,
) -> np.ndarray:
    """Return a constant-speed straight-motion operating point.

    Here:
    - ``eta1 > 0`` represents forward motion;
    - ``eta2 = 0`` means no yaw-induced look-ahead lateral component;
    - ``xi = 0`` keeps the dynamic-extension channel neutral.
    """
    return np.array([x, y, theta, eta1, 0.0, 0.0], dtype=float)


def turn_cruise_state(
    eta1: float = 0.8,
    omega_z: float = 0.4,
    *,
    x: float = 0.0,
    y: float = 0.0,
    theta: float = 0.0,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return a steady turning-motion operating point.

    The reduced Caracciolo coordinates satisfy ``eta2 = -d0 * omega_z``. This
    maps a desired yaw rate ``omega_z`` into the second pseudovelocity used by
    the look-ahead/output-space formulation.
    """
    cfg = load_config() if config is None else config
    eta2 = -cfg.physical.d0 * float(omega_z)
    return np.array([x, y, theta, eta1, eta2, 0.0], dtype=float)


def near_singularity_state(
    *,
    eta1_scale: float = 1.05,
    x: float = 0.0,
    y: float = 0.0,
    theta: float = 0.0,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return an operating point just above the FL singularity threshold.

    In the Caracciolo feedback-linearization branch the decoupling matrix loses
    regularity as ``eta1 -> 0``. This helper places the state slightly above the
    configured lower bound ``eta1_min`` so structural reports can inspect the
    system close to that critical region without crossing into the singular
    surface.
    """
    cfg = load_config() if config is None else config
    eta1 = float(max(eta1_scale * cfg.fl.eta1_min, 1.0e-6))
    return np.array([x, y, theta, eta1, 0.0, 0.0], dtype=float)


def zero_input() -> np.ndarray:
    """Return the nominal zero input ``u = [0, 0]`` used in local analyses."""
    return np.zeros(2, dtype=float)


def caracciolo_operating_points(
    *,
    config: CaraccioloConfig | None = None,
) -> dict[str, np.ndarray]:
    """Collect the canonical Caracciolo operating points.

    The returned dictionary is intentionally small and pedagogical:
    - ``rest`` probes the stationary configuration;
    - ``straight_cruise`` probes regular forward motion;
    - ``turn_cruise`` probes motion with nonzero yaw rate;
    - ``near_singularity`` probes the neighborhood of the FL singular surface.
    """
    cfg = load_config() if config is None else config
    return {
        "rest": rest_state(),
        "straight_cruise": straight_cruise_state(),
        "turn_cruise": turn_cruise_state(config=cfg),
        "near_singularity": near_singularity_state(config=cfg),
    }
