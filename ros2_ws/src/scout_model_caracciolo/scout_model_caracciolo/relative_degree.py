# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Relative-degree and normal-form helpers for the Caracciolo look-ahead output.

This module packages the structural FL facts used elsewhere in the Caracciolo
branch for the output set

    Z = [z1, z2]

associated with the look-ahead point. In particular it exposes:

- the stacked output chain coordinates;
- a numerical Jacobian/rank check for those coordinates;
- a report stating whether the exact FL chart has vector relative degree
  `[3, 3]`;
- the corresponding normal-form interpretation.

The implementation is intentionally diagnostic-oriented: it produces explicit
reports rather than only boolean answers.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.decoupling import decoupling_determinant, decoupling_matrix
from scout_model_caracciolo.outputs import (
    lookahead_acceleration,
    lookahead_output,
    lookahead_velocity,
)
from scout_model_caracciolo.state import CaraccioloState


LOOKAHEAD_CHAIN_LABELS = (
    "z1",
    "z1_dot",
    "z1_ddot",
    "z2",
    "z2_dot",
    "z2_ddot",
)


def _state(state: CaraccioloState | np.ndarray) -> CaraccioloState:
    """Normalize an input into the full Caracciolo state."""
    return state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)


def _config(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Return an explicit configuration, loading defaults if needed."""
    return load_config() if config is None else config


def _fd_abs_eps(step_cfg: object | None) -> float:
    """Absolute finite-difference step floor."""
    return float(getattr(step_cfg, "abs_eps", 1.0e-6))


def _fd_rel_eps(step_cfg: object | None) -> float:
    """Relative finite-difference step scaling."""
    return float(getattr(step_cfg, "rel_eps", 1.0e-5))


def _rank_abs_tol(rank_cfg: object | None) -> float:
    """Absolute singular-value tolerance used for numerical rank."""
    return float(getattr(rank_cfg, "abs_tol", 1.0e-9))


def _rank_rel_tol(rank_cfg: object | None) -> float:
    """Relative singular-value tolerance used for numerical rank."""
    return float(getattr(rank_cfg, "rel_tol", 1.0e-8))


def _scaled_step(value: float, step_cfg: object | None) -> float:
    """Choose a finite-difference step adapted to the local variable scale."""
    scale = max(abs(float(value)), 1.0)
    return float(max(_fd_abs_eps(step_cfg), _fd_rel_eps(step_cfg) * scale))


def _finite_difference_jacobian_x(fn, x: np.ndarray, *, step_cfg: object | None) -> np.ndarray:
    """Compute a centered finite-difference Jacobian with respect to state."""
    x = np.asarray(x, dtype=float).reshape(-1)
    f0 = np.asarray(fn(x), dtype=float).reshape(-1)
    jac = np.zeros((f0.size, x.size), dtype=float)
    for idx, value in enumerate(x):
        step = _scaled_step(value, step_cfg)
        plus = x.copy()
        minus = x.copy()
        plus[idx] += step
        minus[idx] -= step
        jac[:, idx] = (np.asarray(fn(plus), dtype=float) - np.asarray(fn(minus), dtype=float)) / (2.0 * step)
    return jac


def _matrix_rank(matrix: np.ndarray, *, rank_cfg: object | None) -> int:
    """Return a tolerance-aware numerical rank via SVD."""
    singular = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    sigma_max = float(np.max(singular)) if singular.size else 0.0
    tol = max(_rank_abs_tol(rank_cfg), _rank_rel_tol(rank_cfg) * sigma_max)
    return int(np.count_nonzero(singular > tol))


def lookahead_chain_coordinates(
    state: CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the stacked external coordinates of the Caracciolo FL chart.

    The order is:

    `[z1, z1_dot, z1_ddot, z2, z2_dot, z2_ddot]`

    so each scalar output contributes a chain of length three.
    """
    cfg = _config(config)
    car_state = _state(state)
    z = lookahead_output(car_state, cfg)
    z_dot = lookahead_velocity(car_state)
    z_ddot = lookahead_acceleration(car_state, cfg)
    return np.array(
        [
            z[0],
            z_dot[0],
            z_ddot[0],
            z[1],
            z_dot[1],
            z_ddot[1],
        ],
        dtype=float,
    )


def lookahead_chain_jacobian(
    state: CaraccioloState | np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    step_cfg: object | None = None,
) -> np.ndarray:
    """Return the Jacobian of the stacked output chain with respect to state.

    If this Jacobian has full rank 6, the chain coordinates are locally valid
    as external coordinates of the Caracciolo normal form.
    """
    cfg = _config(config)
    x = _state(state).as_vector()

    def lifted(x_eval: np.ndarray) -> np.ndarray:
        return lookahead_chain_coordinates(x_eval, config=cfg)

    return _finite_difference_jacobian_x(lifted, x, step_cfg=step_cfg)


def lookahead_relative_degree_report(
    state: CaraccioloState | np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    step_cfg: object | None = None,
    rank_cfg: object | None = None,
) -> dict[str, object]:
    """Return a structural relative-degree report for the look-ahead output.

    The intended interpretation is:

    - away from the singular surface `eta1 = 0`, the output has vector relative
      degree `[3, 3]`;
    - since the state dimension is 6, the total relative degree is also 6;
    - therefore no internal coordinates remain and the valid chart is
      input-state linearizable.
    """
    cfg = _config(config)
    car_state = _state(state)
    x = car_state.as_vector()
    alpha = decoupling_matrix(car_state, cfg)
    determinant = decoupling_determinant(car_state, cfg)
    chain_jac = lookahead_chain_jacobian(car_state, config=cfg, step_cfg=step_cfg)
    chain_rank = int(_matrix_rank(chain_jac, rank_cfg=rank_cfg))
    eta1_abs = float(abs(car_state.eta1))
    # The determinant check is the structural gate: when it vanishes, the exact
    # FL decoupling matrix loses rank and the relative-degree argument is no
    # longer valid at that operating point.
    decoupling_defined = bool(abs(determinant) > max(1.0e-12, 10.0 * _rank_abs_tol(rank_cfg)))
    relative_degree = [3, 3] if decoupling_defined else [None, None]
    total_relative_degree = sum(item for item in relative_degree if item is not None)
    # Full relative degree requires both the analytical decoupling condition and
    # a full-rank chain-coordinate Jacobian.
    full_relative_degree = bool(decoupling_defined and total_relative_degree == x.size and chain_rank == x.size)
    zero_dynamics_dimension = int(x.size - total_relative_degree) if decoupling_defined else None

    return {
        "state": x,
        "output_set": "Z",
        "output_labels": ["z1", "z2"],
        "relative_degree_vector": relative_degree,
        "relative_degree_defined": decoupling_defined,
        "total_relative_degree": int(total_relative_degree),
        "state_dimension": int(x.size),
        "zero_dynamics_dimension": zero_dynamics_dimension,
        "input_state_linearizable": bool(full_relative_degree),
        "decoupling_matrix": alpha,
        "decoupling_determinant": float(determinant),
        "eta1_abs": eta1_abs,
        "eta1_min": float(cfg.fl.eta1_min),
        "chain_coordinates": lookahead_chain_coordinates(car_state, config=cfg),
        "chain_labels": list(LOOKAHEAD_CHAIN_LABELS),
        "chain_jacobian": chain_jac,
        "chain_coordinate_rank": chain_rank,
        "full_relative_degree_note": (
            "The Caracciolo look-ahead output has vector relative degree [3, 3] away from the singular surface eta1 = 0."
            if decoupling_defined
            else "At eta1 = 0 the decoupling matrix loses rank, so the FL relative-degree argument is not valid."
        ),
    }


def lookahead_normal_form_report(
    state: CaraccioloState | np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    step_cfg: object | None = None,
    rank_cfg: object | None = None,
) -> dict[str, object]:
    """Return the normal-form interpretation associated with the report above.

    In the valid Caracciolo FL chart, the external coordinates are exactly the
    two output chains and the internal-coordinate block is empty.
    """
    report = lookahead_relative_degree_report(state, config=config, step_cfg=step_cfg, rank_cfg=rank_cfg)
    return {
        "state": report["state"],
        "external_labels": list(LOOKAHEAD_CHAIN_LABELS),
        "external_coordinates": np.asarray(report["chain_coordinates"], dtype=float),
        "external_coordinate_rank": int(report["chain_coordinate_rank"]),
        # For the regular chart there are no leftover internal coordinates
        # because total relative degree equals state dimension.
        "internal_labels": [],
        "internal_coordinates": np.zeros(0, dtype=float),
        "internal_dimension": int(report["zero_dynamics_dimension"] or 0),
        "input_state_linearizable": bool(report["input_state_linearizable"]),
        "note": (
            "For the valid Caracciolo FL chart, the normal-form coordinates are exactly the two output chains and no internal coordinates remain."
            if report["relative_degree_defined"]
            else "The normal-form chart collapses at eta1 = 0 because the decoupling matrix is singular."
        ),
    }


__all__ = [
    "LOOKAHEAD_CHAIN_LABELS",
    "lookahead_chain_coordinates",
    "lookahead_chain_jacobian",
    "lookahead_normal_form_report",
    "lookahead_relative_degree_report",
]
