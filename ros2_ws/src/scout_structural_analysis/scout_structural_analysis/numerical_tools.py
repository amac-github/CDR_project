# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Numerical linear-algebra helpers for structural-analysis workflows.

The structural-analysis package mixes symbolic formulas with local numerical
checks. This module collects the small utilities repeatedly needed for that
second layer:

- finite-difference Jacobians with scale-aware perturbations;
- matrix normalization before rank tests;
- SVD-based rank estimation with configurable tolerances;
- extraction of independent column/row subsets via orthonormal-basis growth.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FiniteDifferenceConfig:
    """Configuration for scale-aware finite-difference perturbations."""

    abs_eps: float = 1.0e-6
    rel_eps: float = 1.0e-5


@dataclass(frozen=True)
class RankToleranceConfig:
    """Configuration for absolute/relative numerical rank tolerances."""

    abs_tol: float = 1.0e-9
    rel_tol: float = 1.0e-8


def scaled_step(value: float, abs_eps: float = 1.0e-6, rel_eps: float = 1.0e-5) -> float:
    """Return a perturbation step scaled to the magnitude of `value`.

    This avoids using the same absolute perturbation for both tiny and large
    state/input coordinates.
    """
    scale = max(abs(float(value)), 1.0)
    return float(max(abs_eps, rel_eps * scale))


def _central_difference_column(
    fn,
    base: np.ndarray,
    index: int,
    step: float,
) -> np.ndarray:
    """Return one Jacobian column via centered finite differences."""

    plus = base.copy()
    minus = base.copy()
    plus[index] += step
    minus[index] -= step
    return (np.asarray(fn(plus), dtype=float) - np.asarray(fn(minus), dtype=float)) / (2.0 * step)


def finite_difference_jacobian_x(
    f,
    x: np.ndarray,
    u: np.ndarray,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
) -> np.ndarray:
    """Approximate `df/dx` with centered finite differences.

    The function `f` is assumed to follow the control-oriented signature
    `f(x, u)`, where `x` is the state and `u` is the input.
    """

    cfg = step_cfg or FiniteDifferenceConfig()
    x = np.asarray(x, dtype=float).reshape(-1)
    f0 = np.asarray(f(x, u), dtype=float).reshape(-1)
    jac = np.zeros((f0.size, x.size), dtype=float)
    for idx, value in enumerate(x):
        step = scaled_step(value, cfg.abs_eps, cfg.rel_eps)
        jac[:, idx] = _central_difference_column(lambda x_eval: f(x_eval, u), x, idx, step)
    return jac


def finite_difference_jacobian_u(
    f,
    x: np.ndarray,
    u: np.ndarray,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
) -> np.ndarray:
    """Approximate `df/du` with centered finite differences."""

    cfg = step_cfg or FiniteDifferenceConfig()
    u = np.asarray(u, dtype=float).reshape(-1)
    f0 = np.asarray(f(x, u), dtype=float).reshape(-1)
    jac = np.zeros((f0.size, u.size), dtype=float)
    for idx, value in enumerate(u):
        step = scaled_step(value, cfg.abs_eps, cfg.rel_eps)
        jac[:, idx] = _central_difference_column(lambda u_eval: f(x, u_eval), u, idx, step)
    return jac


def check_jacobian_finite(jacobian: np.ndarray) -> bool:
    """Return `True` if every Jacobian entry is finite."""

    return bool(np.all(np.isfinite(np.asarray(jacobian, dtype=float))))


def normalize_matrix(matrix: np.ndarray, *, mode: str = "none") -> np.ndarray:
    """Normalize a matrix by rows or columns before rank/conditioning checks.

    `mode="none"` preserves the raw scaling.
    `mode="columns"` normalizes each column independently.
    `mode="rows"` normalizes each row independently.
    """

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("normalize_matrix expects a 2D array")
    if mode == "none":
        return matrix.copy()
    normalized = matrix.copy()
    if mode == "columns":
        norms = np.linalg.norm(normalized, axis=0, keepdims=True)
        norms[norms == 0.0] = 1.0
        return normalized / norms
    if mode == "rows":
        norms = np.linalg.norm(normalized, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return normalized / norms
    raise ValueError(f"Unsupported normalization mode: {mode}")


def svd_rank(
    matrix: np.ndarray,
    *,
    normalization: str = "none",
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, object]:
    """Estimate numerical rank from singular values.

    The tolerance is chosen as `max(abs_tol, rel_tol * sigma_max)`, so the
    decision scales with the largest singular value of the normalized matrix.
    """

    cfg = rank_cfg or RankToleranceConfig()
    normalized = normalize_matrix(matrix, mode=normalization)
    singular_values = np.linalg.svd(normalized, compute_uv=False)
    sigma_max = float(np.max(singular_values)) if singular_values.size else 0.0
    tol = max(cfg.abs_tol, cfg.rel_tol * sigma_max)
    rank = int(np.count_nonzero(singular_values > tol))
    return {
        "rank": rank,
        "tolerance": float(tol),
        "singular_values": singular_values,
        "normalized_matrix": normalized,
    }


def _basis_acceptance_threshold(
    candidate_norm: float,
    cfg: RankToleranceConfig,
) -> float:
    """Return the residual threshold used to accept a new basis vector."""

    return max(cfg.abs_tol, cfg.rel_tol * max(candidate_norm, 1.0))


def extend_orthonormal_basis(
    basis: np.ndarray,
    candidates: np.ndarray,
    *,
    rank_cfg: RankToleranceConfig | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Extend an orthonormal basis with independent candidate columns.

    The function scans the candidate columns left-to-right, removes their
    projection on the current basis and keeps only those whose residual is
    still numerically significant.
    """

    cfg = rank_cfg or RankToleranceConfig()
    basis = np.asarray(basis, dtype=float)
    candidates = np.asarray(candidates, dtype=float)

    if basis.ndim != 2 or candidates.ndim != 2:
        raise ValueError("extend_orthonormal_basis expects 2D arrays")
    if basis.shape[0] != candidates.shape[0]:
        raise ValueError("basis and candidates must share the same row dimension")

    q = basis.copy()
    added_indices: list[int] = []
    new_vectors: list[np.ndarray] = []

    for idx in range(candidates.shape[1]):
        # Start from the raw candidate column and remove the part already
        # explained by the current basis.
        residual = candidates[:, idx].astype(float, copy=True)
        candidate_norm = float(np.linalg.norm(residual))
        if candidate_norm == 0.0:
            continue
        if q.shape[1] > 0:
            residual = residual - q @ (q.T @ residual)
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm <= _basis_acceptance_threshold(candidate_norm, cfg):
            continue
        residual = residual / residual_norm
        if q.shape[1] > 0:
            # A second orthogonalization pass improves numerical robustness
            # when columns are nearly dependent.
            residual = residual - q @ (q.T @ residual)
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm <= cfg.abs_tol:
                continue
            residual = residual / residual_norm
        new_vectors.append(residual)
        added_indices.append(idx)
        q = np.column_stack((q, residual)) if q.size else residual.reshape(-1, 1)

    if new_vectors:
        return q, added_indices
    return basis.copy(), []


def orthonormal_basis_from_columns(
    matrix: np.ndarray,
    *,
    rank_cfg: RankToleranceConfig | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Build an orthonormal basis from the independent columns of `matrix`."""

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("orthonormal_basis_from_columns expects a 2D array")
    empty = np.zeros((matrix.shape[0], 0), dtype=float)
    return extend_orthonormal_basis(empty, matrix, rank_cfg=rank_cfg)


def column_basis_indices(
    matrix: np.ndarray,
    *,
    rank_cfg: RankToleranceConfig | None = None,
) -> list[int]:
    """Return the indices of a numerically independent column subset."""

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("column_basis_indices expects a 2D array")
    _, indices = orthonormal_basis_from_columns(matrix, rank_cfg=rank_cfg)
    return indices


def row_basis_indices(
    matrix: np.ndarray,
    *,
    rank_cfg: RankToleranceConfig | None = None,
) -> list[int]:
    """Return the indices of a numerically independent row subset."""

    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("row_basis_indices expects a 2D array")
    return column_basis_indices(matrix.T, rank_cfg=rank_cfg)
