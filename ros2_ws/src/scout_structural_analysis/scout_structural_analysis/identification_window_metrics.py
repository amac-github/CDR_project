# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Window-level excitation metrics for identification regressors.

The functions in this file summarize how informative a stacked regression matrix
``Phi`` is, both globally and over cumulative/sliding windows. The same helper
API is reused by PC1 and PC2 identification studies.
"""

from collections.abc import Sequence

import numpy as np

from scout_structural_analysis.numerical_tools import RankToleranceConfig, svd_rank


def _rank_cfg(rank_cfg: RankToleranceConfig | None) -> RankToleranceConfig:
    """Return explicit rank tolerances, defaulting when none are supplied."""
    return rank_cfg if rank_cfg is not None else RankToleranceConfig()


def excitation_metrics(
    phi: np.ndarray,
    *,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, float | int | list[float] | bool]:
    """Compute SVD/Gramian-based excitation metrics for a stacked regressor.

    The returned dictionary mixes two complementary views:
    - raw metrics on ``Phi`` itself;
    - column-normalized metrics, useful when columns have different scales.

    Important quantities include:
    - ``rank``: numerical rank of ``Phi``;
    - ``sigma_min``: smallest singular value of ``Phi``;
    - ``lambda_min``: smallest eigenvalue of ``Phi^T Phi``;
    - ``theta_ls_is_unique``: whether least squares is structurally unique.
    """
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 2:
        raise ValueError("phi must be a 2D array")

    cfg = _rank_cfg(rank_cfg)
    # Raw rank/conditioning on the regressor as it appears in the identification
    # problem.
    raw_rank_info = svd_rank(phi, normalization="none", rank_cfg=cfg)
    # Column-normalized view, useful to separate identifiability loss from mere
    # column scaling imbalance.
    normalized_rank_info = svd_rank(phi, normalization="columns", rank_cfg=cfg)

    singular_values = np.asarray(raw_rank_info["singular_values"], dtype=float)
    sigma_min = float(np.min(singular_values)) if singular_values.size else 0.0
    sigma_max = float(np.max(singular_values)) if singular_values.size else 0.0
    # The information/normal-equation Gramian measures excitation energy along
    # the parameter directions.
    gramian = phi.T @ phi if phi.size else np.zeros((phi.shape[1], phi.shape[1]), dtype=float)
    gramian_eigs = np.linalg.eigvalsh(gramian) if gramian.size else np.zeros(0, dtype=float)
    lambda_min = float(max(np.min(gramian_eigs), 0.0)) if gramian_eigs.size else 0.0

    normalized_singular_values = np.asarray(normalized_rank_info["singular_values"], dtype=float)
    normalized_sigma_min = float(np.min(normalized_singular_values)) if normalized_singular_values.size else 0.0
    normalized_sigma_max = float(np.max(normalized_singular_values)) if normalized_singular_values.size else 0.0
    normalized_phi = np.asarray(normalized_rank_info["normalized_matrix"], dtype=float)
    normalized_gramian = (
        normalized_phi.T @ normalized_phi
        if normalized_phi.size
        else np.zeros((phi.shape[1], phi.shape[1]), dtype=float)
    )
    normalized_gramian_eigs = np.linalg.eigvalsh(normalized_gramian) if normalized_gramian.size else np.zeros(0, dtype=float)
    normalized_lambda_min = (
        float(max(np.min(normalized_gramian_eigs), 0.0)) if normalized_gramian_eigs.size else 0.0
    )
    column_norms = np.linalg.norm(phi, axis=0) if phi.size else np.zeros(phi.shape[1], dtype=float)

    return {
        "rank": int(raw_rank_info["rank"]),
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "condition_number": float(sigma_max / sigma_min) if sigma_min > 0.0 else float("inf"),
        "lambda_min": lambda_min,
        "gramian_det": float(np.linalg.det(gramian)) if gramian.size else 0.0,
        "trace": float(np.trace(gramian)) if gramian.size else 0.0,
        "theta_ls_is_unique": bool(int(raw_rank_info["rank"]) >= phi.shape[1]),
        "rank_tolerance": float(raw_rank_info["tolerance"]),
        "singular_values": singular_values.tolist(),
        "normalized_rank": int(normalized_rank_info["rank"]),
        "normalized_sigma_min": normalized_sigma_min,
        "normalized_sigma_max": normalized_sigma_max,
        "normalized_condition_number": (
            float(normalized_sigma_max / normalized_sigma_min)
            if normalized_sigma_min > 0.0
            else float("inf")
        ),
        "normalized_lambda_min": normalized_lambda_min,
        "normalized_rank_tolerance": float(normalized_rank_info["tolerance"]),
        "normalized_singular_values": normalized_singular_values.tolist(),
        "column_norms": column_norms.tolist(),
    }


def sliding_window_slices(
    num_samples: int,
    *,
    window_kind: str,
    window_size_samples: int | None = None,
) -> list[tuple[int, int]]:
    """Return index slices for cumulative or sliding regression windows."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    kind = str(window_kind).strip().lower()
    if kind not in {"cumulative", "sliding"}:
        raise ValueError("window_kind must be 'cumulative' or 'sliding'")
    if kind == "cumulative":
        # Window k contains every row from the start up to sample k.
        return [(0, idx + 1) for idx in range(num_samples)]

    size = int(window_size_samples or 0)
    if size <= 0:
        raise ValueError("sliding windows require window_size_samples > 0")
    return [(max(0, idx + 1 - size), idx + 1) for idx in range(num_samples)]


def stack_window_rows(
    phi_rows: Sequence[np.ndarray],
    y_rows: Sequence[np.ndarray],
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack regressor/right-hand-side blocks over one window slice."""
    phi = np.vstack([np.asarray(item, dtype=float) for item in phi_rows[start:stop]])
    y = np.concatenate([np.asarray(item, dtype=float).reshape(-1) for item in y_rows[start:stop]])
    return phi, y
