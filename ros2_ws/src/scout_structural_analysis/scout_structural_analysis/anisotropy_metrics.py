# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Compact SVD-based anisotropy metrics for structural-analysis matrices.

The helpers in this file are used to summarize how "well-shaped" a matrix is
from a geometric/numerical viewpoint. Typical examples are controllability,
observability, regressors or Jacobians:

- a large smallest singular value suggests no direction is nearly lost;
- a large condition number suggests strong anisotropy / poor conditioning;
- a small isotropy index suggests the matrix stretches some directions much
  more than others.
"""

import numpy as np

from scout_structural_analysis.numerical_tools import RankToleranceConfig, svd_rank


def matrix_metrics(
    matrix: np.ndarray,
    *,
    normalization: str = "none",
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, float]:
    """Return a small dictionary of SVD-based conditioning metrics.

    Parameters
    ----------
    matrix:
        The matrix whose geometry/conditioning should be summarized.
    normalization:
        Passed through to ``svd_rank`` so reports can compare raw and normalized
        singular spectra under the same API.
    rank_cfg:
        Optional numerical tolerances for the effective-rank decision.

    Returns
    -------
    dict[str, float]
        A compact summary containing:
        - ``sigma_min``: smallest singular value;
        - ``sigma_max``: largest singular value;
        - ``condition_number``: ``sigma_max / sigma_min`` when finite;
        - ``isotropy_index``: ``sigma_min / sigma_max`` in ``[0, 1]``;
        - ``effective_rank``: numerical rank under the chosen tolerance;
        - ``rank_tolerance``: threshold used by the rank test.
    """
    rank_info = svd_rank(matrix, normalization=normalization, rank_cfg=rank_cfg)
    singular_values = np.asarray(rank_info["singular_values"], dtype=float)
    sigma_min = float(np.min(singular_values)) if singular_values.size else 0.0
    sigma_max = float(np.max(singular_values)) if singular_values.size else 0.0
    return {
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "condition_number": float(sigma_max / sigma_min) if sigma_min > 0.0 else float("inf"),
        "isotropy_index": float(sigma_min / sigma_max) if sigma_max > 0.0 else 0.0,
        "effective_rank": int(rank_info["rank"]),
        "rank_tolerance": float(rank_info["tolerance"]),
        "normalization": normalization,
    }
