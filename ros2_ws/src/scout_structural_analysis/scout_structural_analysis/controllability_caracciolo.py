# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Controllability-oriented reading of the Caracciolo structural results.

This module does not introduce a new nonlinear controllability test from
scratch. Instead, it combines:

- nonlinear accessibility information from `accessibility_caracciolo.py`;
- linearized reachability information from the `(A, B)` pair;
- the equilibrium check needed to decide when a full linearized rank can be
  promoted to a local weak controllability claim.
"""

from dataclasses import asdict

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.plant import CaraccioloPlant
from scout_structural_analysis.accessibility_caracciolo import (
    linearized_reachability_caracciolo,
    local_accessibility_distribution_caracciolo,
)
from scout_structural_analysis.caracciolo_operating_points import caracciolo_operating_points, zero_input
from scout_structural_analysis.numerical_tools import (
    FiniteDifferenceConfig,
    RankToleranceConfig,
    orthonormal_basis_from_columns,
)


def _step_cfg_dict(step_cfg: FiniteDifferenceConfig | None) -> dict[str, float]:
    """Serialize finite-difference configuration for report metadata."""
    return asdict(step_cfg or FiniteDifferenceConfig())


def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize rank-tolerance configuration for report metadata."""
    return asdict(rank_cfg or RankToleranceConfig())


def linearized_controllable_decomposition_caracciolo(
    model: CaraccioloPlant,
    state: np.ndarray,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, object]:
    """Compute a controllable/uncontrollable decomposition of the linearized model.

    The function starts from the linearized reachability matrix and extracts:

    - a basis for the controllable subspace;
    - its dimension/rank;
    - a complementary basis for the uncontrollable directions.
    """
    reachability = linearized_reachability_caracciolo(model, state, step_cfg=step_cfg, rank_cfg=rank_cfg)
    controllability = np.asarray(reachability["matrix"], dtype=float)
    basis, basis_indices = orthonormal_basis_from_columns(controllability, rank_cfg=rank_cfg)
    rank = int(basis.shape[1])
    # The left singular vectors associated with zero/small singular values span
    # the orthogonal complement of the controllable column space.
    u, _, _ = np.linalg.svd(controllability, full_matrices=True)
    uncontrollable_basis = u[:, rank:] if rank < u.shape[1] else np.zeros((u.shape[0], 0), dtype=float)
    return {
        "A": reachability["A"],
        "B": reachability["B"],
        "controllability_matrix": controllability,
        "controllable_rank": rank,
        "uncontrollable_dimension": int(controllability.shape[0] - rank),
        "controllable_basis": basis,
        "controllable_basis_indices": basis_indices,
        "uncontrollable_basis": uncontrollable_basis,
        "metrics": reachability["metrics"],
        "raw_metrics": reachability["raw_metrics"],
    }


def caracciolo_operating_point_controllability_report(
    *,
    max_depth: int = 4,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Build a controllability-oriented report over canonical operating points.

    The key methodological distinction is:

    - nonlinear accessibility rank is reported everywhere;
    - linearized reachability rank is reported everywhere;
    - a local weak controllability verdict is only asserted automatically at
      zero-input equilibria.
    """
    cfg = load_config() if config is None else config
    model = CaraccioloPlant(cfg)
    report: dict[str, object] = {
        "__meta__": {
            "analysis_scope": "Caracciolo local controllability reading",
            "model_name": "caracciolo",
            "max_depth": int(max_depth),
            "include_input_brackets": bool(include_input_brackets),
            "finite_difference": _step_cfg_dict(step_cfg),
            "rank_tolerance": _rank_cfg_dict(rank_cfg),
            "note": "This report distinguishes nonlinear accessibility from linearized reachability and only claims local weak controllability automatically at zero-input equilibria with full linearized controllability rank.",
        }
    }
    for point_name, state in caracciolo_operating_points(config=cfg).items():
        accessibility = local_accessibility_distribution_caracciolo(
            model,
            state,
            max_depth=max_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
        )
        decomposition = linearized_controllable_decomposition_caracciolo(
            model,
            state,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
        )
        # Local weak controllability theorems based on the linearization apply
        # directly only at equilibrium points. Away from equilibrium, the file
        # records the ranks but does not automatically upgrade them to a full
        # controllability verdict.
        drift = np.asarray(model.derivative(state, zero_input()), dtype=float).reshape(-1)
        drift_norm = float(np.linalg.norm(drift))
        equilibrium = bool(drift_norm <= max((rank_cfg or RankToleranceConfig()).abs_tol, 1.0e-9))
        if equilibrium:
            lwc = bool(decomposition["controllable_rank"] == state.shape[0])
            verdict = "true" if lwc else "false"
            note = (
                "Zero-input equilibrium with full controllable linearization."
                if lwc
                else "Zero-input equilibrium, but the linearized controllability rank is deficient."
            )
        else:
            lwc = None
            verdict = "not_claimed_non_equilibrium"
            note = (
                "This operating point is not a zero-input equilibrium. The report records accessibility and reachability ranks, "
                "but does not upgrade them automatically to a local weak controllability claim."
            )
        report[point_name] = {
            "state": np.asarray(state, dtype=float),
            "strong_accessibility_rank": int(accessibility["strong_rank"]),
            "accessibility_rank": int(accessibility["accessibility_rank"]),
            "accessibility_metrics": accessibility["accessibility_metrics"],
            "linearized_reachability_rank": int(decomposition["controllable_rank"]),
            "linearized_reachability_metrics": decomposition["metrics"],
            "uncontrollable_dimension": int(decomposition["uncontrollable_dimension"]),
            "zero_input_drift_norm": drift_norm,
            "is_zero_input_equilibrium": equilibrium,
            "local_weak_controllability": lwc,
            "local_weak_controllability_verdict": verdict,
            "interpretation_note": note,
        }
    return report


__all__ = [
    "caracciolo_operating_point_controllability_report",
    "linearized_controllable_decomposition_caracciolo",
]
