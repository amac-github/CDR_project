# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Operational validity checks for the Caracciolo FL branch.

The exact feedback-linearized law is not considered usable everywhere in the
state space. This module collects the practical admissibility checks used by
the package to decide whether a given state/input pair stays inside a numerically
reasonable FL operating region.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.decoupling import decoupling_determinant, decoupling_matrix
from scout_model_caracciolo.state import CaraccioloState


@dataclass(frozen=True)
class CaraccioloValidityReport:
    """Structured result of the FL validity evaluation.

    The report separates the different failure modes so callers can distinguish:

    - geometric/structural singularity (`eta1_ok`, `determinant_ok`);
    - numerical conditioning (`condition_ok`);
    - command admissibility (`input_ok`).
    """

    valid: bool
    eta1_ok: bool
    determinant_ok: bool
    condition_ok: bool
    input_ok: bool
    eta1_abs: float
    determinant: float
    condition_number: float
    max_input_abs: float
    reasons: tuple[str, ...]


def evaluate_validity(
    state: CaraccioloState | np.ndarray,
    virtual_input: np.ndarray | None = None,
    config: CaraccioloConfig | None = None,
) -> CaraccioloValidityReport:
    """Evaluate whether the Caracciolo FL map is operationally valid.

    The returned `valid` flag is the conjunction of four checks:

    - `eta1_ok`: stay away from the `eta1 -> 0` singular regime;
    - `determinant_ok`: keep the decoupling matrix determinant away from zero;
    - `condition_ok`: reject matrices that are technically invertible but badly
      conditioned numerically;
    - `input_ok`: optionally verify that the virtual input remains within the
      configured admissibility bounds.
    """
    cfg = load_config() if config is None else config
    state = state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)
    alpha = decoupling_matrix(state, cfg)
    determinant = decoupling_determinant(state, cfg)
    eta1_abs = abs(state.eta1)
    # Condition number is used as a numerical health indicator for the exact FL
    # inversion, beyond the purely algebraic determinant check.
    condition_number = float(np.linalg.cond(alpha))
    max_input_abs = 0.0 if virtual_input is None else float(np.max(np.abs(np.asarray(virtual_input, dtype=float))))

    # The first two checks are closely related theoretically because
    # det(alpha) = -eta1 / d0, but both are kept explicit in the report so that
    # diagnostics can expose the structural reason for invalidity directly.
    eta1_ok = eta1_abs > cfg.fl.eta1_min
    determinant_ok = abs(determinant) > (cfg.fl.eta1_min / max(cfg.physical.d0, 1.0e-9))
    condition_ok = np.isfinite(condition_number) and condition_number <= cfg.fl.max_condition_number
    # If no virtual input is provided, validity is judged only from the state
    # and the decoupling properties of the FL map.
    input_ok = True if virtual_input is None else bool(
        np.all(np.abs(np.asarray(virtual_input, dtype=float)) <= np.asarray(cfg.fl.max_virtual_input, dtype=float) + 1.0e-12)
    )

    # `reasons` is intentionally machine-friendly: higher-level modules can log,
    # branch or summarize these tags without parsing free-form text.
    reasons: list[str] = []
    if not eta1_ok:
        reasons.append("eta1_too_small")
    if not determinant_ok:
        reasons.append("singular_decoupling")
    if not condition_ok:
        reasons.append("ill_conditioned_decoupling")
    if not input_ok:
        reasons.append("virtual_input_limit")

    return CaraccioloValidityReport(
        valid=eta1_ok and determinant_ok and condition_ok and input_ok,
        eta1_ok=eta1_ok,
        determinant_ok=determinant_ok,
        condition_ok=condition_ok,
        input_ok=input_ok,
        eta1_abs=float(eta1_abs),
        determinant=float(determinant),
        condition_number=condition_number,
        max_input_abs=max_input_abs,
        reasons=tuple(reasons),
    )
