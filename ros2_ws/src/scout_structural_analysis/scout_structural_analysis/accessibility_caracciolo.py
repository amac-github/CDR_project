# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Local accessibility analysis for the full Caracciolo plant.

This module studies the 6-state Caracciolo dynamic-extension model from two
complementary viewpoints:

- linearized reachability around an operating point, using the standard
  controllability/Krylov construction;
- nonlinear local accessibility, approximated numerically through Lie-word
  expansions of the drift and input vector fields.

Because the Caracciolo model has a singularity structure tied to `eta1`, the
accessibility results are reported together with decoupling-validity metrics so
the structural rank is interpreted in the right operating context.
"""

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.plant import CaraccioloPlant
from scout_model_caracciolo.validity import evaluate_validity
from scout_structural_analysis.accessibility_lie_words import LieWord, generate_lie_word_generations, generator_word
from scout_structural_analysis.anisotropy_metrics import matrix_metrics
from scout_structural_analysis.caracciolo_operating_points import (
    caracciolo_operating_points,
    zero_input,
)
from scout_structural_analysis.numerical_tools import (
    FiniteDifferenceConfig,
    RankToleranceConfig,
    column_basis_indices,
    extend_orthonormal_basis,
    finite_difference_jacobian_u,
    finite_difference_jacobian_x,
    orthonormal_basis_from_columns,
)


@dataclass
class AccessibilityRunCache:
    """Cache Lie-field values and Jacobians during one Caracciolo expansion run."""

    step_cfg: FiniteDifferenceConfig
    value_cache: dict[tuple[tuple, bytes], np.ndarray] = field(default_factory=dict)
    jacobian_cache: dict[tuple[tuple, bytes, float, float], np.ndarray] = field(default_factory=dict)


@dataclass
class AccessibilityExpansion:
    """Container for one precomputed Caracciolo Lie-word expansion at one state."""

    x: np.ndarray
    drift: LieWord
    generations: tuple[tuple[LieWord, ...], ...]
    requested_max_depth: int | None
    depth_limit: int
    using_depth_cap: bool
    terminated_by: str
    last_completed_depth: int
    state_dim: int
    cache: AccessibilityRunCache


VectorFieldFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class NumericalVectorField:
    """Small wrapper exposing one numerically evaluable vector field."""

    label: str
    depth: int
    evaluator: VectorFieldFn


def _state_key(x: np.ndarray) -> bytes:
    """Encode a state vector into a hashable byte key for caches."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=float).reshape(-1))
    return arr.tobytes()


def _state_dimension(model: CaraccioloPlant) -> int:
    """Return the state dimension of the full Caracciolo plant."""
    return int(model.default_state().as_vector().size)


def _input_dimension() -> int:
    """Return the number of admissible plant inputs in the Caracciolo model."""
    return 2


def _step_cfg_dict(step_cfg: FiniteDifferenceConfig | None) -> dict[str, float]:
    """Serialize finite-difference configuration for report metadata."""
    cfg = step_cfg or FiniteDifferenceConfig()
    return asdict(cfg)


def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize rank-tolerance configuration for report metadata."""
    cfg = rank_cfg or RankToleranceConfig()
    return asdict(cfg)


def _validity_summary(x: np.ndarray, config: CaraccioloConfig | None = None) -> dict[str, object]:
    """Summarize FL-validity indicators at the current operating point.

    Accessibility is a plant property, but for the Caracciolo model it is
    useful to interpret results together with the decoupling singularity
    metrics inherited from the feedback-linearization structure.
    """
    report = evaluate_validity(x, virtual_input=zero_input(), config=config)
    return {
        "valid": bool(report.valid),
        "eta1_abs": float(report.eta1_abs),
        "decoupling_determinant": float(report.determinant),
        "decoupling_condition_number": float(report.condition_number),
        "reasons": list(report.reasons),
    }


def _accessibility_metadata(
    *,
    max_depth: int | None,
    include_input_brackets: bool,
    step_cfg: FiniteDifferenceConfig | None,
    rank_cfg: RankToleranceConfig | None,
    depth_cap: int,
    analysis_scope: str,
) -> dict[str, object]:
    """Build the metadata block shared by Caracciolo accessibility reports."""
    is_truncated_baseline = max_depth is not None
    return {
        "analysis_scope": analysis_scope,
        "model_name": "caracciolo",
        "model_variant": "extended_dynamic_extension_6state",
        "max_depth": None if max_depth is None else int(max_depth),
        "include_input_brackets": bool(include_input_brackets),
        "depth_cap": int(depth_cap),
        "finite_difference": _step_cfg_dict(step_cfg),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "nonlinear_basis_selection": "orthonormal_column_basis",
        "linearized_rank_method": "orthonormal_krylov_column_space",
        "lie_word_basis": "hall_truncation" if include_input_brackets else "drift_chain_truncation",
        "max_depth_semantics": "For nonlinear accessibility, max_depth counts Lie-word order: order 1 contains the generators {f, g_i}, and depth_k aggregates all Lie words up to total order k.",
        "methodological_position": "full_plant_local_accessibility",
        "interpretation_note": "Interpret accessibility anisotropically across rest, straight_cruise, turn_cruise and near_singularity. Near-singularity behavior must be read together with decoupling validity metrics based on eta1.",
        "rank_closure_note": (
            "This report is a lower-bound snapshot at finite Lie depth; use the dedicated accessibility depth sweep to claim closure."
            if is_truncated_baseline
            else "This report expands depth until the configured depth cap; combine it with per-point termination flags to decide whether rank closure was reached."
        ),
    }


def caracciolo_drift_field(model: CaraccioloPlant) -> NumericalVectorField:
    """Return the numerical drift vector field `f(x)` of the Caracciolo plant."""
    drift_word = generator_word("f")
    return NumericalVectorField(
        label=drift_word.label,
        depth=max(drift_word.order - 1, 0),
        evaluator=lambda x, mdl=model, word=drift_word: _evaluate_word(mdl, word, x),
    )


def caracciolo_input_fields(model: CaraccioloPlant) -> list[NumericalVectorField]:
    """Return the numerical input vector fields `g1, g2` of the Caracciolo plant."""
    fields: list[NumericalVectorField] = []
    for idx in range(_input_dimension()):
        word = generator_word(f"g{idx + 1}")
        fields.append(
            NumericalVectorField(
                label=word.label,
                depth=max(word.order - 1, 0),
                evaluator=lambda x, mdl=model, lie_word=word: _evaluate_word(mdl, lie_word, x),
            )
        )
    return fields


def _input_generator_value(
    model: CaraccioloPlant,
    x: np.ndarray,
    symbol: str,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
) -> np.ndarray:
    """Evaluate one input generator `g_i` as the `i`-th column of `df/du`."""
    if not symbol.startswith("g"):
        raise ValueError(f"Unsupported input Lie generator: {symbol}")
    idx = int(symbol[1:]) - 1
    jac_u = finite_difference_jacobian_u(model.derivative, np.asarray(x, dtype=float).reshape(-1), zero_input(), step_cfg=step_cfg)
    return jac_u[:, idx]


def _evaluate_word(
    model: CaraccioloPlant,
    word: LieWord,
    x: np.ndarray,
    *,
    cache: AccessibilityRunCache | None = None,
) -> np.ndarray:
    """Evaluate a formal Lie word as an actual vector field at state `x`.

    Generator words correspond to:

    - the drift field `f(x)` at zero input;
    - the input vector fields `g_i(x)` recovered from the input Jacobian.

    Composite words are evaluated recursively through:

        [a, b](x) = Db(x) a(x) - Da(x) b(x)
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    step_cfg = cache.step_cfg if cache is not None else None
    if cache is None:
        if word.is_generator:
            if word.symbol == "f":
                return np.asarray(model.derivative(x, zero_input()), dtype=float)
            return _input_generator_value(model, x, word.symbol, step_cfg=step_cfg)
        left_val = _evaluate_word(model, word.left, x, cache=None)
        right_val = _evaluate_word(model, word.right, x, cache=None)
        left_jac = _word_jacobian(model, word.left, x, cache=None, step_cfg=step_cfg)
        right_jac = _word_jacobian(model, word.right, x, cache=None, step_cfg=step_cfg)
        return right_jac @ left_val - left_jac @ right_val

    key = (word.key, _state_key(x))
    if key in cache.value_cache:
        return cache.value_cache[key]

    if word.is_generator:
        if word.symbol == "f":
            value = np.asarray(model.derivative(x, zero_input()), dtype=float)
        else:
            value = _input_generator_value(model, x, word.symbol, step_cfg=cache.step_cfg)
    else:
        left_val = _evaluate_word(model, word.left, x, cache=cache)
        right_val = _evaluate_word(model, word.right, x, cache=cache)
        left_jac = _word_jacobian(model, word.left, x, cache=cache)
        right_jac = _word_jacobian(model, word.right, x, cache=cache)
        value = right_jac @ left_val - left_jac @ right_val

    cache.value_cache[key] = np.asarray(value, dtype=float)
    return cache.value_cache[key]


def _word_jacobian(
    model: CaraccioloPlant,
    word: LieWord,
    x: np.ndarray,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
    cache: AccessibilityRunCache | None = None,
) -> np.ndarray:
    """Approximate the state Jacobian of a Lie-word vector field."""
    x = np.asarray(x, dtype=float).reshape(-1)
    cfg = step_cfg or (cache.step_cfg if cache is not None else FiniteDifferenceConfig())

    if cache is not None:
        key = (word.key, _state_key(x), float(cfg.abs_eps), float(cfg.rel_eps))
        if key in cache.jacobian_cache:
            return cache.jacobian_cache[key]

    def lifted(x_eval: np.ndarray, _u_dummy: np.ndarray) -> np.ndarray:
        del _u_dummy
        return _evaluate_word(model, word, x_eval, cache=cache)

    # Reuse the generic finite-difference helper by packaging word evaluation
    # as a faux `f(x, u)` function with a dummy input.
    jac = finite_difference_jacobian_x(lifted, x, np.zeros(1, dtype=float), step_cfg=cfg)
    if cache is not None:
        cache.jacobian_cache[key] = jac
    return jac


def linearized_reachability_caracciolo(
    model: CaraccioloPlant,
    x: np.ndarray,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, object]:
    """Compute the linearized reachability rank at one operating point."""
    x = np.asarray(x, dtype=float).reshape(-1)
    u = zero_input()
    A = finite_difference_jacobian_x(model.derivative, x, u, step_cfg=step_cfg)
    B = finite_difference_jacobian_u(model.derivative, x, u, step_cfg=step_cfg)

    n = A.shape[0]
    blocks = [B]
    power = B.copy()
    for _ in range(1, n):
        # Build the usual controllability blocks [B, AB, A^2B, ...].
        power = A @ power
        blocks.append(power)
    controllability = np.hstack(blocks)
    basis, _ = orthonormal_basis_from_columns(B, rank_cfg=rank_cfg)
    frontier = basis.copy()
    krylov_steps = 0
    while frontier.shape[1] > 0 and basis.shape[1] < n and krylov_steps < n - 1:
        # Grow the reachable column space by one Krylov step and keep only the
        # genuinely new directions.
        candidates = A @ frontier
        expanded_basis, added = extend_orthonormal_basis(basis, candidates, rank_cfg=rank_cfg)
        if not added:
            break
        frontier = candidates[:, added]
        basis = expanded_basis
        krylov_steps += 1
    return {
        "A": A,
        "B": B,
        "matrix": controllability,
        "rank": int(basis.shape[1]),
        "metrics": matrix_metrics(controllability, normalization="columns", rank_cfg=rank_cfg),
        "raw_metrics": matrix_metrics(controllability, normalization="none", rank_cfg=rank_cfg),
        "rank_method": "orthonormal_krylov_column_space",
        "krylov_steps": int(krylov_steps),
    }


def expand_accessibility_fields_caracciolo(
    model: CaraccioloPlant,
    x: np.ndarray,
    *,
    max_depth: int | None = None,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    depth_cap: int = 4,
) -> AccessibilityExpansion:
    """Precompute Caracciolo Lie-word generations up to a chosen depth."""
    x = np.asarray(x, dtype=float).reshape(-1)
    using_depth_cap = max_depth is None
    depth_limit = depth_cap if using_depth_cap else int(max_depth)
    if depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")

    generations = generate_lie_word_generations(
        depth_limit,
        include_input_brackets=include_input_brackets,
        input_symbols=("g1", "g2"),
    )
    cache = AccessibilityRunCache(step_cfg=step_cfg or FiniteDifferenceConfig())

    return AccessibilityExpansion(
        x=x.copy(),
        drift=generator_word("f"),
        generations=generations,
        requested_max_depth=None if max_depth is None else int(max_depth),
        depth_limit=depth_limit,
        using_depth_cap=using_depth_cap,
        terminated_by="depth_cap" if using_depth_cap else "max_depth",
        last_completed_depth=depth_limit,
        state_dim=_state_dimension(model),
        cache=cache,
    )


def _ordered_words_up_to_depth(expansion: AccessibilityExpansion, target_depth: int) -> list[LieWord]:
    """Flatten all generated Lie words up to the requested depth."""
    available_depth = min(int(target_depth), len(expansion.generations))
    return [
        word
        for depth, generation in enumerate(expansion.generations, start=1)
        if depth <= available_depth
        for word in generation
    ]


def _snapshot_from_expansion(
    expansion: AccessibilityExpansion,
    *,
    target_depth: int,
    rank_cfg: RankToleranceConfig | None = None,
    model: CaraccioloPlant | None = None,
) -> dict[str, object]:
    """Build one Caracciolo accessibility snapshot from a reusable expansion.

    The function reports both:

    - the *strong* distribution, formed by non-drift Lie fields only;
    - the full accessibility distribution, obtained by adding the drift.
    """
    if model is None:
        raise ValueError("_snapshot_from_expansion requires a CaraccioloPlant instance")

    requested_depth = int(target_depth)
    available_depth = min(requested_depth, len(expansion.generations))
    ordered_words = _ordered_words_up_to_depth(expansion, available_depth)
    strong_words = [word for word in ordered_words if word.key != expansion.drift.key]

    if strong_words:
        # Columns of the strong matrix are the evaluated non-drift Lie fields.
        strong_columns = [_evaluate_word(model, word, expansion.x, cache=expansion.cache) for word in strong_words]
        strong_matrix = np.column_stack(strong_columns)
        strong_labels = [word.label for word in strong_words]
    else:
        strong_matrix = np.zeros((expansion.state_dim, 0), dtype=float)
        strong_labels = []

    strong_basis_indices = column_basis_indices(strong_matrix, rank_cfg=rank_cfg)
    strong_basis_labels = [strong_labels[idx] for idx in strong_basis_indices]
    strong_basis, _ = orthonormal_basis_from_columns(strong_matrix, rank_cfg=rank_cfg)

    # The full accessibility matrix prepends the drift direction to the strong
    # Lie-field stack.
    drift_vector = _evaluate_word(model, expansion.drift, expansion.x, cache=expansion.cache).reshape(-1, 1)
    full_matrix = np.column_stack((drift_vector, strong_matrix))
    full_labels = [expansion.drift.label, *strong_labels]
    full_basis_indices = column_basis_indices(full_matrix, rank_cfg=rank_cfg)
    full_basis_labels = [full_labels[idx] for idx in full_basis_indices]
    full_basis, _ = orthonormal_basis_from_columns(full_matrix, rank_cfg=rank_cfg)

    if strong_basis.shape[1] >= expansion.state_dim or full_basis.shape[1] >= expansion.state_dim:
        terminated_by = "state_dimension"
        effective_depth = available_depth
    elif requested_depth >= expansion.depth_limit and expansion.terminated_by in {"max_depth", "depth_cap"}:
        terminated_by = expansion.terminated_by
        effective_depth = expansion.last_completed_depth
    else:
        terminated_by = "depth_cap" if expansion.using_depth_cap else "max_depth"
        effective_depth = available_depth

    rank_is_lower_bound = terminated_by in {"depth_cap", "max_depth"}

    return {
        "strong_matrix": strong_matrix,
        "strong_labels": strong_labels,
        "strong_rank": int(strong_basis.shape[1]),
        "strong_metrics": matrix_metrics(strong_matrix, normalization="columns", rank_cfg=rank_cfg),
        "strong_raw_metrics": matrix_metrics(strong_matrix, normalization="none", rank_cfg=rank_cfg),
        "strong_basis_indices": strong_basis_indices,
        "strong_basis_labels": strong_basis_labels,
        "accessibility_matrix": full_matrix,
        "accessibility_labels": full_labels,
        "accessibility_rank": int(full_basis.shape[1]),
        "accessibility_metrics": matrix_metrics(full_matrix, normalization="columns", rank_cfg=rank_cfg),
        "accessibility_raw_metrics": matrix_metrics(full_matrix, normalization="none", rank_cfg=rank_cfg),
        "accessibility_basis_indices": full_basis_indices,
        "accessibility_basis_labels": full_basis_labels,
        "drift_vector": drift_vector[:, 0],
        "requested_max_depth": requested_depth,
        "effective_depth": int(effective_depth),
        "depth_limit": requested_depth,
        "terminated_by": terminated_by,
        "rank_is_lower_bound": bool(rank_is_lower_bound),
    }


def local_accessibility_distribution_caracciolo(
    model: CaraccioloPlant,
    x: np.ndarray,
    *,
    max_depth: int | None = None,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    depth_cap: int = 4,
) -> dict[str, object]:
    """Return one local nonlinear accessibility snapshot at state `x`."""
    expansion = expand_accessibility_fields_caracciolo(
        model,
        x,
        max_depth=max_depth,
        include_input_brackets=include_input_brackets,
        step_cfg=step_cfg,
        depth_cap=depth_cap,
    )
    return _snapshot_from_expansion(expansion, target_depth=expansion.depth_limit, rank_cfg=rank_cfg, model=model)


def caracciolo_operating_point_accessibility_report(
    *,
    max_depth: int | None = 2,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    depth_cap: int = 4,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Run the Caracciolo accessibility analysis over all canonical operating points.

    For each operating point the report compares:

    - nonlinear accessibility rank from Lie-word closure;
    - linearized reachability rank from the `(A, B)` pair;
    - decoupling-validity metrics tied to the `eta1` singularity structure.
    """
    cfg = load_config() if config is None else config
    model = CaraccioloPlant(cfg)
    report: dict[str, object] = {
        "__meta__": _accessibility_metadata(
            max_depth=max_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
            depth_cap=depth_cap,
            analysis_scope="Caracciolo full-plant local nonlinear accessibility with linearized reachability comparison",
        )
    }
    for name, x in caracciolo_operating_points(config=cfg).items():
        accessibility = local_accessibility_distribution_caracciolo(
            model,
            x,
            max_depth=max_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
            depth_cap=depth_cap,
        )
        reachability = linearized_reachability_caracciolo(model, x, step_cfg=step_cfg, rank_cfg=rank_cfg)
        report[name] = {
            "state": np.asarray(x, dtype=float),
            "validity": _validity_summary(x, config=cfg),
            "strong_rank": accessibility["strong_rank"],
            "strong_metrics": accessibility["strong_metrics"],
            "strong_raw_metrics": accessibility["strong_raw_metrics"],
            "strong_basis_labels": accessibility["strong_basis_labels"],
            "accessibility_rank": accessibility["accessibility_rank"],
            "accessibility_metrics": accessibility["accessibility_metrics"],
            "accessibility_raw_metrics": accessibility["accessibility_raw_metrics"],
            "accessibility_basis_labels": accessibility["accessibility_basis_labels"],
            "effective_depth": accessibility["effective_depth"],
            "depth_limit": accessibility["depth_limit"],
            "terminated_by": accessibility["terminated_by"],
            "rank_is_lower_bound": accessibility["rank_is_lower_bound"],
            "linearized_rank": reachability["rank"],
            "linearized_metrics": reachability["metrics"],
            "linearized_raw_metrics": reachability["raw_metrics"],
            "linearized_rank_method": reachability["rank_method"],
            "linearized_krylov_steps": reachability["krylov_steps"],
        }
    return report


def caracciolo_accessibility_depth_sweep_report(
    *,
    depths: tuple[int, ...] = (1, 2, 3, 4),
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    depth_cap: int = 4,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Track how Caracciolo accessibility rank evolves as Lie depth increases."""
    cfg = load_config() if config is None else config
    model = CaraccioloPlant(cfg)
    ordered_depths = tuple(int(depth) for depth in depths)
    max_requested_depth = max(ordered_depths)
    report: dict[str, object] = {
        "__meta__": {
            **_accessibility_metadata(
                max_depth=None,
                include_input_brackets=include_input_brackets,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
                depth_cap=depth_cap,
                analysis_scope="Caracciolo accessibility depth sweep",
            ),
            "depths": list(ordered_depths),
            "reuse_strategy": "single_expansion_per_operating_point",
        }
    }
    for point_name, x in caracciolo_operating_points(config=cfg).items():
        expansion = expand_accessibility_fields_caracciolo(
            model,
            x,
            max_depth=max_requested_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            depth_cap=depth_cap,
        )
        point_report: dict[str, object] = {
            "state": np.asarray(x, dtype=float),
            "validity": _validity_summary(x, config=cfg),
        }
        previous_rank: int | None = None
        monotone = True
        for depth in ordered_depths:
            # Reuse one precomputed expansion per operating point and only
            # change the visible Lie depth.
            result = _snapshot_from_expansion(expansion, target_depth=depth, rank_cfg=rank_cfg, model=model)
            if previous_rank is not None and int(result["accessibility_rank"]) < previous_rank:
                monotone = False
            previous_rank = int(result["accessibility_rank"])
            point_report[f"depth_{depth}"] = {
                "strong_rank": result["strong_rank"],
                "accessibility_rank": result["accessibility_rank"],
                "strong_metrics": result["strong_metrics"],
                "accessibility_metrics": result["accessibility_metrics"],
                "strong_basis_labels": result["strong_basis_labels"],
                "accessibility_basis_labels": result["accessibility_basis_labels"],
                "effective_depth": result["effective_depth"],
                "depth_limit": result["depth_limit"],
                "terminated_by": result["terminated_by"],
                "rank_is_lower_bound": result["rank_is_lower_bound"],
            }
        point_report["is_monotone_non_decreasing"] = bool(monotone)
        final_depth = ordered_depths[-1]
        final_entry = point_report[f"depth_{final_depth}"]
        point_report["closure_reached"] = bool(
            final_entry["terminated_by"] == "state_dimension" and not final_entry["rank_is_lower_bound"]
        )
        report[point_name] = point_report
    return report
