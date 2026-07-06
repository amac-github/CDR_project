# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Local accessibility analysis for the reduced Trojnacki wheel-drive model.

This module studies the Trojnacki wheel-drive subsystem from two complementary
points of view:

- linearized reachability around an operating point, using the usual
  controllability/Krylov construction;
- nonlinear local accessibility, approximated numerically through Lie-word
  expansions of the drift and input vector fields.

The model considered here is the reduced electrical wheel-drive variant with
two state coordinates and two input directions. The code therefore focuses on
showing *how* accessibility closes, rather than assuming closure a priori.
"""

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from scout_structural_analysis.accessibility_lie_words import (
    LieWord,
    generate_lie_word_generations,
    generator_word,
)
from scout_structural_analysis.anisotropy_metrics import matrix_metrics
from scout_structural_analysis.numerical_tools import (
    FiniteDifferenceConfig,
    RankToleranceConfig,
    column_basis_indices,
    extend_orthonormal_basis,
    finite_difference_jacobian_u,
    finite_difference_jacobian_x,
    orthonormal_basis_from_columns,
)
from scout_structural_analysis.trojnacki_operating_points import trojnacki_wheel_drive_operating_points
from scout_structural_analysis.trojnacki_wheel_drive_model import TrojnackiWheelDriveModel


@dataclass
class AccessibilityRunCache:
    """Cache finite-difference Lie-field evaluations during one expansion run.

    Accessibility snapshots repeatedly reuse the same Lie words at the same
    state. Caching avoids recomputing both vector-field values and their
    Jacobians every time a report asks for a deeper prefix of the same
    expansion.
    """

    step_cfg: FiniteDifferenceConfig
    value_cache: dict[tuple[tuple, bytes], np.ndarray] = field(default_factory=dict)
    jacobian_cache: dict[tuple[tuple, bytes, float, float], np.ndarray] = field(default_factory=dict)


@dataclass
class AccessibilityExpansion:
    """Container for one precomputed Trojnacki Lie-word expansion at one state."""

    x: np.ndarray
    drift: LieWord
    generations: tuple[tuple[LieWord, ...], ...]
    requested_max_depth: int | None
    depth_limit: int
    using_depth_cap: bool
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


def _zero_input(model) -> np.ndarray:
    """Return the zero-input vector used to isolate drift/input fields."""
    return np.zeros(int(model.input_dimension()), dtype=float)


def _input_dimension(model) -> int:
    """Return the input dimension of the Trojnacki wheel-drive model."""
    return int(model.input_dimension())


def _state_dimension(model) -> int:
    """Return the state dimension of the Trojnacki wheel-drive model."""
    return int(model.default_state().as_vector().size)


def _step_cfg_dict(step_cfg: FiniteDifferenceConfig | None) -> dict[str, float]:
    """Serialize finite-difference configuration for report metadata."""
    return asdict(step_cfg or FiniteDifferenceConfig())


def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize rank-tolerance configuration for report metadata."""
    return asdict(rank_cfg or RankToleranceConfig())


def _word_display_label(word: LieWord) -> str:
    """Convert internal Lie-word symbols into project-readable field labels."""
    return (
        word.label.replace("g1", "g_voltage")
        .replace("g2", "g_omega_dot_cmd")
        .replace("f", "f")
    )


def _accessibility_metadata(
    *,
    max_depth: int | None,
    include_input_brackets: bool,
    step_cfg: FiniteDifferenceConfig | None,
    rank_cfg: RankToleranceConfig | None,
    depth_cap: int,
    analysis_scope: str,
) -> dict[str, object]:
    """Build the metadata block shared by Trojnacki accessibility reports."""
    is_truncated_baseline = max_depth is not None
    return {
        "analysis_scope": analysis_scope,
        "model_name": "trojnacki",
        "model_variant": "wheel_drive_reduced_electrical_2state",
        "max_depth": None if max_depth is None else int(max_depth),
        "include_input_brackets": bool(include_input_brackets),
        "depth_cap": int(depth_cap),
        "finite_difference": _step_cfg_dict(step_cfg),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "nonlinear_basis_selection": "orthonormal_column_basis",
        "linearized_rank_method": "orthonormal_krylov_column_space",
        "lie_word_basis": "hall_truncation" if include_input_brackets else "drift_chain_truncation",
        "max_depth_semantics": "For nonlinear accessibility, max_depth counts Lie-word order: order 1 contains the generators {f, g_voltage, g_omega_dot_cmd}, and depth_k aggregates Lie words up to total order k.",
        "methodological_position": "reduced_wheel_drive_local_accessibility",
        "interpretation_note": "For the Trojnacki wheel-drive subsystem, Lie-bracket closure is expected to happen immediately because the two input directions already span the reduced state. The depth sweep makes that closure explicit instead of assuming it.",
        "rank_closure_note": (
            "This report is a lower-bound snapshot at finite Lie depth; use the dedicated accessibility depth sweep to claim closure."
            if is_truncated_baseline
            else "This report expands depth until the configured depth cap; use the per-point closure flags to verify that no new directions appear beyond depth 1."
        ),
    }


def trojnacki_drift_field(model) -> NumericalVectorField:
    """Return the numerical drift vector field `f(x)` of the reduced model."""
    word = generator_word("f")
    return NumericalVectorField(
        label=_word_display_label(word),
        depth=max(word.order - 1, 0),
        evaluator=lambda x, mdl=model, lie_word=word: _evaluate_word(mdl, lie_word, x),
    )


def trojnacki_input_fields(model) -> list[NumericalVectorField]:
    """Return the numerical input vector fields `g_i(x)` of the reduced model."""
    fields: list[NumericalVectorField] = []
    for idx in range(_input_dimension(model)):
        word = generator_word(f"g{idx + 1}")
        fields.append(
            NumericalVectorField(
                label=_word_display_label(word),
                depth=max(word.order - 1, 0),
                evaluator=lambda x, mdl=model, lie_word=word: _evaluate_word(mdl, lie_word, x),
            )
        )
    return fields


def _input_generator_value(
    model,
    x: np.ndarray,
    symbol: str,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
) -> np.ndarray:
    """Evaluate one input generator `g_i` via `df/du` at zero input.

    For an affine-in-input reading of the numerical model, the `i`-th input
    vector field is recovered as the `i`-th column of the Jacobian with
    respect to the control input, evaluated at zero input.
    """
    if not symbol.startswith("g"):
        raise ValueError(f"Unsupported input Lie generator: {symbol}")
    idx = int(symbol[1:]) - 1
    jac_u = finite_difference_jacobian_u(
        model.derivative,
        np.asarray(x, dtype=float).reshape(-1),
        _zero_input(model),
        step_cfg=step_cfg,
    )
    return jac_u[:, idx]


def _evaluate_word(
    model,
    word: LieWord,
    x: np.ndarray,
    *,
    cache: AccessibilityRunCache | None = None,
) -> np.ndarray:
    """Evaluate a formal Lie word as an actual vector field at state `x`.

    Generator words map to:

    - the drift field `f(x)` when the symbol is `f`;
    - an input field `g_i(x)` when the symbol is `g_i`.

    Composite words are evaluated recursively using the coordinate formula for
    Lie brackets:

        [a, b](x) = Db(x) a(x) - Da(x) b(x)
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    step_cfg = cache.step_cfg if cache is not None else None
    if cache is None:
        if word.is_generator:
            if word.symbol == "f":
                return np.asarray(model.derivative(x, _zero_input(model)), dtype=float)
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
            value = np.asarray(model.derivative(x, _zero_input(model)), dtype=float)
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
    model,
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

    # Reuse the generic finite-difference helper by packaging the word
    # evaluation as a faux `f(x, u)` function with a dummy input argument.
    jac = finite_difference_jacobian_x(lifted, x, np.zeros(1, dtype=float), step_cfg=cfg)
    if cache is not None:
        cache.jacobian_cache[key] = jac
    return jac


def linearized_reachability_trojnacki(
    model: TrojnackiWheelDriveModel,
    x: np.ndarray,
    *,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, object]:
    """Compute the linearized reachability rank at one operating point.

    This is the classical controllability-style check on the pair `(A, B)`,
    with an orthonormal Krylov growth procedure used to estimate numerical
    rank robustly.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    A = finite_difference_jacobian_x(model.derivative, x, _zero_input(model), step_cfg=step_cfg)
    B = finite_difference_jacobian_u(model.derivative, x, _zero_input(model), step_cfg=step_cfg)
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
        # Expand the reachable subspace by one Krylov step and keep only new
        # independent directions.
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


def expand_accessibility_fields_trojnacki(
    model: TrojnackiWheelDriveModel,
    x: np.ndarray,
    *,
    max_depth: int | None = None,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    depth_cap: int = 4,
) -> AccessibilityExpansion:
    """Precompute Trojnacki Lie-word generations up to a chosen depth.

    The returned expansion can then be re-sliced many times at different
    depths without regenerating the Lie words or their cached evaluations.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    using_depth_cap = max_depth is None
    depth_limit = depth_cap if using_depth_cap else int(max_depth)
    if depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")

    generations = generate_lie_word_generations(
        depth_limit,
        include_input_brackets=include_input_brackets,
        input_symbols=tuple(f"g{idx + 1}" for idx in range(_input_dimension(model))),
    )
    cache = AccessibilityRunCache(step_cfg=step_cfg or FiniteDifferenceConfig())
    return AccessibilityExpansion(
        x=x.copy(),
        drift=generator_word("f"),
        generations=generations,
        requested_max_depth=None if max_depth is None else int(max_depth),
        depth_limit=depth_limit,
        using_depth_cap=using_depth_cap,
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


def _snapshot_from_expansion_trojnacki(
    expansion: AccessibilityExpansion,
    *,
    target_depth: int,
    rank_cfg: RankToleranceConfig | None = None,
    model: TrojnackiWheelDriveModel | None = None,
) -> dict[str, object]:
    """Build one accessibility snapshot from a reusable expansion object.

    The function distinguishes:

    - the *strong* distribution, built from non-drift words only;
    - the full accessibility distribution, obtained by adding the drift.

    It also records the first depth at which each distribution reaches full
    state rank.
    """
    if model is None:
        raise ValueError("_snapshot_from_expansion_trojnacki requires a TrojnackiWheelDriveModel instance")

    requested_depth = int(target_depth)
    available_depth = min(requested_depth, len(expansion.generations))
    ordered_words = _ordered_words_up_to_depth(expansion, available_depth)
    strong_words = [word for word in ordered_words if word.key != expansion.drift.key]

    if strong_words:
        # Columns of the strong matrix are the evaluated non-drift Lie fields.
        strong_columns = [_evaluate_word(model, word, expansion.x, cache=expansion.cache) for word in strong_words]
        strong_matrix = np.column_stack(strong_columns)
        strong_labels = [_word_display_label(word) for word in strong_words]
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
    full_labels = [_word_display_label(expansion.drift), *strong_labels]
    full_basis_indices = column_basis_indices(full_matrix, rank_cfg=rank_cfg)
    full_basis_labels = [full_labels[idx] for idx in full_basis_indices]
    full_basis, _ = orthonormal_basis_from_columns(full_matrix, rank_cfg=rank_cfg)

    first_strong_full_rank_depth: int | None = None
    first_accessibility_full_rank_depth: int | None = None
    for depth in range(1, available_depth + 1):
        # Recompute the two distributions on depth prefixes so the report can
        # state the earliest closure depth, not only the final rank.
        depth_words = _ordered_words_up_to_depth(expansion, depth)
        depth_strong = [word for word in depth_words if word.key != expansion.drift.key]
        if depth_strong:
            depth_strong_matrix = np.column_stack(
                [_evaluate_word(model, word, expansion.x, cache=expansion.cache) for word in depth_strong]
            )
        else:
            depth_strong_matrix = np.zeros((expansion.state_dim, 0), dtype=float)
        depth_strong_basis, _ = orthonormal_basis_from_columns(depth_strong_matrix, rank_cfg=rank_cfg)
        depth_full_matrix = np.column_stack((drift_vector, depth_strong_matrix))
        depth_full_basis, _ = orthonormal_basis_from_columns(depth_full_matrix, rank_cfg=rank_cfg)
        if first_strong_full_rank_depth is None and depth_strong_basis.shape[1] >= expansion.state_dim:
            first_strong_full_rank_depth = depth
        if first_accessibility_full_rank_depth is None and depth_full_basis.shape[1] >= expansion.state_dim:
            first_accessibility_full_rank_depth = depth

    closure_reached = first_accessibility_full_rank_depth is not None
    if closure_reached:
        terminated_by = "state_dimension"
    elif requested_depth >= expansion.depth_limit:
        terminated_by = "depth_cap" if expansion.using_depth_cap else "max_depth"
    else:
        terminated_by = "depth_cap" if expansion.using_depth_cap else "max_depth"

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
        "requested_max_depth": expansion.requested_max_depth,
        "effective_depth": int(available_depth),
        "depth_limit": int(expansion.depth_limit),
        "terminated_by": terminated_by,
        "rank_is_lower_bound": bool(not closure_reached and terminated_by in {"max_depth", "depth_cap"}),
        "first_strong_full_rank_depth": first_strong_full_rank_depth,
        "first_accessibility_full_rank_depth": first_accessibility_full_rank_depth,
    }


def local_accessibility_distribution_trojnacki(
    model: TrojnackiWheelDriveModel,
    x: np.ndarray,
    *,
    max_depth: int | None = 1,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    depth_cap: int = 4,
) -> dict[str, object]:
    """Return one local nonlinear accessibility snapshot at state `x`."""
    expansion = expand_accessibility_fields_trojnacki(
        model,
        x,
        max_depth=max_depth,
        include_input_brackets=include_input_brackets,
        step_cfg=step_cfg,
        depth_cap=depth_cap,
    )
    target_depth = expansion.depth_limit if max_depth is None else int(max_depth)
    return _snapshot_from_expansion_trojnacki(expansion, target_depth=target_depth, rank_cfg=rank_cfg, model=model)


def trojnacki_operating_point_accessibility_report(
    *,
    max_depth: int | None = 1,
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    depth_cap: int = 4,
    parameter_path: str | None = None,
) -> dict[str, object]:
    """Run the Trojnacki accessibility analysis over all canonical operating points.

    For each operating point the report compares:

    - nonlinear accessibility rank from Lie-word closure;
    - linearized reachability rank from the `(A, B)` pair.
    """
    model = TrojnackiWheelDriveModel(parameter_path=parameter_path)
    report: dict[str, object] = {
        "__meta__": _accessibility_metadata(
            max_depth=max_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
            depth_cap=depth_cap,
            analysis_scope="Trojnacki wheel-drive local nonlinear accessibility with Lie-word closure and linearized reachability comparison",
        )
    }
    target_depth = depth_cap if max_depth is None else int(max_depth)
    for name, x in trojnacki_wheel_drive_operating_points(model.parameters).items():
        expansion = expand_accessibility_fields_trojnacki(
            model,
            x,
            max_depth=max_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            depth_cap=depth_cap,
        )
        accessibility = _snapshot_from_expansion_trojnacki(
            expansion,
            target_depth=target_depth,
            rank_cfg=rank_cfg,
            model=model,
        )
        reachability = linearized_reachability_trojnacki(model, x, step_cfg=step_cfg, rank_cfg=rank_cfg)
        report[name] = {
            "state": np.asarray(x, dtype=float),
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
            "first_strong_full_rank_depth": accessibility["first_strong_full_rank_depth"],
            "first_accessibility_full_rank_depth": accessibility["first_accessibility_full_rank_depth"],
            "linearized_rank": reachability["rank"],
            "linearized_metrics": reachability["metrics"],
            "linearized_raw_metrics": reachability["raw_metrics"],
            "linearized_rank_method": reachability["rank_method"],
            "linearized_krylov_steps": reachability["krylov_steps"],
        }
    return report


def trojnacki_accessibility_depth_sweep_report(
    *,
    depths: tuple[int, ...] = (1, 2, 3, 4),
    include_input_brackets: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    depth_cap: int = 4,
    parameter_path: str | None = None,
) -> dict[str, object]:
    """Track how Trojnacki accessibility rank evolves as Lie depth increases."""
    model = TrojnackiWheelDriveModel(parameter_path=parameter_path)
    ordered_depths = tuple(int(depth) for depth in depths)
    max_requested_depth = max(ordered_depths) if ordered_depths else 0
    report: dict[str, object] = {
        "__meta__": {
            **_accessibility_metadata(
                max_depth=None,
                include_input_brackets=include_input_brackets,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
                depth_cap=depth_cap,
                analysis_scope="Trojnacki accessibility depth sweep",
            ),
            "depths": list(ordered_depths),
            "reuse_strategy": "single_expansion_per_operating_point",
        }
    }
    for point_name, x in trojnacki_wheel_drive_operating_points(model.parameters).items():
        expansion = expand_accessibility_fields_trojnacki(
            model,
            x,
            max_depth=max_requested_depth,
            include_input_brackets=include_input_brackets,
            step_cfg=step_cfg,
            depth_cap=depth_cap,
        )
        point_report: dict[str, object] = {
            "state": np.asarray(x, dtype=float),
        }
        previous_rank: int | None = None
        monotone = True
        for depth in ordered_depths:
            # Reuse the same expansion object and only change the visible depth.
            result = _snapshot_from_expansion_trojnacki(
                expansion,
                target_depth=depth,
                rank_cfg=rank_cfg,
                model=model,
            )
            if previous_rank is not None and int(result["accessibility_rank"]) < previous_rank:
                monotone = False
            previous_rank = int(result["accessibility_rank"])
            point_report[f"depth_{depth}"] = {
                "strong_rank": result["strong_rank"],
                "accessibility_rank": result["accessibility_rank"],
                "strong_metrics": result["strong_metrics"],
                "strong_raw_metrics": result["strong_raw_metrics"],
                "accessibility_metrics": result["accessibility_metrics"],
                "accessibility_raw_metrics": result["accessibility_raw_metrics"],
                "strong_basis_labels": result["strong_basis_labels"],
                "accessibility_basis_labels": result["accessibility_basis_labels"],
                "effective_depth": result["effective_depth"],
                "depth_limit": result["depth_limit"],
                "terminated_by": result["terminated_by"],
                "rank_is_lower_bound": result["rank_is_lower_bound"],
                "first_accessibility_full_rank_depth": result["first_accessibility_full_rank_depth"],
            }
        point_report["is_monotone_non_decreasing"] = bool(monotone)
        if ordered_depths:
            final_depth = ordered_depths[-1]
            final_entry = point_report[f"depth_{final_depth}"]
            point_report["closure_reached"] = bool(
                final_entry["terminated_by"] == "state_dimension" and not final_entry["rank_is_lower_bound"]
            )
        else:
            point_report["closure_reached"] = False
        report[point_name] = point_report
    return report


# Public surface for the Trojnacki accessibility/reachability helpers.
__all__ = [
    "NumericalVectorField",
    "expand_accessibility_fields_trojnacki",
    "linearized_reachability_trojnacki",
    "local_accessibility_distribution_trojnacki",
    "trojnacki_accessibility_depth_sweep_report",
    "trojnacki_drift_field",
    "trojnacki_input_fields",
    "trojnacki_operating_point_accessibility_report",
]
