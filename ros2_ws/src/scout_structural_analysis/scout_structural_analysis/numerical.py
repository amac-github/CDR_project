# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Numerical differential-geometry helpers used by all three analyses.

The functions in this file never insert expected ranks.  They evaluate the
provided vector fields, build the requested matrices and compute their SVD.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Array = np.ndarray
VectorField = Callable[[Array], Array]


def finite_jacobian(function: VectorField, point: Array, step: float = 1.0e-5) -> Array:
    """Centered finite-difference Jacobian of a vector-valued function."""
    x = np.asarray(point, dtype=float).reshape(-1)
    y = np.asarray(function(x), dtype=float).reshape(-1)
    jacobian = np.empty((y.size, x.size), dtype=float)
    for column in range(x.size):
        h = step * max(1.0, abs(float(x[column])))
        delta = np.zeros_like(x)
        delta[column] = h
        jacobian[:, column] = (
            np.asarray(function(x + delta), dtype=float).reshape(-1)
            - np.asarray(function(x - delta), dtype=float).reshape(-1)
        ) / (2.0 * h)
    return jacobian


def _scaled_matrix(matrix: Array, row_scale: Array | None, column_tolerance: float) -> Array:
    result = np.asarray(matrix, dtype=float)
    if result.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if row_scale is not None:
        scale = np.asarray(row_scale, dtype=float).reshape(-1)
        if scale.size != result.shape[0] or np.any(scale <= 0.0):
            raise ValueError("row_scale must contain one positive value per row")
        result = result / scale[:, None]
    norms = np.linalg.norm(result, axis=0)
    result = result[:, norms > column_tolerance]
    if result.size:
        result = result / np.linalg.norm(result, axis=0)
    return result


def rank_and_singular_values(
    matrix: Array,
    *,
    relative_tolerance: float = 1.0e-7,
    row_scale: Array | None = None,
    normalize_columns: bool = True,
    column_tolerance: float = 1.0e-12,
) -> tuple[int, Array]:
    """Return SVD rank and singular values after optional unit scaling."""
    work = np.asarray(matrix, dtype=float)
    if work.size == 0:
        return 0, np.empty(0)
    if normalize_columns:
        work = _scaled_matrix(work, row_scale, column_tolerance)
    elif row_scale is not None:
        work = work / np.asarray(row_scale, dtype=float).reshape(-1, 1)
    if work.size == 0:
        return 0, np.empty(0)
    singular_values = np.linalg.svd(work, compute_uv=False)
    threshold = relative_tolerance * singular_values[0]
    return int(np.count_nonzero(singular_values > threshold)), singular_values


def numerical_rank(matrix: Array, **kwargs) -> int:
    return rank_and_singular_values(matrix, **kwargs)[0]


def rank_progression(
    blocks: Sequence[Array],
    *,
    row_scale: Array | None = None,
    relative_tolerance: float = 1.0e-7,
) -> list[int]:
    """Rank after appending each block of candidate directions."""
    columns: list[Array] = []
    progression: list[int] = []
    for block in blocks:
        candidate = np.asarray(block, dtype=float)
        if candidate.ndim == 1:
            candidate = candidate[:, None]
        columns.extend(candidate[:, index] for index in range(candidate.shape[1]))
        progression.append(
            numerical_rank(
                np.column_stack(columns),
                row_scale=row_scale,
                relative_tolerance=relative_tolerance,
            )
        )
    return progression


def reachability_blocks(A: Array, B: Array, depth: int) -> list[Array]:
    """Return ``[B, AB, ..., A^depth B]`` as separate blocks."""
    blocks: list[Array] = []
    current = np.asarray(B, dtype=float)
    for _ in range(depth + 1):
        blocks.append(current)
        current = np.asarray(A, dtype=float) @ current
    return blocks


def directional_derivative(
    field: VectorField,
    point: Array,
    direction: Array,
    *,
    step: float = 2.0e-4,
) -> Array:
    """Evaluate ``D field(point) direction`` with two field evaluations."""
    x = np.asarray(point, dtype=float)
    v = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(v))
    if norm < 1.0e-14:
        return np.zeros_like(np.asarray(field(x), dtype=float))
    h = step / max(1.0, norm)
    return (
        np.asarray(field(x + h * v), dtype=float)
        - np.asarray(field(x - h * v), dtype=float)
    ) / (2.0 * h)


def lie_bracket(first: VectorField, second: VectorField, *, step: float = 2.0e-4) -> VectorField:
    """Return the vector field ``[first,second]=Dsecond*first-Dfirst*second``."""
    def bracket(point: Array) -> Array:
        x = np.asarray(point, dtype=float)
        first_value = np.asarray(first(x), dtype=float)
        second_value = np.asarray(second(x), dtype=float)
        return directional_derivative(second, x, first_value, step=step) - directional_derivative(
            first, x, second_value, step=step
        )

    return bracket
