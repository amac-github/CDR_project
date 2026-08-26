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


# Calcola il Jacobiano numerico di una funzione vettoriale mediante differenze finite centrali, perturbando una
# coordinata dello stato alla volta. È la base per linearizzazioni, gradienti di output e derivate dei campi
# vettoriali usate nelle analisi strutturali.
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


# Scala le colonne della matrice prima del calcolo del rango per ridurre problemi di condizionamento quando le
# variabili hanno ordini di grandezza molto diversi. Restituisce quindi una matrice numericamente più adatta
# all'analisi tramite valori singolari.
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


# Calcola il rango numerico insieme ai valori singolari della matrice scalata. Il rango viene determinato confrontando
# i valori singolari con una soglia, mentre lo spettro restituito permette anche di valutare quanto il risultato sia
# vicino a una perdita di rango.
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


# Restituisce solo il rango numerico della matrice riutilizzando la stessa procedura basata su scaling e valori
# singolari, quando non servono anche i dettagli dello spettro.
def numerical_rank(matrix: Array, **kwargs) -> int:
    return rank_and_singular_values(matrix, **kwargs)[0]


# Valuta come cresce il rango concatenando progressivamente blocchi di colonne. Serve a mostrare a quale ordine di Lie
# o di raggiungibilità compaiono nuove direzioni indipendenti nello spazio di stato.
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


# Costruisce i blocchi B, AB, A^2B, ... della matrice di raggiungibilità di un sistema linearizzato. Restituire i
# blocchi separatamente permette sia il rango finale sia l'analisi della progressione ordine per ordine.
def reachability_blocks(A: Array, B: Array, depth: int) -> list[Array]:
    """Return ``[B, AB, ..., A^depth B]`` as separate blocks."""
    blocks: list[Array] = []
    current = np.asarray(B, dtype=float)
    for _ in range(depth + 1):
        blocks.append(current)
        current = np.asarray(A, dtype=float) @ current
    return blocks


# Calcola la derivata direzionale di una mappa lungo un campo vettoriale, moltiplicando il Jacobiano numerico della
# funzione per la direzione assegnata. È usata per costruire derivate di Lie e parentesi di Lie.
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


# Restituisce una funzione che rappresenta la parentesi di Lie tra due campi vettoriali. Per ogni stato calcola i
# Jacobiani dei due campi e combina i termini secondo la convenzione adottata nel package, generando una nuova
# direzione per l'analisi di accessibilità.
def lie_bracket(first: VectorField, second: VectorField, *, step: float = 2.0e-4) -> VectorField:
    """Return the vector field ``[first,second]=Dsecond*first-Dfirst*second``."""
    # Valuta concretamente, in un dato stato, la parentesi di Lie costruita da `lie_bracket`, calcolando i due
    # Jacobiani numerici e combinandoli con i valori correnti dei campi vettoriali.
    def bracket(point: Array) -> Array:
        x = np.asarray(point, dtype=float)
        first_value = np.asarray(first(x), dtype=float)
        second_value = np.asarray(second(x), dtype=float)
        return directional_derivative(second, x, first_value, step=step) - directional_derivative(
            first, x, second_value, step=step
        )

    return bracket
