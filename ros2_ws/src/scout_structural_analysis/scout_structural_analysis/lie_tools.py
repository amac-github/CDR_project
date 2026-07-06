# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Minimal symbolic Lie-calculus helpers used across structural analysis.

The structural-analysis package repeatedly needs three basic symbolic objects:

- the Jacobian of a vector field with respect to the state;
- the Lie bracket `[f, g]` between two vector fields;
- the Lie derivative `L_f h` of an output/observable `h` along a vector field
  `f`.

This module keeps those operations in one tiny place so the higher-level
accessibility and observability files can express the theory more directly.
"""

import sympy as sp


def jacobian(vector_field, state):
    """Return the symbolic Jacobian of a vector field with respect to `state`.

    Inputs are normalized to SymPy matrices so callers can pass plain Python
    lists/tuples or existing symbolic vectors interchangeably.
    """
    return sp.Matrix(vector_field).jacobian(state)


def lie_bracket(f, g, state):
    """Return the symbolic Lie bracket `[f, g]`.

    The convention implemented here is:

        [f, g] = Dg(x) f(x) - Df(x) g(x)

    which is the standard coordinate expression used in nonlinear control and
    differential-geometric accessibility analysis.
    """
    f = sp.Matrix(f)
    g = sp.Matrix(g)
    # Both fields are converted to column vectors before applying the Jacobian
    # products so the result is again a state-sized symbolic vector field.
    return jacobian(g, state) * f - jacobian(f, state) * g


def lie_derivative(output, vector_field, state):
    """Return the symbolic Lie derivative `L_f h` of `output` along `vector_field`.

    `output` is wrapped into a 1-element matrix so the Jacobian is a row vector.
    The returned object is therefore a SymPy `1x1` matrix, which keeps the
    function consistent with the matrix-based symbolic pipeline used by the
    rest of the package.
    """
    return sp.Matrix([output]).jacobian(state) * sp.Matrix(vector_field)
