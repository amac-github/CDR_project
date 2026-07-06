# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Quick identifiability diagnostics for the Trojnacki electrical regressor.

The adaptive Trojnacki experiments estimate the electrical parameters
``[R_d, k_e n_d]`` from the current/speed regressor columns.  This helper
computes lightweight Gramian-based metrics directly from a simulation result so
report scripts can judge whether a run produced informative excitation.
"""

from typing import Any

import numpy as np


def _as_2d_float_array(values: Any) -> np.ndarray:
    """Normalize scalar or vector-like histories to a 2D float array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return np.asarray(arr, dtype=float)


def electrical_regressor_identifiability_metrics_trojnacki(
    result: Any,
    *,
    time_from: float = 1.0,
) -> dict[str, float]:
    """Summarize conditioning of the Trojnacki electrical identification window.

    The function inspects the measured current and wheel-speed histories,
    builds the two regressor columns used by the electrical parameter update
    law, and reports norms, correlation, determinant, and condition number of
    the associated Gramian over the selected time window.
    """
    t = np.asarray(getattr(result, "time", []), dtype=float).reshape(-1)
    signals = getattr(result, "signals", {})
    if "state_current" not in signals or "state_wheel_omega" not in signals:
        return {}

    current = _as_2d_float_array(signals["state_current"])
    omega = _as_2d_float_array(signals["state_wheel_omega"])
    n = min(t.shape[0], current.shape[0], omega.shape[0])
    if n < 2:
        return {}

    t = np.asarray(t[:n], dtype=float)
    current = np.asarray(current[:n], dtype=float)
    omega = np.asarray(omega[:n], dtype=float)
    mask = t >= float(time_from)
    if int(np.count_nonzero(mask)) < 2:
        mask = np.ones(n, dtype=bool)

    t_sel = np.asarray(t[mask], dtype=float)
    current_sel = np.asarray(current[mask], dtype=float)
    omega_sel = np.asarray(omega[mask], dtype=float)
    if t_sel.shape[0] < 2:
        return {}

    dt = float(np.median(np.diff(t_sel)))
    if not np.isfinite(dt) or dt <= 0.0:
        return {}

    current_flat = np.asarray(current_sel.reshape(-1), dtype=float)
    omega_flat = np.asarray(omega_sel.reshape(-1), dtype=float)
    if current_flat.size == 0 or omega_flat.size == 0:
        return {}

    ii = float(np.dot(current_flat, current_flat))
    io = float(np.dot(current_flat, omega_flat))
    oo = float(np.dot(omega_flat, omega_flat))
    gram = dt * np.array([[ii, io], [io, oo]], dtype=float)
    singular_values = np.linalg.svd(gram, compute_uv=False)
    sigma_max = float(singular_values[0])
    sigma_min = float(singular_values[-1])
    gram_condition = float(np.inf) if sigma_min <= 1.0e-12 else float(sigma_max / sigma_min)

    current_std = float(np.std(current_flat))
    omega_std = float(np.std(omega_flat))
    if current_std <= 1.0e-12 or omega_std <= 1.0e-12:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(current_flat, omega_flat)[0, 1])

    current_norm = float(np.sqrt(dt * ii))
    omega_norm = float(np.sqrt(dt * oo))
    current_to_omega_ratio = float(current_norm / max(omega_norm, 1.0e-12))

    return {
        "electrical_regressor_window_start_s": float(t_sel[0]),
        "electrical_regressor_sample_count": float(t_sel.shape[0]),
        "electrical_regressor_current_column_norm": current_norm,
        "electrical_regressor_omega_column_norm": omega_norm,
        "electrical_regressor_current_to_omega_norm_ratio": current_to_omega_ratio,
        "electrical_regressor_current_omega_correlation": correlation,
        "electrical_regressor_gram_condition_number": gram_condition,
        "electrical_regressor_gram_sigma_min": sigma_min,
        "electrical_regressor_gram_determinant": float(np.linalg.det(gram)),
    }
