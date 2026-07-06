# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Regression utilities for Caracciolo PC2 terrain-parameter identification.

This file builds the reduced-model regression used to identify terrain-related
parameters in three milestone configurations:

- ``PC2A``: rolling resistance ``f_r`` only;
- ``PC2B``: friction coefficient ``mu`` only;
- ``PC2``: the joint pair ``[f_r, mu]``.

Compared with PC1, the PC2 regression is more delicate because terrain effects
depend on the motion regime and may become weak or ambiguous over some short
intervals. For that reason the file includes a mode-aware window-validity layer
that filters out intervals judged non-informative for the selected parameter
group.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.reduction import reduced_dynamics, terrain_disturbance_from_state
from scout_structural_analysis.caracciolo_pc2_mode_filters import (
    PC2ModeThresholds,
    pc2_valid_window,
    pc2_window_features,
    pc2_window_validity_summary,
)
from scout_structural_analysis.identification_window_metrics import (
    excitation_metrics,
    sliding_window_slices,
    stack_window_rows,
)
from scout_structural_analysis.numerical_tools import RankToleranceConfig


PC2_GROUPS = ('PC2A', 'PC2B', 'PC2')
# Public naming of the three terrain-identification subproblems.
PC2_PARAMETER_NAMES = {
    'PC2A': ('f_r',),
    'PC2B': ('mu',),
    'PC2': ('f_r', 'mu'),
}
# Nominal terrain truth used by the structural and validation studies.
PC2_TRUE_TERRAIN = {
    'f_r': 0.10,
    'mu': 0.80,
    'gravity': 9.81,
}


@dataclass(frozen=True)
class PC2RegressionSample:
    """Container for one local PC2 regression sample."""

    phi: np.ndarray
    y: np.ndarray
    eta_dot: np.ndarray
    phi_full: np.ndarray
    y_full: np.ndarray
    signals: dict[str, float | np.ndarray]



def _cfg(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Load the default Caracciolo configuration when absent."""
    return load_config() if config is None else config



def _normalize_group(group: str) -> str:
    """Normalize and validate the requested PC2 subgroup name."""
    key = str(group).strip().upper()
    if key not in PC2_GROUPS:
        raise ValueError(f'Unsupported Caracciolo PC2 parameter group: {group}')
    return key



def _state(state: np.ndarray) -> np.ndarray:
    """Validate and normalize a reduced Caracciolo state."""
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] != 5:
        raise ValueError('Caracciolo PC2 state must have 5 elements')
    return arr



def _tau(tau: np.ndarray) -> np.ndarray:
    """Validate and normalize a two-wheel torque command."""
    arr = np.asarray(tau, dtype=float).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError('Caracciolo PC2 torque input must have 2 elements')
    return arr



def pc2_parameter_names(group: str) -> tuple[str, ...]:
    """Return the parameter names associated with one PC2 subgroup."""
    return PC2_PARAMETER_NAMES[_normalize_group(group)]



def pc2_true_terrain_parameters() -> dict[str, float]:
    """Return the nominal terrain dictionary used by the milestone."""
    return dict(PC2_TRUE_TERRAIN)



def pc2_true_theta(group: str) -> np.ndarray:
    """Return the nominal parameter vector for the selected PC2 subgroup."""
    key = _normalize_group(group)
    terrain = pc2_true_terrain_parameters()
    if key == 'PC2A':
        return np.array([terrain['f_r']], dtype=float)
    if key == 'PC2B':
        return np.array([terrain['mu']], dtype=float)
    return np.array([terrain['f_r'], terrain['mu']], dtype=float)



def _terrain_parameters(terrain_parameters: dict[str, float] | None) -> dict[str, float]:
    """Merge optional terrain overrides into the nominal terrain dictionary."""
    terrain = pc2_true_terrain_parameters()
    if terrain_parameters is not None:
        terrain.update({key: float(value) for key, value in terrain_parameters.items()})
    return terrain



def _trapezoid_integral(values: np.ndarray, dt: float) -> float:
    """Integrate a short sampled signal with the trapezoidal rule."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr[0] * dt)
    return float(0.5 * dt * np.sum(arr[:-1] + arr[1:]))



def _full_terrain_coefficients(
    state: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    gravity: float | None = None,
) -> np.ndarray:
    """Build the full two-column terrain regressor before subgroup projection.

    The returned columns correspond to the contributions of:
    - unit rolling resistance ``f_r = 1, mu = 0``;
    - unit friction coefficient ``mu = 1, f_r = 0``.

    This gives a convenient full regressor that can later be projected to
    ``PC2A``, ``PC2B`` or left untouched for the joint ``PC2`` problem.
    """
    cfg = _cfg(config)
    x = _state(state)
    terrain = _terrain_parameters(None)
    g = terrain['gravity'] if gravity is None else float(gravity)
    r = float(cfg.physical.wheel_radius)
    t = float(cfg.physical.track_half_width)
    d0 = float(cfg.physical.d0)

    d_fr = terrain_disturbance_from_state(x, mu=0.0, f_r=1.0, gravity=g, config=cfg)
    d_mu = terrain_disturbance_from_state(x, mu=1.0, f_r=0.0, gravity=g, config=cfg)

    coeff_fr = np.array(
        [
            r * float(d_fr.R_x),
            (r * d0 / t) * float(d_fr.F_y) - (r / t) * float(d_fr.M_r),
        ],
        dtype=float,
    )
    coeff_mu = np.array(
        [
            r * float(d_mu.R_x),
            (r * d0 / t) * float(d_mu.F_y) - (r / t) * float(d_mu.M_r),
        ],
        dtype=float,
    )
    return np.column_stack([coeff_fr, coeff_mu])



def _known_inertial_channels(
    state: np.ndarray,
    eta_dot: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Compute the known inertial contribution to the torque-balance equations.

    PC2 treats inertial terms as known and terrain terms as unknown. This helper
    isolates the part of the torque equations that depends only on the nominal
    inertial parameters and the measured reduced acceleration.
    """
    cfg = _cfg(config)
    x = _state(state)
    eta = np.asarray(eta_dot, dtype=float).reshape(-1)
    if eta.shape[0] != 2:
        raise ValueError('eta_dot must have shape (2,)')

    m = float(cfg.physical.mass)
    I_z = float(cfg.physical.inertia_z)
    r = float(cfg.physical.wheel_radius)
    t = float(cfg.physical.track_half_width)
    d0 = float(cfg.physical.d0)
    eta1 = float(x[3])
    eta2 = float(x[4])
    u1 = float(eta[0])
    u2 = float(eta[1])

    return np.array(
        [
            m * (r * u1 + (r / d0) * eta2 * eta2),
            m * (((r * d0) / t) * u2 - (r / t) * eta1 * eta2) + I_z * ((r / (t * d0)) * u2),
        ],
        dtype=float,
    )



def _project_group(
    phi_full: np.ndarray,
    y_full: np.ndarray,
    *,
    group: str,
    terrain_parameters: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the full terrain regression onto one PC2 subgroup.

    - ``PC2A`` keeps the ``f_r`` column and subtracts the known nominal ``mu`` contribution;
    - ``PC2B`` keeps the ``mu`` column and subtracts the known nominal ``f_r`` contribution;
    - ``PC2`` keeps both columns.
    """
    key = _normalize_group(group)
    terrain = _terrain_parameters(terrain_parameters)
    phi = np.asarray(phi_full, dtype=float)
    y = np.asarray(y_full, dtype=float).reshape(-1)
    if key == 'PC2A':
        return phi[:, [0]], y - phi[:, 1] * float(terrain['mu'])
    if key == 'PC2B':
        return phi[:, [1]], y - phi[:, 0] * float(terrain['f_r'])
    return phi, y



def pc2_acceleration_from_torque(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Evaluate the reduced acceleration under a torque command and terrain law."""
    cfg = _cfg(config)
    x = _state(state)
    command = _tau(tau)
    terrain = _terrain_parameters(terrain_parameters)
    disturbance = terrain_disturbance_from_state(
        x,
        mu=float(terrain['mu']),
        f_r=float(terrain['f_r']),
        gravity=float(terrain['gravity']),
        config=cfg,
    )
    return np.asarray(reduced_dynamics(x, command, disturbance=disturbance, config=cfg), dtype=float)



def pc2_local_regression_sample(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    group: str,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> PC2RegressionSample:
    """Build the local PC2 regression at one state/input pair.

    The construction follows three steps:
    1. compute the reduced acceleration from the full nominal terrain model;
    2. subtract the known inertial contribution from the torque equations;
    3. express the residual as a terrain regressor and project it onto the
       selected subgroup.
    """
    cfg = _cfg(config)
    x = _state(state)
    command = _tau(tau)
    eta_dot = pc2_acceleration_from_torque(x, command, terrain_parameters=terrain_parameters, config=cfg)
    y_full = np.array([float(command[0] + command[1]), float(command[1] - command[0])], dtype=float) - _known_inertial_channels(x, eta_dot, config=cfg)
    phi_full = _full_terrain_coefficients(x, config=cfg)
    phi, y = _project_group(phi_full, y_full, group=group, terrain_parameters=terrain_parameters)
    return PC2RegressionSample(
        phi=phi,
        y=y,
        eta_dot=eta_dot,
        phi_full=phi_full,
        y_full=y_full,
        signals={
            'eta1': float(x[3]),
            'eta2': float(x[4]),
            'u1': float(eta_dot[0]),
            'u2': float(eta_dot[1]),
            's_tau': float(command[0] + command[1]),
            'd_tau': float(command[1] - command[0]),
        },
    )



def pc2_window_regression_rows(
    measurement_history: dict[str, Any],
    inputs: np.ndarray,
    *,
    group: str,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
    thresholds: PC2ModeThresholds | None = None,
) -> dict[str, Any]:
    """Build interval-integral PC2 regression rows from sampled trajectories.

    Compared with PC1, each interval is also passed through a mode-aware
    validity test. Rows that are not informative for the selected terrain group
    are recorded in the history but excluded from the stacked regression.
    """
    key = _normalize_group(group)
    cfg = _cfg(config)
    times = np.asarray(measurement_history['times'], dtype=float).reshape(-1)
    states = np.asarray(measurement_history['outputs'], dtype=float)
    tau = np.asarray(inputs, dtype=float)
    if states.ndim != 2 or states.shape[1] != 5:
        raise ValueError('measurement_history outputs must have shape (N, 5)')
    if tau.ndim != 2 or tau.shape[1] != 2:
        raise ValueError('inputs must have shape (N, 2)')
    if states.shape[0] != tau.shape[0] or states.shape[0] != times.size:
        raise ValueError('measurement_history and inputs must have matching sample counts')

    terrain = _terrain_parameters(terrain_parameters)

    phi_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    row_times: list[float] = []
    signal_history: list[dict[str, float]] = []
    row_validity_history: list[dict[str, Any]] = []

    for idx in range(max(0, times.size - 1)):
        dt = float(times[idx + 1] - times[idx])
        if dt <= 0.0:
            raise ValueError('times must be strictly increasing')

        s0 = states[idx, :]
        s1 = states[idx + 1, :]
        tau0 = tau[idx, :]
        tau1 = tau[idx + 1, :]

        # Integrate the pointwise residual and full terrain regressor at the two
        # interval endpoints. This keeps an interval-integral formulation but is
        # more robust than hand-derived closed forms when the terrain-sensitive
        # channels change sign or switch mode across the interval.
        local0 = pc2_local_regression_sample(
            s0,
            tau0,
            group='PC2',
            terrain_parameters=terrain,
            config=cfg,
        )
        local1 = pc2_local_regression_sample(
            s1,
            tau1,
            group='PC2',
            terrain_parameters=terrain,
            config=cfg,
        )

        base_y = np.array(
            [
                _trapezoid_integral(np.array([local0.y_full[0], local1.y_full[0]], dtype=float), dt),
                _trapezoid_integral(np.array([local0.y_full[1], local1.y_full[1]], dtype=float), dt),
            ],
            dtype=float,
        )

        phi_full = np.array(
            [
                [
                    _trapezoid_integral(np.array([local0.phi_full[0, 0], local1.phi_full[0, 0]], dtype=float), dt),
                    _trapezoid_integral(np.array([local0.phi_full[0, 1], local1.phi_full[0, 1]], dtype=float), dt),
                ],
                [
                    _trapezoid_integral(np.array([local0.phi_full[1, 0], local1.phi_full[1, 0]], dtype=float), dt),
                    _trapezoid_integral(np.array([local0.phi_full[1, 1], local1.phi_full[1, 1]], dtype=float), dt),
                ],
            ],
            dtype=float,
        )
        phi_block, y_block = _project_group(phi_full, base_y, group=key, terrain_parameters=terrain)

        # Decide whether this short interval is informative enough for the
        # selected terrain subgroup before adding it to the stacked regression.
        features = pc2_window_features(s0, s1, config=cfg, thresholds=thresholds)
        is_valid = pc2_valid_window(key, features, thresholds=thresholds)
        validity_record = {
            'interval_index': int(idx),
            'time_mid': float(0.5 * (times[idx] + times[idx + 1])),
            'is_valid': bool(is_valid),
            **features,
        }
        row_validity_history.append(validity_record)

        signal_record = {
            'dt': dt,
            'y_full0': np.asarray(local0.y_full, dtype=float),
            'y_full1': np.asarray(local1.y_full, dtype=float),
            'phi_full_fr_sum': float(phi_full[0, 0]),
            'phi_full_fr_diff': float(phi_full[1, 0]),
            'phi_full_mu_sum': float(phi_full[0, 1]),
            'phi_full_mu_diff': float(phi_full[1, 1]),
        }
        signal_history.append(signal_record)

        if not is_valid:
            continue

        phi_rows.append(phi_block)
        y_rows.append(y_block)
        row_times.append(float(0.5 * (times[idx] + times[idx + 1])))

    param_dim = len(pc2_parameter_names(key))
    phi = np.vstack(phi_rows) if phi_rows else np.zeros((0, param_dim), dtype=float)
    y = np.concatenate(y_rows) if y_rows else np.zeros(0, dtype=float)
    return {
        'phi_rows': phi_rows,
        'y_rows': y_rows,
        'phi': phi,
        'y': y,
        'row_times': np.asarray(row_times, dtype=float),
        'signal_history': signal_history,
        'row_validity_history': row_validity_history,
        'row_validity_summary': pc2_window_validity_summary(row_validity_history, key, thresholds=thresholds),
    }



def pc2_regressor_metrics(phi: np.ndarray, *, rank_cfg: RankToleranceConfig | None = None) -> dict[str, float | int | list[float] | bool]:
    """Return excitation / conditioning metrics for a stacked PC2 regressor."""
    return excitation_metrics(np.asarray(phi, dtype=float), rank_cfg=rank_cfg)



def pc2_least_squares_identification(phi: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray | float | int]:
    """Solve the PC2 least-squares problem for one stacked regression."""
    phi_arr = np.asarray(phi, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    theta, residuals, rank, singular_values = np.linalg.lstsq(phi_arr, y_arr, rcond=None)
    return {
        'theta': theta,
        'residuals': residuals,
        'rank': int(rank),
        'singular_values': singular_values,
    }



def accumulate_pc2_regressor(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    *,
    group: str,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, Any]:
    """Stack local/interval rows and summarize the resulting PC2 regression."""
    param_dim = len(pc2_parameter_names(group))
    phi = np.vstack([np.asarray(row, dtype=float) for row in phi_rows]) if phi_rows else np.zeros((0, param_dim), dtype=float)
    y = np.concatenate([np.asarray(row, dtype=float).reshape(-1) for row in y_rows]) if y_rows else np.zeros(0, dtype=float)
    metrics = pc2_regressor_metrics(phi, rank_cfg=rank_cfg)
    estimate = pc2_least_squares_identification(phi, y) if phi.shape[0] >= max(1, param_dim) else {
        'theta': np.zeros(param_dim, dtype=float),
        'residuals': np.zeros(0, dtype=float),
        'rank': 0,
        'singular_values': np.zeros(0, dtype=float),
    }
    return {
        'phi': phi,
        'y': y,
        'rank': int(metrics['rank']),
        'metrics': metrics,
        'estimate': estimate,
        'estimate_is_unique': bool(metrics['theta_ls_is_unique']),
    }



def _window_progression(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    row_times: np.ndarray,
    *,
    group: str,
    window_kind: str,
    window_duration: float | None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, Any]:
    """Track excitation and LS estimates over cumulative or sliding windows."""
    param_dim = len(pc2_parameter_names(group))
    times = np.asarray(row_times, dtype=float).reshape(-1)
    if times.size == 0:
        return {
            'times': [],
            'rank_progression': [],
            'sigma_min_progression': [],
            'lambda_min_progression': [],
            'final_rank': 0,
            'final_metrics': pc2_regressor_metrics(np.zeros((0, param_dim), dtype=float), rank_cfg=rank_cfg),
            'final_theta_ls': np.zeros(param_dim, dtype=float).tolist(),
            'final_theta_ls_is_unique': False,
        }

    dt_nominal = float(np.median(np.diff(times))) if times.size > 1 else 1.0
    # The same accepted regression rows can be read cumulatively or through a
    # moving sliding window to study global versus local information content.
    if str(window_kind).strip().lower() == 'cumulative':
        slices = sliding_window_slices(times.size, window_kind='cumulative')
    else:
        size = max(1, int(round(float(window_duration or dt_nominal) / max(dt_nominal, 1.0e-9))))
        slices = sliding_window_slices(times.size, window_kind='sliding', window_size_samples=size)

    rank_progression: list[int] = []
    sigma_progression: list[float] = []
    lambda_progression: list[float] = []
    final_theta = np.zeros(param_dim, dtype=float)
    final_metrics = pc2_regressor_metrics(np.zeros((0, param_dim), dtype=float), rank_cfg=rank_cfg)
    final_unique = False

    for start, stop in slices:
        phi, y = stack_window_rows(phi_rows, y_rows, start, stop)
        metrics = pc2_regressor_metrics(phi, rank_cfg=rank_cfg)
        estimate = pc2_least_squares_identification(phi, y)
        rank_progression.append(int(metrics['rank']))
        sigma_progression.append(float(metrics['sigma_min']))
        lambda_progression.append(float(metrics['lambda_min']))
        final_theta = np.asarray(estimate['theta'], dtype=float)
        final_metrics = metrics
        final_unique = bool(metrics['theta_ls_is_unique'])

    return {
        'times': times.tolist(),
        'rank_progression': rank_progression,
        'sigma_min_progression': sigma_progression,
        'lambda_min_progression': lambda_progression,
        'final_rank': int(rank_progression[-1]),
        'final_metrics': final_metrics,
        'final_theta_ls': final_theta.tolist(),
        'final_theta_ls_is_unique': final_unique,
    }



def accumulate_pc2_regressor_windowed(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    row_times: np.ndarray,
    *,
    group: str,
    window_kind: str = 'both',
    window_duration: float | None = None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, Any]:
    """Compute cumulative and/or sliding-window PC2 regression summaries."""
    key = _normalize_group(group)
    kind = str(window_kind).strip().lower()
    report: dict[str, Any] = {}
    if kind in {'cumulative', 'both'}:
        report['cumulative'] = _window_progression(
            phi_rows,
            y_rows,
            row_times,
            group=key,
            window_kind='cumulative',
            window_duration=None,
            rank_cfg=rank_cfg,
        )
    if kind in {'sliding', 'both'}:
        report['sliding'] = _window_progression(
            phi_rows,
            y_rows,
            row_times,
            group=key,
            window_kind='sliding',
            window_duration=window_duration,
            rank_cfg=rank_cfg,
        )
    if kind not in {'cumulative', 'sliding', 'both'}:
        raise ValueError("window_kind must be 'cumulative', 'sliding' or 'both'")
    return report


# Keep the public surface focused on the PC2 regression-building helpers.
__all__ = [
    'PC2_GROUPS',
    'PC2_PARAMETER_NAMES',
    'PC2_TRUE_TERRAIN',
    'PC2RegressionSample',
    'accumulate_pc2_regressor',
    'accumulate_pc2_regressor_windowed',
    'pc2_acceleration_from_torque',
    'pc2_least_squares_identification',
    'pc2_local_regression_sample',
    'pc2_parameter_names',
    'pc2_regressor_metrics',
    'pc2_true_theta',
    'pc2_true_terrain_parameters',
    'pc2_window_regression_rows',
]
