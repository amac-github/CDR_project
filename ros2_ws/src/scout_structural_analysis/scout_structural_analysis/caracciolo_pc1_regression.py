# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Regression utilities for Caracciolo PC1 inertial-parameter identification.

This file builds the reduced-model regression used to identify

    theta_PC1 = [m, J_c]

from the torque-level Caracciolo reduced dynamics. Two complementary views are
implemented:

- a *local* pointwise regressor built at one state/input pair;
- an *interval-integral* regressor built from sampled trajectories over short
  time windows.

The interval-integral formulation is used to avoid relying on raw numerical
differentiation of measured ``eta1`` and ``eta2``.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_structural_analysis.identification_window_metrics import (
    excitation_metrics,
    sliding_window_slices,
    stack_window_rows,
)
from scout_structural_analysis.numerical_tools import RankToleranceConfig


@dataclass(frozen=True)
class PC1RegressionSample:
    """Container for one local PC1 regression sample ``phi theta = y``."""

    phi: np.ndarray
    y: np.ndarray
    eta_dot: np.ndarray
    signals: dict[str, float | np.ndarray]



def _cfg(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Load the default Caracciolo configuration when absent."""
    return load_config() if config is None else config



def pc1_true_theta(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the nominal PC1 parameter vector ``[m, J_c]``.

    Here ``J_c = m + I_z / d0^2`` is the composite inertial parameter used by
    the reduced torque-level Caracciolo model.
    """
    cfg = _cfg(config)
    d0 = float(cfg.physical.d0)
    return np.array([cfg.physical.mass, cfg.physical.mass + cfg.physical.inertia_z / (d0 * d0)], dtype=float)



def _state(state: np.ndarray) -> np.ndarray:
    """Validate and normalize a reduced Caracciolo state."""
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] != 5:
        raise ValueError("Caracciolo PC1 state must have 5 elements")
    return arr



def _tau(tau: np.ndarray) -> np.ndarray:
    """Validate and normalize a two-wheel torque command."""
    arr = np.asarray(tau, dtype=float).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError("Caracciolo PC1 torque input must have 2 elements")
    return arr



def pc1_acceleration_from_torque(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    m: float,
    J_c: float,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Evaluate the reduced acceleration ``[u1, u2]`` from torques and PC1 params.

    This is the forward reduced-model map used to synthesize the local
    regression sample:
    - ``u1`` is the longitudinal reduced acceleration channel;
    - ``u2`` is the yaw/lateral reduced acceleration channel.
    """
    cfg = _cfg(config)
    x = _state(state)
    command = _tau(tau)

    eta1 = float(x[3])
    eta2 = float(x[4])
    r = float(cfg.physical.wheel_radius)
    t = float(cfg.physical.track_half_width)
    d0 = float(cfg.physical.d0)
    m_eff = float(max(m, 1.0e-9))
    jc_eff = float(max(J_c, m_eff + 1.0e-9))

    s_tau = float(command[0] + command[1])
    d_tau = float(command[1] - command[0])

    u1 = s_tau / (r * m_eff) - (eta2 * eta2) / d0
    denominator = d0 * jc_eff
    u2 = (((t / r) * d_tau) + (m_eff * eta1 * eta2)) / max(denominator, 1.0e-9)
    return np.array([u1, u2], dtype=float)



def pc1_local_regression_sample(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> PC1RegressionSample:
    """Build the local two-equation PC1 regression at one state/input pair.

    The regression is organized as

        phi(x, u, eta_dot) * [m, J_c]^T = y(tau)

    where ``y`` is formed from common and differential torque combinations:
    ``s_tau = tau_L + tau_R`` and ``d_tau = tau_R - tau_L``.
    """
    cfg = _cfg(config)
    x = _state(state)
    command = _tau(tau)
    theta_true = pc1_true_theta(cfg)
    eta_dot = pc1_acceleration_from_torque(x, command, m=float(theta_true[0]), J_c=float(theta_true[1]), config=cfg)

    eta1 = float(x[3])
    eta2 = float(x[4])
    u1 = float(eta_dot[0])
    u2 = float(eta_dot[1])
    r = float(cfg.physical.wheel_radius)
    t = float(cfg.physical.track_half_width)
    d0 = float(cfg.physical.d0)

    phi = np.array(
        [
            [r * u1 + (r / d0) * eta2 * eta2, 0.0],
            [-(r / t) * eta1 * eta2, (r * d0 / t) * u2],
        ],
        dtype=float,
    )
    y = np.array([float(command[0] + command[1]), float(command[1] - command[0])], dtype=float)
    return PC1RegressionSample(
        phi=phi,
        y=y,
        eta_dot=eta_dot,
        signals={
            "eta1": eta1,
            "eta2": eta2,
            "u1": u1,
            "u2": u2,
            "s_tau": float(y[0]),
            "d_tau": float(y[1]),
        },
    )



def _trapezoid_integral(values: np.ndarray, dt: float) -> float:
    """Integrate a short sampled signal with the trapezoidal rule."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr[0] * dt)
    return float(0.5 * dt * np.sum(arr[:-1] + arr[1:]))



def pc1_window_regression_rows(
    measurement_history: dict[str, Any],
    inputs: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
) -> dict[str, Any]:
    """Build interval-integral PC1 regression rows from sampled trajectories.

    For each interval ``[t_k, t_{k+1}]`` the reduced equations are integrated,
    producing one 2x2 regressor block and one 2x1 right-hand side block. The
    stacked rows are later used for cumulative or sliding-window excitation and
    least-squares studies.
    """
    cfg = _cfg(config)
    times = np.asarray(measurement_history["times"], dtype=float).reshape(-1)
    states = np.asarray(measurement_history["outputs"], dtype=float)
    tau = np.asarray(inputs, dtype=float)
    if states.ndim != 2 or states.shape[1] != 5:
        raise ValueError("measurement_history outputs must have shape (N, 5)")
    if tau.ndim != 2 or tau.shape[1] != 2:
        raise ValueError("inputs must have shape (N, 2)")
    if states.shape[0] != tau.shape[0] or states.shape[0] != times.size:
        raise ValueError("measurement_history and inputs must have matching sample counts")

    r = float(cfg.physical.wheel_radius)
    t = float(cfg.physical.track_half_width)
    d0 = float(cfg.physical.d0)

    phi_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    row_times: list[float] = []
    signal_history: list[dict[str, float]] = []

    # Each adjacent sample pair defines one short interval-integral regression
    # row. This avoids explicit differentiation of eta1/eta2 from noisy data.
    for idx in range(max(0, times.size - 1)):
        dt = float(times[idx + 1] - times[idx])
        if dt <= 0.0:
            raise ValueError("times must be strictly increasing")

        s0 = states[idx, :]
        s1 = states[idx + 1, :]
        tau0 = tau[idx, :]
        tau1 = tau[idx + 1, :]

        delta_eta1 = float(s1[3] - s0[3])
        delta_eta2 = float(s1[4] - s0[4])
        int_eta2_sq = _trapezoid_integral(np.array([s0[4] * s0[4], s1[4] * s1[4]], dtype=float), dt)
        int_eta1_eta2 = _trapezoid_integral(np.array([s0[3] * s0[4], s1[3] * s1[4]], dtype=float), dt)
        int_s_tau = _trapezoid_integral(np.array([tau0[0] + tau0[1], tau1[0] + tau1[1]], dtype=float), dt)
        int_d_tau = _trapezoid_integral(np.array([tau0[1] - tau0[0], tau1[1] - tau1[0]], dtype=float), dt)

        # Interval-integral version of the local PC1 regression. Delta terms
        # replace accelerations, and integrated nonlinear couplings appear in
        # the regressor coefficients.
        phi_block = np.array(
            [
                [r * delta_eta1 + (r / d0) * int_eta2_sq, 0.0],
                [-(r / t) * int_eta1_eta2, (r * d0 / t) * delta_eta2],
            ],
            dtype=float,
        )
        y_block = np.array([int_s_tau, int_d_tau], dtype=float)
        phi_rows.append(phi_block)
        y_rows.append(y_block)
        row_times.append(float(0.5 * (times[idx] + times[idx + 1])))
        signal_history.append(
            {
                "dt": dt,
                "delta_eta1": delta_eta1,
                "delta_eta2": delta_eta2,
                "int_eta2_sq": int_eta2_sq,
                "int_eta1_eta2": int_eta1_eta2,
                "int_s_tau": int_s_tau,
                "int_d_tau": int_d_tau,
            }
        )

    phi = np.vstack(phi_rows) if phi_rows else np.zeros((0, 2), dtype=float)
    y = np.concatenate(y_rows) if y_rows else np.zeros(0, dtype=float)
    return {
        "phi_rows": phi_rows,
        "y_rows": y_rows,
        "phi": phi,
        "y": y,
        "row_times": np.asarray(row_times, dtype=float),
        "signal_history": signal_history,
    }



def pc1_regressor_metrics(phi: np.ndarray, *, rank_cfg: RankToleranceConfig | None = None) -> dict[str, float | int | list[float] | bool]:
    """Return excitation / conditioning metrics for a stacked PC1 regressor."""
    return excitation_metrics(np.asarray(phi, dtype=float), rank_cfg=rank_cfg)



def pc1_least_squares_identification(phi: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray | float | int]:
    """Solve the PC1 least-squares problem for one stacked regression."""
    phi_arr = np.asarray(phi, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    theta, residuals, rank, singular_values = np.linalg.lstsq(phi_arr, y_arr, rcond=None)
    return {
        "theta": theta,
        "residuals": residuals,
        "rank": int(rank),
        "singular_values": singular_values,
    }



def accumulate_pc1_regressor(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    *,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, Any]:
    """Stack local/interval rows and summarize the resulting PC1 regression."""
    phi = np.vstack([np.asarray(row, dtype=float) for row in phi_rows]) if phi_rows else np.zeros((0, 2), dtype=float)
    y = np.concatenate([np.asarray(row, dtype=float).reshape(-1) for row in y_rows]) if y_rows else np.zeros(0, dtype=float)
    metrics = pc1_regressor_metrics(phi, rank_cfg=rank_cfg)
    estimate = pc1_least_squares_identification(phi, y) if phi.shape[0] >= 2 else {
        "theta": np.zeros(2, dtype=float),
        "residuals": np.zeros(0, dtype=float),
        "rank": 0,
        "singular_values": np.zeros(0, dtype=float),
    }
    return {
        "phi": phi,
        "y": y,
        "rank": int(metrics["rank"]),
        "metrics": metrics,
        "estimate": estimate,
        "estimate_is_unique": bool(metrics["theta_ls_is_unique"]),
    }



def _window_progression(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    row_times: np.ndarray,
    *,
    window_kind: str,
    window_duration: float | None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, Any]:
    """Track excitation and LS estimates over cumulative or sliding windows."""
    times = np.asarray(row_times, dtype=float).reshape(-1)
    if times.size == 0:
        return {
            "times": [],
            "rank_progression": [],
            "sigma_min_progression": [],
            "lambda_min_progression": [],
            "final_rank": 0,
            "final_metrics": pc1_regressor_metrics(np.zeros((0, 2), dtype=float), rank_cfg=rank_cfg),
            "final_theta_ls": [0.0, 0.0],
            "final_theta_ls_is_unique": False,
        }

    dt_nominal = float(np.median(np.diff(times))) if times.size > 1 else 1.0
    # The same stacked rows can be read in two complementary ways:
    # - cumulative: keep adding evidence from the start of the trajectory;
    # - sliding: inspect local information content over a moving horizon.
    if str(window_kind).strip().lower() == "cumulative":
        slices = sliding_window_slices(times.size, window_kind="cumulative")
    else:
        size = max(1, int(round(float(window_duration or dt_nominal) / max(dt_nominal, 1.0e-9))))
        slices = sliding_window_slices(times.size, window_kind="sliding", window_size_samples=size)

    rank_progression: list[int] = []
    sigma_progression: list[float] = []
    lambda_progression: list[float] = []
    final_theta = np.zeros(2, dtype=float)
    final_metrics = pc1_regressor_metrics(np.zeros((0, 2), dtype=float), rank_cfg=rank_cfg)
    final_unique = False

    for start, stop in slices:
        phi, y = stack_window_rows(phi_rows, y_rows, start, stop)
        metrics = pc1_regressor_metrics(phi, rank_cfg=rank_cfg)
        estimate = pc1_least_squares_identification(phi, y)
        rank_progression.append(int(metrics["rank"]))
        sigma_progression.append(float(metrics["sigma_min"]))
        lambda_progression.append(float(metrics["lambda_min"]))
        final_theta = np.asarray(estimate["theta"], dtype=float)
        final_metrics = metrics
        final_unique = bool(metrics["theta_ls_is_unique"])

    return {
        "times": times.tolist(),
        "rank_progression": rank_progression,
        "sigma_min_progression": sigma_progression,
        "lambda_min_progression": lambda_progression,
        "final_rank": int(rank_progression[-1]),
        "final_metrics": final_metrics,
        "final_theta_ls": final_theta.tolist(),
        "final_theta_ls_is_unique": final_unique,
    }



def accumulate_pc1_regressor_windowed(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    row_times: np.ndarray,
    *,
    window_kind: str = "both",
    window_duration: float | None = 2.0,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, Any]:
    """Compute cumulative and/or sliding-window PC1 regression summaries."""
    kind = str(window_kind).strip().lower()
    report: dict[str, Any] = {}
    if kind in {"cumulative", "both"}:
        report["cumulative"] = _window_progression(
            phi_rows,
            y_rows,
            row_times,
            window_kind="cumulative",
            window_duration=window_duration,
            rank_cfg=rank_cfg,
        )
    if kind in {"sliding", "both"}:
        report["sliding"] = _window_progression(
            phi_rows,
            y_rows,
            row_times,
            window_kind="sliding",
            window_duration=window_duration,
            rank_cfg=rank_cfg,
        )
    if kind not in {"cumulative", "sliding", "both"}:
        raise ValueError("window_kind must be 'cumulative', 'sliding' or 'both'")
    return report
