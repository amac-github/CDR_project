#!/usr/bin/env python3
# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Diagnostic report generator for Trojnacki plant well-posedness checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
PACKAGE_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[4]

# Allow direct execution from the source tree without requiring installation.
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

# Force matplotlib to use a writable cache/config location in headless runs.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-trojnacki-plant-well-posedness")

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from scout_model_trojnacki import build_model, build_model_from_dict, default_parameter_path, load_parameter_dict
from scout_model_trojnacki.dynamics import RoverDynamics


THRESHOLDS = {
    # Near-zero-slip / near-zero-velocity regularity checks.
    "zero_crossing_residual": 1.0e-8,
    "zero_crossing_Fx": 0.05,
    "zero_crossing_Fy": 0.01,
    "zero_crossing_eps": 12.0,
    # Local continuity and time-step refinement checks.
    "continuity_amplification_max": 2.5e3,
    "dt_refinement_coarse_medium": 2.0e-3,
    "dt_refinement_medium_fine": 5.0e-4,
    "dt_refinement_coarse_fine": 2.5e-3,
    # Open-loop boundedness and solver activity limits.
    "scenario_max_state_abs": 80.0,
    "scenario_max_solver_residual": 1.0e-7,
    "scenario_max_solver_iterations": 6.0,
    "scenario_max_wheel_acc_abs": 1.2e3,
    "solver_map_max_residual": 1.0e-7,
    "solver_map_max_iterations": 6.0,
    "ripple_normalized_max": 0.02,
    # Parametric and local-linear-model sanity checks.
    "parameter_sensitivity_rel_delta": 0.10,
    "linearization_A_maxabs": 5.0e3,
    "linearization_B_maxabs": 1.0e2,
    "linearization_cond_max": 1.0e4,
}


BASE_SCENARIO_DURATIONS = {
    # Short nominal horizons used by the boundedness/open-loop sanity checks.
    "rest": 1.0,
    "common_mode": 1.0,
    "spin": 1.0,
    "mixed": 1.0,
}


def _ensure_dir(path: Path) -> Path:
    """Create an output directory if needed and return it unchanged."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_ready(value: Any) -> Any:
    """Convert numpy/path-heavy structures into JSON-serializable plain objects."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def _safe_positive(values: np.ndarray | list[float], floor: float = 1.0e-16) -> np.ndarray:
    """Clamp arrays away from zero so logarithmic plots remain well-defined."""
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=floor, posinf=floor, neginf=floor)
    return np.maximum(arr, floor)


def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save and close a matplotlib figure to avoid leaking figure handles."""
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _scenario_voltage(scenario_key: str, t: float) -> np.ndarray:
    """Built-in open-loop voltage profiles reused by the boundedness checks."""
    if scenario_key == "rest":
        return np.zeros(4, dtype=float)
    if scenario_key == "common_mode":
        return np.full(4, 24.0 if t >= 0.05 else 0.0, dtype=float)
    if scenario_key == "spin":
        if t < 0.05:
            return np.zeros(4, dtype=float)
        return np.array([18.0, -18.0, 18.0, -18.0], dtype=float)
    if scenario_key == "mixed":
        return np.array(
            [
                12.0 + 4.0 * np.sin(t),
                12.0 - 4.0 * np.sin(t),
                12.0 + 2.0 * np.sin(1.7 * t),
                12.0 - 2.0 * np.sin(1.7 * t),
            ],
            dtype=float,
        )
    raise ValueError(f"Unknown scenario key: {scenario_key}")


def _safe_snapshot(model: RoverDynamics, state: np.ndarray, voltage: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate one diagnostic snapshot while promoting runtime warnings to errors."""
    l_f, l_b, w_r, w_l = model.default_eq24_levers()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return model.audit_snapshot(
            state=state,
            u_i=voltage,
            x_C=0.0,
            y_C=0.0,
            l_f=l_f,
            l_b=l_b,
            w_r=w_r,
            w_l=w_l,
        )


def _safe_state_derivative(model: RoverDynamics, state: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    """Evaluate the state derivative under the same warning discipline as the report."""
    l_f, l_b, w_r, w_l = model.default_eq24_levers()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return model.state_derivative(
            state=state,
            u_i=voltage,
            x_C=0.0,
            y_C=0.0,
            l_f=l_f,
            l_b=l_b,
            w_r=w_r,
            w_l=w_l,
        )


def _rk4_step(model: RoverDynamics, state: np.ndarray, voltage: np.ndarray, dt: float) -> np.ndarray:
    """Advance the continuous-time plant one sample with classical RK4."""
    k1 = _safe_state_derivative(model, state, voltage)
    k2 = _safe_state_derivative(model, state + 0.5 * dt * k1, voltage)
    k3 = _safe_state_derivative(model, state + 0.5 * dt * k2, voltage)
    k4 = _safe_state_derivative(model, state + dt * k3, voltage)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _simulate_open_loop(
    scenario_key: str,
    duration: float,
    dt: float,
    parameter_path: Path,
) -> dict[str, np.ndarray | float]:
    """
    Run one of the built-in open-loop scenarios and capture only the quantities
    needed by the well-posedness checks and plots.
    """
    model = build_model(parameter_path)
    state = model.default_state()
    model.reset_runtime_state(state.copy())

    num_steps = int(np.round(duration / dt))
    time_log: list[float] = []
    state_log: list[np.ndarray] = []
    voltage_log: list[np.ndarray] = []
    residual_log: list[float] = []
    iteration_log: list[float] = []
    F_Aix_log: list[np.ndarray] = []
    F_Aiy_log: list[np.ndarray] = []
    F_Aiz_log: list[np.ndarray] = []
    epsilon_i_log: list[np.ndarray] = []

    for step_idx in range(num_steps + 1):
        t = step_idx * dt
        voltage = _scenario_voltage(scenario_key, t)
        snapshot = _safe_snapshot(model, state, voltage)

        # Log the current state before integration so the time stamps align with
        # the state/snapshot actually inspected.
        time_log.append(float(t))
        state_log.append(state.copy())
        voltage_log.append(voltage.copy())
        residual_log.append(float(np.linalg.norm(snapshot["solver_residual"])))
        iteration_log.append(float(snapshot["solver_iterations"]))
        F_Aix_log.append(np.asarray(snapshot["F_Aix"], dtype=float))
        F_Aiy_log.append(np.asarray(snapshot["F_Aiy"], dtype=float))
        F_Aiz_log.append(np.asarray(snapshot["F_Aiz"], dtype=float))
        epsilon_i_log.append(np.asarray(snapshot["epsilon_i"], dtype=float))

        if step_idx < num_steps:
            state = _rk4_step(model, state, voltage, dt)

    state_arr = np.asarray(state_log, dtype=float)
    result: dict[str, np.ndarray | float] = {
        "time": np.asarray(time_log, dtype=float),
        "state": state_arr,
        "voltage": np.asarray(voltage_log, dtype=float),
        "solver_residual_norm": np.asarray(residual_log, dtype=float),
        "solver_iterations": np.asarray(iteration_log, dtype=float),
        "F_Aix": np.asarray(F_Aix_log, dtype=float),
        "F_Aiy": np.asarray(F_Aiy_log, dtype=float),
        "F_Aiz": np.asarray(F_Aiz_log, dtype=float),
        "epsilon_i": np.asarray(epsilon_i_log, dtype=float),
        "final_state": state_arr[-1].copy(),
        "max_state_abs": float(np.max(np.abs(state_arr))),
        "max_solver_residual": float(np.max(residual_log)),
        "max_solver_iterations": float(np.max(iteration_log)),
        "max_wheel_acc_abs": float(np.max(np.abs(np.asarray(epsilon_i_log, dtype=float)))),
    }
    return result


def _scenario_summary(result: dict[str, np.ndarray | float]) -> dict[str, float]:
    """Collapse a scenario trace into compact peak/final metrics."""
    state = np.asarray(result["state"], dtype=float)
    pose = state[:, 0:3]
    body = state[:, 3:6]
    return {
        "max_state_abs": float(result["max_state_abs"]),
        "max_solver_residual": float(result["max_solver_residual"]),
        "max_solver_iterations": float(result["max_solver_iterations"]),
        "max_wheel_acc_abs": float(result["max_wheel_acc_abs"]),
        "peak_body_speed": float(np.max(np.linalg.norm(body[:, 0:2], axis=1))),
        "peak_yaw_rate": float(np.max(np.abs(body[:, 2]))),
        "final_x": float(pose[-1, 0]),
        "final_y": float(pose[-1, 1]),
        "final_yaw_deg": float(np.rad2deg(pose[-1, 2])),
    }


def _normalized_ripple(values: np.ndarray) -> float:
    """Simple amplitude-free ripple score based on mean step-to-step variation."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.shape[0] < 2:
        return 0.0
    diff_mean = float(np.mean(np.abs(np.diff(values, axis=0))))
    mean_abs = float(np.mean(np.abs(values)))
    return diff_mean / max(mean_abs, 1.0e-12)


def _metric_status(condition: bool) -> str:
    """Map boolean pass/fail checks into manifest-friendly strings."""
    return "pass" if condition else "fail"


def _run_zero_crossing_sweep(model: RoverDynamics) -> dict[str, Any]:
    """
    Probe the plant near tiny velocities/slips to see whether residuals, tire
    forces and wheel accelerations remain tame around sign changes.
    """
    sweep = np.linspace(-1.0e-3, 1.0e-3, 81)
    residual_norm = np.zeros_like(sweep)
    max_abs_F_Aix = np.zeros_like(sweep)
    max_abs_F_Aiy = np.zeros_like(sweep)
    max_abs_epsilon_i = np.zeros_like(sweep)

    for idx, value in enumerate(sweep):
        state = np.zeros(14, dtype=float)
        # Small coupled perturbation in body and wheel motion intended to stress
        # the zero-slip / zero-crossing regularization branch.
        state[3] = value
        state[4] = -0.5 * value
        state[5] = value
        state[6:10] = np.array([value, -value, value, -value], dtype=float) / model.wheel.r_i

        snapshot = _safe_snapshot(model, state, np.zeros(4, dtype=float))
        residual_norm[idx] = float(np.linalg.norm(snapshot["solver_residual"]))
        max_abs_F_Aix[idx] = float(np.max(np.abs(snapshot["F_Aix"])))
        max_abs_F_Aiy[idx] = float(np.max(np.abs(snapshot["F_Aiy"])))
        max_abs_epsilon_i[idx] = float(np.max(np.abs(snapshot["epsilon_i"])))

    summary = {
        "max_residual": float(np.max(residual_norm)),
        "max_abs_F_Aix": float(np.max(max_abs_F_Aix)),
        "max_abs_F_Aiy": float(np.max(max_abs_F_Aiy)),
        "max_abs_epsilon_i": float(np.max(max_abs_epsilon_i)),
        "status": _metric_status(
            float(np.max(residual_norm)) < THRESHOLDS["zero_crossing_residual"]
            and float(np.max(max_abs_F_Aix)) < THRESHOLDS["zero_crossing_Fx"]
            and float(np.max(max_abs_F_Aiy)) < THRESHOLDS["zero_crossing_Fy"]
            and float(np.max(max_abs_epsilon_i)) < THRESHOLDS["zero_crossing_eps"]
        ),
    }

    return {
        "sweep_value": sweep,
        "solver_residual_norm": residual_norm,
        "max_abs_F_Aix": max_abs_F_Aix,
        "max_abs_F_Aiy": max_abs_F_Aiy,
        "max_abs_epsilon_i": max_abs_epsilon_i,
        "summary": summary,
    }


def _run_local_continuity(model: RoverDynamics, samples: int, seed: int) -> dict[str, Any]:
    """
    Estimate a local Lipschitz-like amplification factor by applying tiny random
    perturbations in state and input and measuring the derivative response.
    """
    rng = np.random.default_rng(seed)
    ratios = np.zeros(samples, dtype=float)

    for idx in range(samples):
        state = np.zeros(14, dtype=float)
        state[2] = rng.uniform(-0.5, 0.5)
        state[3:6] = rng.uniform([-1.0, -0.5, -1.5], [1.0, 0.5, 1.5])
        state[6:10] = rng.uniform(-10.0, 10.0, size=4)
        state[10:14] = rng.uniform(-2.0, 2.0, size=4)
        voltage = rng.uniform(-18.0, 18.0, size=4)

        f_0 = _safe_state_derivative(model, state, voltage)

        d_state = rng.normal(size=14)
        d_state /= np.linalg.norm(d_state)
        d_state *= 1.0e-5

        d_voltage = rng.normal(size=4)
        d_voltage /= np.linalg.norm(d_voltage)
        d_voltage *= 1.0e-5

        f_1 = _safe_state_derivative(model, state + d_state, voltage + d_voltage)
        delta_input = np.linalg.norm(np.concatenate([d_state, d_voltage]))
        ratios[idx] = float(np.linalg.norm(f_1 - f_0) / delta_input)

    summary = {
        "min_ratio": float(np.min(ratios)),
        "mean_ratio": float(np.mean(ratios)),
        "max_ratio": float(np.max(ratios)),
        "status": _metric_status(float(np.max(ratios)) < THRESHOLDS["continuity_amplification_max"]),
    }
    return {"amplification_ratio": ratios, "summary": summary}


def _run_common_mode_symmetry(common_mode_result: dict[str, np.ndarray | float]) -> dict[str, Any]:
    """
    Check that a perfectly symmetric launch does not create left-right mismatch,
    lateral drift or spurious yaw motion.
    """
    state = np.asarray(common_mode_result["state"], dtype=float)
    F_Aiz = np.asarray(common_mode_result["F_Aiz"], dtype=float)
    F_Aix = np.asarray(common_mode_result["F_Aix"], dtype=float)
    F_Aiy = np.asarray(common_mode_result["F_Aiy"], dtype=float)

    metrics = {
        "omega_lr_diff": np.maximum(np.abs(state[:, 6] - state[:, 7]), np.abs(state[:, 8] - state[:, 9])),
        "current_lr_diff": np.maximum(np.abs(state[:, 10] - state[:, 11]), np.abs(state[:, 12] - state[:, 13])),
        "F_Aiz_lr_diff": np.maximum(np.abs(F_Aiz[:, 0] - F_Aiz[:, 1]), np.abs(F_Aiz[:, 2] - F_Aiz[:, 3])),
        "F_Aix_lr_diff": np.maximum(np.abs(F_Aix[:, 0] - F_Aix[:, 1]), np.abs(F_Aix[:, 2] - F_Aix[:, 3])),
        "F_Aiy_pair_sum": np.maximum(np.abs(F_Aiy[:, 0] + F_Aiy[:, 1]), np.abs(F_Aiy[:, 2] + F_Aiy[:, 3])),
        "v_Ry_abs": np.abs(state[:, 4]),
        "omega_0z_abs": np.abs(state[:, 5]),
    }

    summary = {
        key: float(np.max(values))
        for key, values in metrics.items()
    }
    summary["status"] = _metric_status(
        summary["omega_lr_diff"] < 1.0e-12
        and summary["current_lr_diff"] < 1.0e-12
        and summary["F_Aiz_lr_diff"] < 1.0e-12
        and summary["F_Aix_lr_diff"] < 1.0e-12
        and summary["F_Aiy_pair_sum"] < 1.0e-10
        and summary["v_Ry_abs"] < 1.0e-10
        and summary["omega_0z_abs"] < 1.0e-10
    )
    metrics["summary"] = summary
    return metrics


def _run_dt_refinement(parameter_path: Path, duration: float, dt_base: float) -> dict[str, Any]:
    """
    Compare the common-mode final state under three time steps to verify that the
    integration error decreases in a controlled way.
    """
    dt_values = (dt_base, 0.5 * dt_base, 0.25 * dt_base)
    final_state: dict[str, np.ndarray] = {}

    for dt in dt_values:
        result = _simulate_open_loop("common_mode", duration, dt, parameter_path)
        final_state[f"{dt:.4f}"] = np.asarray(result["final_state"], dtype=float)

    key_coarse = f"{dt_values[0]:.4f}"
    key_medium = f"{dt_values[1]:.4f}"
    key_fine = f"{dt_values[2]:.4f}"

    coarse_medium = float(np.linalg.norm(final_state[key_coarse][:10] - final_state[key_medium][:10]))
    medium_fine = float(np.linalg.norm(final_state[key_medium][:10] - final_state[key_fine][:10]))
    coarse_fine = float(np.linalg.norm(final_state[key_coarse][:10] - final_state[key_fine][:10]))

    summary = {
        "coarse_medium_delta": coarse_medium,
        "medium_fine_delta": medium_fine,
        "coarse_fine_delta": coarse_fine,
        "status": _metric_status(
            coarse_medium < THRESHOLDS["dt_refinement_coarse_medium"]
            and medium_fine < THRESHOLDS["dt_refinement_medium_fine"]
            and coarse_fine < THRESHOLDS["dt_refinement_coarse_fine"]
        ),
    }

    return {"final_state": final_state, "summary": summary}


def _run_solver_robustness_map(model: RoverDynamics, samples: int, seed: int) -> dict[str, Any]:
    """
    Randomly sample planar contact situations and inspect convergence behavior of
    the internal planar contact solver.
    """
    rng = np.random.default_rng(seed)
    residual_norm = np.zeros(samples, dtype=float)
    iterations = np.zeros(samples, dtype=float)
    converged = np.zeros(samples, dtype=float)
    max_abs_lambda = np.zeros(samples, dtype=float)
    max_abs_alpha_deg = np.zeros(samples, dtype=float)

    for idx in range(samples):
        # Sample body twist first, then derive wheel-center velocities and slip
        # quantities passed into the planar contact closure.
        R_qdot = np.array(
            [
                rng.uniform(-2.0, 2.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-2.0, 2.0),
            ],
            dtype=float,
        )
        R_v_Ai = model.kinematics.R_v_Ai(R_qdot)
        omega_i = rng.uniform(-18.0, 18.0, size=4)
        lambda_i = model.kinematics.lambda_i(R_v_Ai, omega_i)
        alpha_i = model.kinematics.alpha_i(R_v_Ai)
        contact = model.solve_planar_contact(
            lambda_i=lambda_i,
            alpha_i=alpha_i,
            v_Aix=R_v_Ai[:, 0],
            R_v_Ai=R_v_Ai,
            omega_i=omega_i,
        )
        residual_norm[idx] = float(np.linalg.norm(contact.residual))
        iterations[idx] = float(contact.iterations)
        converged[idx] = float(bool(contact.converged))
        max_abs_lambda[idx] = float(np.max(np.abs(contact.lambda_i_eff)))
        max_abs_alpha_deg[idx] = float(np.max(np.abs(np.rad2deg(contact.alpha_i_eff))))

    summary = {
        "converged_fraction": float(np.mean(converged)),
        "max_iterations": float(np.max(iterations)),
        "mean_iterations": float(np.mean(iterations)),
        "max_residual": float(np.max(residual_norm)),
        "status": _metric_status(
            float(np.mean(converged)) == 1.0
            and float(np.max(iterations)) <= THRESHOLDS["solver_map_max_iterations"]
            and float(np.max(residual_norm)) < THRESHOLDS["solver_map_max_residual"]
        ),
    }
    return {
        "residual_norm": residual_norm,
        "iterations": iterations,
        "converged": converged,
        "max_abs_lambda": max_abs_lambda,
        "max_abs_alpha_deg": max_abs_alpha_deg,
        "summary": summary,
    }


def _run_parameter_sensitivity(model: RoverDynamics) -> dict[str, Any]:
    """
    Measure how much the local state derivative changes when selected physical
    parameters are perturbed by +/-10%.
    """
    state = np.zeros(14, dtype=float)
    state[3:6] = np.array([1.0, 0.1, 0.4], dtype=float)
    state[6:10] = np.array([8.0, 7.5, 8.2, 7.7], dtype=float)
    state[10:14] = np.array([2.0, 2.1, 1.9, 2.05], dtype=float)
    voltage = np.full(4, 12.0, dtype=float)

    base_derivative = _safe_state_derivative(model, state, voltage)
    base_norm = float(np.linalg.norm(base_derivative))
    variations = [
        ("dugoff", "C_a_N"),
        ("dugoff", "C_b_N"),
        ("dugoff", "mu_0"),
        ("platform", "k_r_N_per_m"),
        ("drive_unit", "R_a_ohm"),
        ("drive_unit", "k_t_N_m_per_A"),
    ]

    labels: list[str] = []
    relative_delta: list[float] = []

    for section, field in variations:
        for scale in (0.9, 1.1):
            # Reload the nominal YAML each time so perturbations stay isolated.
            parameters = load_parameter_dict()
            parameters[section][field] *= scale
            varied_model = build_model_from_dict(parameters)
            varied_derivative = _safe_state_derivative(varied_model, state, voltage)
            labels.append(f"{field}:{scale:.1f}x")
            relative_delta.append(float(np.linalg.norm(varied_derivative - base_derivative) / base_norm))

    relative_delta_arr = np.asarray(relative_delta, dtype=float)
    summary = {
        "max_relative_delta": float(np.max(relative_delta_arr)),
        "mean_relative_delta": float(np.mean(relative_delta_arr)),
        "status": _metric_status(float(np.max(relative_delta_arr)) < THRESHOLDS["parameter_sensitivity_rel_delta"]),
    }

    return {
        "label": np.asarray(labels, dtype=object),
        "relative_delta": relative_delta_arr,
        "summary": summary,
    }


def _run_linearization_diagnostics(model: RoverDynamics) -> dict[str, Any]:
    """
    Build finite-difference local A and B matrices around one operating point
    and verify they are finite, reasonably scaled, and input-full-rank.
    """
    state = np.zeros(14, dtype=float)
    state[3:6] = np.array([1.0, 0.1, 0.4], dtype=float)
    state[6:10] = np.array([8.0, 7.5, 8.2, 7.7], dtype=float)
    state[10:14] = np.array([2.0, 2.1, 1.9, 2.05], dtype=float)
    voltage = np.full(4, 12.0, dtype=float)
    f_0 = _safe_state_derivative(model, state, voltage)

    A = np.zeros((14, 14), dtype=float)
    B = np.zeros((14, 4), dtype=float)

    # Forward finite differences in state coordinates.
    for j in range(14):
        step = 1.0e-6 * max(1.0, abs(state[j]))
        state_trial = state.copy()
        state_trial[j] += step
        A[:, j] = (_safe_state_derivative(model, state_trial, voltage) - f_0) / step

    # Forward finite differences in input coordinates.
    for j in range(4):
        step = 1.0e-6 * max(1.0, abs(voltage[j]))
        voltage_trial = voltage.copy()
        voltage_trial[j] += step
        B[:, j] = (_safe_state_derivative(model, state, voltage_trial) - f_0) / step

    BtB = B.T @ B
    singular_values_B = np.linalg.svd(B, compute_uv=False)

    summary = {
        "A_finite": bool(np.all(np.isfinite(A))),
        "B_finite": bool(np.all(np.isfinite(B))),
        "A_max_abs": float(np.max(np.abs(A))),
        "B_max_abs": float(np.max(np.abs(B))),
        "B_rank": int(np.linalg.matrix_rank(B)),
        "BtB_condition": float(np.linalg.cond(BtB)),
        "status": _metric_status(
            bool(np.all(np.isfinite(A)))
            and bool(np.all(np.isfinite(B)))
            and float(np.max(np.abs(A))) < THRESHOLDS["linearization_A_maxabs"]
            and float(np.max(np.abs(B))) < THRESHOLDS["linearization_B_maxabs"]
            and int(np.linalg.matrix_rank(B)) == 4
            and float(np.linalg.cond(BtB)) < THRESHOLDS["linearization_cond_max"]
        ),
    }

    return {
        "A": A,
        "B": B,
        "singular_values_B": singular_values_B,
        "summary": summary,
    }


def _run_boundedness_checks(
    parameter_path: Path,
    duration_scale: float,
    dt: float,
) -> dict[str, Any]:
    """
    Execute a small catalog of open-loop scenarios and ensure the plant remains
    numerically and physically bounded under those excitations.
    """
    scenario_results: dict[str, dict[str, np.ndarray | float]] = {}
    scenario_summary: dict[str, dict[str, float]] = {}

    for scenario_key, base_duration in BASE_SCENARIO_DURATIONS.items():
        result = _simulate_open_loop(scenario_key, base_duration * duration_scale, dt, parameter_path)
        scenario_results[scenario_key] = result
        scenario_summary[scenario_key] = _scenario_summary(result)

    status = _metric_status(
        all(
            summary["max_state_abs"] < THRESHOLDS["scenario_max_state_abs"]
            and summary["max_solver_residual"] < THRESHOLDS["scenario_max_solver_residual"]
            and summary["max_solver_iterations"] <= THRESHOLDS["scenario_max_solver_iterations"]
            and summary["max_wheel_acc_abs"] < THRESHOLDS["scenario_max_wheel_acc_abs"]
            for summary in scenario_summary.values()
        )
    )

    return {
        "scenario_results": scenario_results,
        "scenario_summary": scenario_summary,
        "summary": {"status": status},
    }


def _run_ripple_analysis(common_mode_result: dict[str, np.ndarray | float]) -> dict[str, Any]:
    """
    Inspect the last part of the common-mode launch to detect persistent
    high-frequency chatter in wheel acceleration or longitudinal force.
    """
    time = np.asarray(common_mode_result["time"], dtype=float)
    epsilon_i = np.asarray(common_mode_result["epsilon_i"], dtype=float)
    F_Aix = np.asarray(common_mode_result["F_Aix"], dtype=float)

    # Only the settled tail is analyzed, not the initial launch transient.
    tail_start = float(time[-1] * 0.60)
    tail_mask = time >= tail_start

    ripple_eps = _normalized_ripple(epsilon_i[tail_mask])
    ripple_fx = _normalized_ripple(F_Aix[tail_mask])

    summary = {
        "tail_start_s": tail_start,
        "normalized_ripple_epsilon_i": ripple_eps,
        "normalized_ripple_F_Aix": ripple_fx,
        "status": _metric_status(
            ripple_eps < THRESHOLDS["ripple_normalized_max"]
            and ripple_fx < THRESHOLDS["ripple_normalized_max"]
        ),
    }
    return {
        "tail_mask": tail_mask.astype(float),
        "tail_time": time[tail_mask],
        "tail_epsilon_i": epsilon_i[tail_mask],
        "tail_F_Aix": F_Aix[tail_mask],
        "summary": summary,
    }


def _plot_zero_crossing(results: dict[str, Any], out_dir: Path) -> str:
    """Plot the near-zero-crossing regularity sweep against its acceptance thresholds."""
    x = np.asarray(results["sweep_value"], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

    axes[0, 0].plot(x, _safe_positive(results["solver_residual_norm"]), color="tab:red", linewidth=1.8)
    axes[0, 0].axhline(THRESHOLDS["zero_crossing_residual"], color="black", linestyle="--", linewidth=1.0)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Solver residual near zero crossing")
    axes[0, 0].set_ylabel("||residual||")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(x, results["max_abs_F_Aix"], label="max |F_Aix|")
    axes[0, 1].axhline(THRESHOLDS["zero_crossing_Fx"], color="black", linestyle="--", linewidth=1.0)
    axes[0, 1].set_title("Longitudinal force near zero crossing")
    axes[0, 1].set_ylabel("N")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(x, results["max_abs_F_Aiy"], label="max |F_Aiy|", color="tab:orange")
    axes[1, 0].axhline(THRESHOLDS["zero_crossing_Fy"], color="black", linestyle="--", linewidth=1.0)
    axes[1, 0].set_title("Lateral force near zero crossing")
    axes[1, 0].set_xlabel("zero-crossing sweep value")
    axes[1, 0].set_ylabel("N")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(x, results["max_abs_epsilon_i"], label="max |epsilon_i|", color="tab:green")
    axes[1, 1].axhline(THRESHOLDS["zero_crossing_eps"], color="black", linestyle="--", linewidth=1.0)
    axes[1, 1].set_title("Wheel angular acceleration near zero crossing")
    axes[1, 1].set_xlabel("zero-crossing sweep value")
    axes[1, 1].set_ylabel("rad/s^2")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    fig.suptitle("Plant Well-Posedness: zero crossing and quasi-singularity sweep")
    fig.tight_layout()
    out_path = out_dir / "00_zero_crossing_sweep.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_local_continuity(results: dict[str, Any], out_dir: Path) -> str:
    """Plot the distribution of local continuity amplification ratios."""
    ratios = np.asarray(results["amplification_ratio"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].hist(ratios, bins=20, color="tab:blue", alpha=0.85)
    axes[0].axvline(THRESHOLDS["continuity_amplification_max"], color="black", linestyle="--", linewidth=1.0)
    axes[0].set_title("Amplification ratio histogram")
    axes[0].set_xlabel("||df|| / ||d[x,u]||")
    axes[0].set_ylabel("count")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(np.sort(ratios), color="tab:purple", linewidth=1.8)
    axes[1].axhline(THRESHOLDS["continuity_amplification_max"], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title("Sorted amplification ratios")
    axes[1].set_xlabel("sample index")
    axes[1].set_ylabel("ratio")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Plant Well-Posedness: local continuity under tiny perturbations")
    fig.tight_layout()
    out_path = out_dir / "01_local_continuity.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_common_mode_symmetry(result: dict[str, Any], time: np.ndarray, out_dir: Path) -> str:
    """Plot symmetry-error channels for the common-mode launch scenario."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)

    axes[0, 0].plot(time, _safe_positive(result["omega_lr_diff"]), label="wheel speed LR diff")
    axes[0, 0].plot(time, _safe_positive(result["current_lr_diff"]), label="current LR diff")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Actuator left-right symmetry errors")
    axes[0, 0].set_ylabel("absolute error")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[0, 1].plot(time, _safe_positive(result["F_Aiz_lr_diff"]), label="F_Aiz LR diff")
    axes[0, 1].plot(time, _safe_positive(result["F_Aix_lr_diff"]), label="F_Aix LR diff")
    axes[0, 1].plot(time, _safe_positive(result["F_Aiy_pair_sum"]), label="F_Aiy pair sum")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Contact-force symmetry errors")
    axes[0, 1].set_ylabel("absolute error")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(time, _safe_positive(result["v_Ry_abs"]), label="|v_Ry|", color="tab:green")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Spurious lateral velocity in common-mode launch")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].set_ylabel("|v_Ry|")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(time, _safe_positive(result["omega_0z_abs"]), label="|omega_0z|", color="tab:red")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_title("Spurious yaw rate in common-mode launch")
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].set_ylabel("|omega_0z|")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    fig.suptitle("Plant Well-Posedness: common-mode symmetry preservation")
    fig.tight_layout()
    out_path = out_dir / "02_common_mode_symmetry.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_dt_refinement(results: dict[str, Any], out_dir: Path) -> str:
    """Plot final-state convergence trends under time-step refinement."""
    labels = list(results["final_state"].keys())
    x = np.arange(len(labels), dtype=float)
    final_x = [results["final_state"][label][0] for label in labels]
    final_vx = [results["final_state"][label][3] for label in labels]
    pairwise = [
        results["summary"]["coarse_medium_delta"],
        results["summary"]["medium_fine_delta"],
        results["summary"]["coarse_fine_delta"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].plot(x, final_x, marker="o", label="final x")
    axes[0].plot(x, final_vx, marker="s", label="final v_Rx")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_title("Common-mode final state vs dt")
    axes[0].set_xlabel("integration step [s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    pair_labels = ["0.002-0.001", "0.001-0.0005", "0.002-0.0005"]
    axes[1].bar(np.arange(3), pairwise, color=["tab:blue", "tab:green", "tab:orange"])
    axes[1].axhline(THRESHOLDS["dt_refinement_coarse_medium"], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(np.arange(3))
    axes[1].set_xticklabels(pair_labels, rotation=15, ha="right")
    axes[1].set_title("Pairwise final-state deltas")
    axes[1].set_ylabel("||delta final_state[:10]||")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Plant Well-Posedness: time-step refinement consistency")
    fig.tight_layout()
    out_path = out_dir / "03_dt_refinement.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_boundedness_summary(scenario_summary: dict[str, dict[str, float]], out_dir: Path) -> str:
    """Plot compact cross-scenario boundedness and severity metrics."""
    labels = list(scenario_summary.keys())
    x = np.arange(len(labels), dtype=float)
    width = 0.2

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].bar(x, [scenario_summary[key]["max_state_abs"] for key in labels], color="tab:blue")
    axes[0, 0].axhline(THRESHOLDS["scenario_max_state_abs"], color="black", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title("Maximum absolute state")
    axes[0, 0].grid(True, axis="y", alpha=0.3)

    axes[0, 1].bar(x, _safe_positive([scenario_summary[key]["max_solver_residual"] for key in labels]), color="tab:red")
    axes[0, 1].axhline(THRESHOLDS["scenario_max_solver_residual"], color="black", linestyle="--", linewidth=1.0)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Maximum solver residual")
    axes[0, 1].grid(True, axis="y", alpha=0.3)

    axes[1, 0].bar(x - width / 2.0, [scenario_summary[key]["max_solver_iterations"] for key in labels], width=width, label="max solver iter")
    axes[1, 0].bar(x + width / 2.0, [scenario_summary[key]["max_wheel_acc_abs"] for key in labels], width=width, label="max |epsilon_i|")
    axes[1, 0].axhline(THRESHOLDS["scenario_max_solver_iterations"], color="black", linestyle="--", linewidth=1.0)
    axes[1, 0].set_title("Iterations and wheel accelerations")
    axes[1, 0].grid(True, axis="y", alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[1, 1].bar(x - width, [scenario_summary[key]["peak_body_speed"] for key in labels], width=width, label="peak body speed")
    axes[1, 1].bar(x, [scenario_summary[key]["peak_yaw_rate"] for key in labels], width=width, label="peak yaw rate")
    axes[1, 1].bar(x + width, [scenario_summary[key]["final_yaw_deg"] for key in labels], width=width, label="final yaw [deg]")
    axes[1, 1].set_title("Motion severity by scenario")
    axes[1, 1].grid(True, axis="y", alpha=0.3)
    axes[1, 1].legend(loc="best")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")

    fig.suptitle("Plant Well-Posedness: boundedness and scenario sanity checks")
    fig.tight_layout()
    out_path = out_dir / "04_boundedness_summary.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_solver_robustness(results: dict[str, Any], out_dir: Path) -> str:
    """Plot convergence statistics of the random planar contact solver map."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    axes[0].hist(results["iterations"], bins=np.arange(0.5, np.max(results["iterations"]) + 1.5, 1.0), color="tab:blue", alpha=0.85)
    axes[0].axvline(THRESHOLDS["solver_map_max_iterations"], color="black", linestyle="--", linewidth=1.0)
    axes[0].set_title("Solver iteration histogram")
    axes[0].set_xlabel("iterations")
    axes[0].set_ylabel("count")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(_safe_positive(results["residual_norm"]), bins=20, color="tab:red", alpha=0.85)
    axes[1].axvline(THRESHOLDS["solver_map_max_residual"], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xscale("log")
    axes[1].set_title("Solver residual histogram")
    axes[1].set_xlabel("||residual||")
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(results["max_abs_lambda"], results["iterations"], c=results["max_abs_alpha_deg"], cmap="viridis", s=20)
    axes[2].set_title("Iterations vs |lambda|, colored by |alpha|")
    axes[2].set_xlabel("max |lambda_eff|")
    axes[2].set_ylabel("iterations")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Plant Well-Posedness: planar contact solver robustness")
    fig.tight_layout()
    out_path = out_dir / "05_solver_robustness.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_ripple(results: dict[str, Any], out_dir: Path) -> str:
    """Plot tail-region wheel accelerations and longitudinal forces used in the chatter check."""
    time = np.asarray(results["tail_time"], dtype=float)
    epsilon_i = np.asarray(results["tail_epsilon_i"], dtype=float)
    F_Aix = np.asarray(results["tail_F_Aix"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    for idx in range(4):
        axes[0].plot(time, epsilon_i[:, idx], linewidth=1.4)
        axes[1].plot(time, F_Aix[:, idx], linewidth=1.4)

    axes[0].set_title(
        f"Tail wheel accelerations\nnormalized ripple={results['summary']['normalized_ripple_epsilon_i']:.4f}"
    )
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("epsilon_i [rad/s^2]")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title(
        f"Tail longitudinal forces\nnormalized ripple={results['summary']['normalized_ripple_F_Aix']:.4f}"
    )
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("F_Aix [N]")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Plant Well-Posedness: tail ripple check in common-mode launch")
    fig.tight_layout()
    out_path = out_dir / "06_tail_ripple.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_parameter_sensitivity(results: dict[str, Any], out_dir: Path) -> str:
    """Plot the derivative sensitivity induced by +/-10% parameter perturbations."""
    labels = list(results["label"])
    values = np.asarray(results["relative_delta"], dtype=float)
    x = np.arange(len(labels), dtype=float)

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(x, values, color="tab:olive")
    ax.axhline(THRESHOLDS["parameter_sensitivity_rel_delta"], color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("Relative change in state derivative under +/-10% parameter perturbations")
    ax.set_ylabel("||f_varied - f_base|| / ||f_base||")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Plant Well-Posedness: local parameter sensitivity")
    fig.tight_layout()
    out_path = out_dir / "07_parameter_sensitivity.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_linearization(results: dict[str, Any], out_dir: Path) -> str:
    """Plot heatmaps of local A/B magnitudes and the singular values of B."""
    A = np.asarray(results["A"], dtype=float)
    B = np.asarray(results["B"], dtype=float)
    singular_values_B = np.asarray(results["singular_values_B"], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    im_a = axes[0].imshow(np.log10(np.abs(A) + 1.0e-12), aspect="auto", cmap="magma")
    axes[0].set_title("log10(|A|)")
    axes[0].set_xlabel("state column")
    axes[0].set_ylabel("derivative row")
    fig.colorbar(im_a, ax=axes[0], fraction=0.046, pad=0.04)

    im_b = axes[1].imshow(np.log10(np.abs(B) + 1.0e-12), aspect="auto", cmap="viridis")
    axes[1].set_title("log10(|B|)")
    axes[1].set_xlabel("input column")
    axes[1].set_ylabel("derivative row")
    fig.colorbar(im_b, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].bar(np.arange(len(singular_values_B)), singular_values_B, color="tab:cyan")
    axes[2].set_title("Singular values of B")
    axes[2].set_xlabel("index")
    axes[2].set_ylabel("sigma_i")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Plant Well-Posedness: local linearization diagnostics")
    fig.tight_layout()
    out_path = out_dir / "08_linearization_diagnostics.png"
    _save_figure(fig, out_path)
    return out_path.name


def _write_report(
    out_dir: Path,
    args: argparse.Namespace,
    manifest: dict[str, Any],
) -> Path:
    """Write the human-readable markdown summary of the well-posedness campaign."""
    report = [
        "# Trojnacki Plant Well-Posedness Report",
        "",
        f"- Output directory: `{out_dir}`",
        f"- Parameter file: `{manifest['parameter_file']}`",
        f"- Base integration step: `{args.dt:.4f} s`",
        f"- Duration scale: `{args.duration_scale:.3f}`",
        f"- Continuity samples: `{args.continuity_samples}`",
        f"- Solver robustness samples: `{args.solver_samples}`",
        "",
        "## Overall Status",
        "",
    ]

    statuses = []
    for key, section in manifest["analysis"].items():
        statuses.append((key, section["summary"]["status"]))
    for key, status in statuses:
        report.append(f"- `{key}`: `{status}`")

    report.extend(["", "## Key Metrics", ""])

    for key, section in manifest["analysis"].items():
        report.append(f"### {key}")
        report.append("")
        for metric_key, metric_value in section["summary"].items():
            report.append(f"- `{metric_key}`: `{metric_value}`")
        report.append("")

    report.extend(["## Figures", ""])
    for figure in manifest["figures"]:
        report.append(f"- `{figure}`")

    report_path = out_dir / "README.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    """Define the command-line interface for the well-posedness report generator."""
    parser = argparse.ArgumentParser(description="Generate a plant well-posedness diagnostic report for the Trojnacki Scout model.")
    default_params = default_parameter_path()
    parser.add_argument(
        "--params",
        type=Path,
        default=default_params,
        help=f"Trojnacki parameter YAML file. Default: {default_params}",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "ros2_ws" / "analysis_out" / "trojnacki_plant_well_posedness",
        help="Directory where report artifacts are saved.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.002,
        help="Base integration step for scenario simulations.",
    )
    parser.add_argument(
        "--duration-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to the base scenario durations.",
    )
    parser.add_argument(
        "--continuity-samples",
        type=int,
        default=40,
        help="Number of random local continuity samples.",
    )
    parser.add_argument(
        "--solver-samples",
        type=int,
        default=120,
        help="Number of random solver-robustness samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for continuity and solver-robustness sweeps.",
    )
    return parser.parse_args()


def main() -> None:
    """Run every diagnostic block, save raw artifacts, and assemble the final manifest."""
    args = parse_args()
    out_dir = _ensure_dir(args.out_dir)
    data_dir = _ensure_dir(out_dir / "data")
    figure_dir = _ensure_dir(out_dir / "figures")

    parameter_path = args.params.resolve()
    parameter_data = load_parameter_dict(parameter_path)
    model = build_model(parameter_path)

    # The report mixes checks on regularity near singular regimes, solver
    # robustness, open-loop boundedness, local sensitivity and linearization.
    print("[trojnacki_plant_well_posedness] running zero-crossing sweep")
    zero_crossing = _run_zero_crossing_sweep(model)

    print("[trojnacki_plant_well_posedness] running local continuity sweep")
    continuity = _run_local_continuity(model, samples=args.continuity_samples, seed=args.seed)

    print("[trojnacki_plant_well_posedness] running boundedness scenarios")
    boundedness = _run_boundedness_checks(
        parameter_path,
        duration_scale=args.duration_scale,
        dt=args.dt,
    )

    print("[trojnacki_plant_well_posedness] evaluating common-mode symmetry")
    common_mode_result = boundedness["scenario_results"]["common_mode"]
    common_mode_symmetry = _run_common_mode_symmetry(common_mode_result)

    print("[trojnacki_plant_well_posedness] running dt refinement")
    dt_refinement = _run_dt_refinement(
        parameter_path=parameter_path,
        duration=BASE_SCENARIO_DURATIONS["common_mode"] * 0.60 * args.duration_scale,
        dt_base=args.dt,
    )

    print("[trojnacki_plant_well_posedness] running solver robustness map")
    solver_robustness = _run_solver_robustness_map(model, samples=args.solver_samples, seed=args.seed + 1)

    print("[trojnacki_plant_well_posedness] evaluating tail ripple")
    ripple = _run_ripple_analysis(common_mode_result)

    print("[trojnacki_plant_well_posedness] running parameter sensitivity")
    parameter_sensitivity = _run_parameter_sensitivity(model)

    print("[trojnacki_plant_well_posedness] running linearization diagnostics")
    linearization = _run_linearization_diagnostics(model)

    # Persist raw data products so the report can be inspected or replotted
    # offline without rerunning the whole analysis.
    np.savez_compressed(data_dir / "zero_crossing.npz", **{k: v for k, v in zero_crossing.items() if k != "summary"})
    np.savez_compressed(data_dir / "continuity.npz", **{k: v for k, v in continuity.items() if k != "summary"})
    np.savez_compressed(data_dir / "dt_refinement.npz", **{k: np.asarray(v) for k, v in dt_refinement["final_state"].items()})
    np.savez_compressed(
        data_dir / "solver_robustness.npz",
        **{k: v for k, v in solver_robustness.items() if k != "summary"},
    )
    np.savez_compressed(
        data_dir / "parameter_sensitivity.npz",
        label=np.asarray(parameter_sensitivity["label"], dtype=str),
        relative_delta=np.asarray(parameter_sensitivity["relative_delta"], dtype=float),
    )
    np.savez_compressed(
        data_dir / "linearization.npz",
        A=np.asarray(linearization["A"], dtype=float),
        B=np.asarray(linearization["B"], dtype=float),
        singular_values_B=np.asarray(linearization["singular_values_B"], dtype=float),
    )
    for scenario_key, scenario_result in boundedness["scenario_results"].items():
        np.savez_compressed(data_dir / f"scenario_{scenario_key}.npz", **scenario_result)

    figures = [
        _plot_zero_crossing(zero_crossing, figure_dir),
        _plot_local_continuity(continuity, figure_dir),
        _plot_common_mode_symmetry(common_mode_symmetry, np.asarray(common_mode_result["time"], dtype=float), figure_dir),
        _plot_dt_refinement(dt_refinement, figure_dir),
        _plot_boundedness_summary(boundedness["scenario_summary"], figure_dir),
        _plot_solver_robustness(solver_robustness, figure_dir),
        _plot_ripple(ripple, figure_dir),
        _plot_parameter_sensitivity(parameter_sensitivity, figure_dir),
        _plot_linearization(linearization, figure_dir),
    ]

    # The manifest keeps only summaries plus file pointers; bulk arrays are
    # stored separately in the `data/` directory.
    analysis = {
        "zero_crossing": {"summary": zero_crossing["summary"]},
        "local_continuity": {"summary": continuity["summary"]},
        "common_mode_symmetry": {"summary": common_mode_symmetry["summary"]},
        "dt_refinement": {"summary": dt_refinement["summary"]},
        "boundedness": {"summary": boundedness["summary"], "scenarios": boundedness["scenario_summary"]},
        "solver_robustness": {"summary": solver_robustness["summary"]},
        "ripple": {"summary": ripple["summary"]},
        "parameter_sensitivity": {"summary": parameter_sensitivity["summary"]},
        "linearization": {"summary": linearization["summary"]},
    }

    manifest: dict[str, Any] = {
        "out_dir": str(out_dir),
        "parameter_file": str(parameter_path),
        "parameter_set": _json_ready(parameter_data.get("metadata", {})),
        "config": {
            "dt": float(args.dt),
            "duration_scale": float(args.duration_scale),
            "continuity_samples": int(args.continuity_samples),
            "solver_samples": int(args.solver_samples),
            "seed": int(args.seed),
        },
        "thresholds": _json_ready(THRESHOLDS),
        "analysis": _json_ready(analysis),
        "figures": [str(figure_dir / name) for name in figures],
    }

    report_path = _write_report(out_dir, args, manifest)
    manifest["report"] = str(report_path)
    # Machine-readable index for the whole campaign.
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(_json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")

    print(f"[trojnacki_plant_well_posedness] analysis saved in: {out_dir}")
    print(f"[trojnacki_plant_well_posedness] manifest: {manifest_path}")


if __name__ == "__main__":
    main()
