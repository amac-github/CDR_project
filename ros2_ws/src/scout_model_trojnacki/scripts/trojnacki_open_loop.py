#!/usr/bin/env python3
# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Open-loop scenario runner for the Trojnacki plant model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
PACKAGE_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[4]

# Allow running the script directly from the source tree without requiring an
# installed package in the current Python environment.
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

# Force matplotlib to use a writable cache/config location when the script runs
# in headless or sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-trojnacki-open-loop")

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from scout_model_trojnacki import build_model, default_parameter_path, load_parameter_dict
from scout_model_trojnacki.dynamics import RoverDynamics


WHEEL_LABELS = ("front_left", "front_right", "back_left", "back_right")


@dataclass(frozen=True)
class Scenario:
    """Named open-loop excitation with a fixed duration and voltage waveform."""

    key: str
    title: str
    description: str
    duration: float
    voltage_fn: Callable[[float], np.ndarray]


def _ensure_dir(path: Path) -> Path:
    """Create an output directory if needed and return it unchanged."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_ready(value):
    """Convert numpy/path-heavy objects into JSON-serializable plain Python data."""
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


def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save and close a matplotlib figure to avoid leaking figure handles."""
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _safe_positive(values: np.ndarray | list[float], floor: float = 1.0e-16) -> np.ndarray:
    """Clamp arrays away from zero so log-scale plots remain well-defined."""
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=floor, posinf=floor, neginf=floor)
    return np.maximum(arr, floor)


def _rest_voltage(_: float) -> np.ndarray:
    """Pure equilibrium test: no actuation on any wheel."""
    return np.zeros(4, dtype=float)


def _common_mode_step_voltage(t: float) -> np.ndarray:
    """Symmetric positive launch after a short idle segment."""
    if t < 0.20:
        return np.zeros(4, dtype=float)
    return np.full(4, 24.0, dtype=float)


def _in_place_spin_voltage(t: float) -> np.ndarray:
    """Opposite left/right voltages to excite yaw and combined slip from rest."""
    if t < 0.20:
        return np.zeros(4, dtype=float)
    return np.array([18.0, -18.0, 18.0, -18.0], dtype=float)


def _forward_brake_reverse_voltage(t: float) -> np.ndarray:
    """Piecewise forward-coast-reverse profile for sign-change transients."""
    if t < 0.20:
        return np.zeros(4, dtype=float)
    if t < 1.80:
        return np.full(4, 22.0, dtype=float)
    if t < 2.40:
        return np.zeros(4, dtype=float)
    if t < 4.20:
        return np.full(4, -18.0, dtype=float)
    return np.zeros(4, dtype=float)


def _mixed_combined_slip_voltage(t: float) -> np.ndarray:
    """Asymmetric multi-frequency excitation used as a broad stress test."""
    if t < 0.20:
        return np.zeros(4, dtype=float)
    tau = t - 0.20
    base = 13.0 + 3.0 * np.sin(2.0 * np.pi * 0.10 * tau)
    diff = 8.0 * np.sin(2.0 * np.pi * 0.32 * tau)
    front_bias = 3.0 * np.sin(2.0 * np.pi * 0.18 * tau + 0.6)
    rear_bias = -2.0 * np.sin(2.0 * np.pi * 0.18 * tau + 0.2)
    voltage = np.array(
        [
            base + diff + front_bias,
            base - diff + front_bias,
            base + 0.7 * diff + rear_bias,
            base - 0.7 * diff + rear_bias,
        ],
        dtype=float,
    )
    return np.clip(voltage, -24.0, 24.0)


def scenario_catalog() -> list[Scenario]:
    """Return the built-in set of open-loop stress scenarios used by the script."""
    return [
        Scenario(
            key="rest_equilibrium",
            title="Rest Equilibrium",
            description="Zero-voltage baseline from rest. This should remain at equilibrium and reveals any spurious drift or numerical leakage.",
            duration=3.0,
            voltage_fn=_rest_voltage,
        ),
        Scenario(
            key="common_mode_launch",
            title="Common-Mode Launch",
            description="Symmetric positive step on all wheels. This exposes longitudinal acceleration, current build-up, load redistribution, and wheel spin-up.",
            duration=6.0,
            voltage_fn=_common_mode_step_voltage,
        ),
        Scenario(
            key="in_place_spin",
            title="In-Place Spin",
            description="Left-right opposite voltages from rest. This stresses lateral slip, yaw dynamics, and the plant in a combined-slip turning regime.",
            duration=6.0,
            voltage_fn=_in_place_spin_voltage,
        ),
        Scenario(
            key="forward_brake_reverse",
            title="Forward Brake Reverse",
            description="Forward drive, coast, and reverse. This reveals transient reversals, sign changes in wheel dynamics, and open-loop braking weakness.",
            duration=6.0,
            voltage_fn=_forward_brake_reverse_voltage,
        ),
        Scenario(
            key="mixed_combined_slip",
            title="Mixed Combined-Slip Excitation",
            description="Asymmetric multi-axis open-loop excitation with common-mode and differential components. This is the broadest stress case for plant weakness mapping.",
            duration=8.0,
            voltage_fn=_mixed_combined_slip_voltage,
        ),
    ]


def _lever_arms(model: RoverDynamics) -> tuple[float, float, float, float]:
    """Read the default Eq. (24) lever arms used by the planar dynamics layer."""
    return model.default_eq24_levers()


def _state_derivative(model: RoverDynamics, state: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    """Evaluate the plant derivative while turning runtime warnings into hard failures."""
    l_f, l_b, w_r, w_l = _lever_arms(model)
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


def _audit_snapshot(model: RoverDynamics, state: np.ndarray, voltage: np.ndarray) -> dict[str, np.ndarray]:
    """Collect the diagnostic snapshot associated with one plant state/input pair."""
    l_f, l_b, w_r, w_l = _lever_arms(model)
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


def _rk4_step(model: RoverDynamics, state: np.ndarray, voltage: np.ndarray, dt: float) -> np.ndarray:
    """Advance the continuous-time plant one sample with classical RK4."""
    k1 = _state_derivative(model, state, voltage)
    k2 = _state_derivative(model, state + 0.5 * dt * k1, voltage)
    k3 = _state_derivative(model, state + 0.5 * dt * k2, voltage)
    k4 = _state_derivative(model, state + dt * k3, voltage)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _scenario_array(result: dict[str, list[np.ndarray] | list[float]]) -> dict[str, np.ndarray]:
    """Convert the append-only Python logging structure into numpy arrays."""
    arrays: dict[str, np.ndarray] = {}
    for key, values in result.items():
        arrays[key] = np.asarray(values, dtype=float)
    return arrays


def _simulate_scenario(
    scenario: Scenario,
    dt: float,
    parameter_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """
    Run one complete open-loop scenario from rest and log both state history and
    internal contact/solver diagnostics.
    """
    model = build_model(parameter_path)
    state = model.default_state()
    model.reset_runtime_state(state.copy())

    num_steps = int(np.round(scenario.duration / dt))
    # The log deliberately mixes plant state, contact quantities and numerical
    # diagnostics so the resulting NPZ can support both physical and solver-side analysis.
    log: dict[str, list[np.ndarray] | list[float]] = {
        "time": [],
        "state": [],
        "voltage": [],
        "O_qdot": [],
        "lambda_i": [],
        "lambda_i_eff": [],
        "alpha_i": [],
        "alpha_i_eff": [],
        "mu_i": [],
        "V_Si": [],
        "z_i": [],
        "f_z": [],
        "F_Aiz_raw": [],
        "F_Aiz": [],
        "F_Aix": [],
        "F_Aiy": [],
        "T_Aiz": [],
        "a_CM_planar": [],
        "a_CM": [],
        "epsilon_0": [],
        "epsilon_i": [],
        "di_i_dt": [],
        "tau_i": [],
        "p_i": [],
        "solver_residual_norm": [],
        "solver_iterations": [],
        "solver_converged": [],
        "load_clip_active": [],
        "zero_slip_branch_fraction": [],
    }

    for step_idx in range(num_steps + 1):
        t = step_idx * dt
        voltage = scenario.voltage_fn(t).astype(float)
        snapshot = _audit_snapshot(model, state, voltage)

        # Store the current state and all diagnostic quantities before advancing
        # so time stamps align with the state being inspected.
        log["time"].append(float(t))
        log["state"].append(state.copy())
        log["voltage"].append(voltage.copy())
        log["O_qdot"].append(np.asarray(snapshot["O_qdot"], dtype=float))
        log["lambda_i"].append(np.asarray(snapshot["lambda_i"], dtype=float))
        log["lambda_i_eff"].append(np.asarray(snapshot["lambda_i_eff"], dtype=float))
        log["alpha_i"].append(np.asarray(snapshot["alpha_i"], dtype=float))
        log["alpha_i_eff"].append(np.asarray(snapshot["alpha_i_eff"], dtype=float))
        log["mu_i"].append(np.asarray(snapshot["mu_i"], dtype=float))
        log["V_Si"].append(np.asarray(snapshot["V_Si"], dtype=float))
        log["z_i"].append(np.asarray(snapshot["z_i"], dtype=float))
        log["f_z"].append(np.asarray(snapshot["f_z"], dtype=float))
        log["F_Aiz_raw"].append(np.asarray(snapshot["F_Aiz_raw"], dtype=float))
        log["F_Aiz"].append(np.asarray(snapshot["F_Aiz"], dtype=float))
        log["F_Aix"].append(np.asarray(snapshot["F_Aix"], dtype=float))
        log["F_Aiy"].append(np.asarray(snapshot["F_Aiy"], dtype=float))
        log["T_Aiz"].append(np.asarray(snapshot["T_Aiz"], dtype=float))
        log["a_CM_planar"].append(np.asarray(snapshot["a_CM_planar"], dtype=float))
        log["a_CM"].append(np.asarray(snapshot["a_CM"], dtype=float))
        log["epsilon_0"].append(np.asarray(snapshot["epsilon_0"], dtype=float))
        log["epsilon_i"].append(np.asarray(snapshot["epsilon_i"], dtype=float))
        log["di_i_dt"].append(np.asarray(snapshot["di_i_dt"], dtype=float))
        log["tau_i"].append(np.asarray(snapshot["tau_i"], dtype=float))
        log["p_i"].append(np.asarray(snapshot["p_i"], dtype=float))
        log["solver_residual_norm"].append(float(np.linalg.norm(snapshot["solver_residual"])))
        log["solver_iterations"].append(float(snapshot["solver_iterations"]))
        log["solver_converged"].append(float(bool(snapshot["solver_converged"])))
        log["load_clip_active"].append(
            float(np.any(np.abs(np.asarray(snapshot["F_Aiz_raw"], dtype=float) - np.asarray(snapshot["F_Aiz"], dtype=float)) > 1.0e-12))
        )
        # `z_i = inf` is used by the robust assembly layer as a marker for the
        # zero-slip branch of the Dugoff regularization.
        log["zero_slip_branch_fraction"].append(float(np.mean(np.isinf(np.asarray(snapshot["z_i"], dtype=float)))))

        if step_idx < num_steps:
            state = _rk4_step(model, state, voltage, dt)

    arrays = _scenario_array(log)
    summary = _scenario_summary(scenario, arrays)
    return arrays, summary


def _scenario_summary(scenario: Scenario, arrays: dict[str, np.ndarray]) -> dict[str, float]:
    """Reduce a full scenario log into a compact set of peak and final metrics."""
    time = arrays["time"]
    state = arrays["state"]
    pose = state[:, 0:3]
    body = state[:, 3:6]
    wheel_omega = state[:, 6:10]
    currents = state[:, 10:14]
    torque = arrays["tau_i"]
    power = arrays["p_i"]
    lambda_i = arrays["lambda_i_eff"]
    alpha_deg = np.rad2deg(arrays["alpha_i_eff"])

    xy = pose[:, 0:2]
    if len(time) > 1:
        path_length = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    else:
        path_length = 0.0

    # These summary metrics are designed for quick cross-scenario comparison and
    # for the markdown/JSON reports produced at the end of the script.
    return {
        "duration": float(time[-1]) if len(time) else 0.0,
        "path_length": path_length,
        "final_x": float(pose[-1, 0]),
        "final_y": float(pose[-1, 1]),
        "final_yaw_deg": float(np.rad2deg(pose[-1, 2])),
        "peak_body_speed": float(np.max(np.linalg.norm(body[:, 0:2], axis=1))),
        "peak_yaw_rate": float(np.max(np.abs(body[:, 2]))),
        "peak_wheel_speed": float(np.max(np.abs(wheel_omega))),
        "peak_current": float(np.max(np.abs(currents))),
        "peak_torque": float(np.max(np.abs(torque))),
        "peak_power": float(np.max(power)),
        "peak_normal_force": float(np.max(arrays["F_Aiz"])),
        "peak_longitudinal_force": float(np.max(np.abs(arrays["F_Aix"]))),
        "peak_lateral_force": float(np.max(np.abs(arrays["F_Aiy"]))),
        "peak_vertical_friction_torque": float(np.max(np.abs(arrays["T_Aiz"]))),
        "peak_abs_lambda": float(np.max(np.abs(lambda_i))),
        "peak_abs_alpha_deg": float(np.max(np.abs(alpha_deg))),
        "peak_abs_mu_i": float(np.max(np.abs(arrays["mu_i"]))),
        "max_solver_residual": float(np.max(arrays["solver_residual_norm"])),
        "max_solver_iterations": float(np.max(arrays["solver_iterations"])),
        "mean_solver_iterations": float(np.mean(arrays["solver_iterations"])),
        "load_clip_fraction": float(np.mean(arrays["load_clip_active"])),
        "zero_slip_branch_fraction_mean": float(np.mean(arrays["zero_slip_branch_fraction"])),
        "solver_converged_fraction": float(np.mean(arrays["solver_converged"])),
        "scenario_title": scenario.title,
    }


def _plot_wheel_family(ax: plt.Axes, time: np.ndarray, values: np.ndarray, title: str, ylabel: str) -> None:
    """Helper for repeated four-wheel time-series plots."""
    for idx, label in enumerate(WHEEL_LABELS):
        ax.plot(time, values[:, idx], linewidth=1.6, label=label)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def _plot_scenario_overview(scenario: Scenario, arrays: dict[str, np.ndarray], out_dir: Path) -> str:
    """Plot the drivetrain command/response overview for one scenario."""
    time = arrays["time"]
    state = arrays["state"]
    currents = state[:, 10:14]
    torque = arrays["tau_i"]
    power = arrays["p_i"]
    voltage = arrays["voltage"]

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    _plot_wheel_family(axes[0], time, voltage, "Wheel input voltages", "U_i [V]")
    _plot_wheel_family(axes[1], time, currents, "Rotor currents", "I_i [A]")
    _plot_wheel_family(axes[2], time, torque, "Wheel torques", "tau_i [Nm]")
    _plot_wheel_family(axes[3], time, power, "Electric power", "p_i [W]")
    axes[3].set_xlabel("time [s]")
    axes[0].legend(loc="upper right", ncol=2)
    fig.suptitle(f"{scenario.title}: command and drivetrain response")
    fig.tight_layout()

    out_path = out_dir / "00_overview_drivetrain.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_scenario_motion(scenario: Scenario, arrays: dict[str, np.ndarray], out_dir: Path) -> str:
    """Plot body motion, trajectory and planar acceleration response."""
    time = arrays["time"]
    pose = arrays["state"][:, 0:3]
    body = arrays["state"][:, 3:6]
    a_cm = arrays["a_CM_planar"][:, 0:2]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(pose[:, 0], pose[:, 1], linewidth=2.0, color="tab:blue")
    axes[0, 0].scatter([pose[0, 0]], [pose[0, 1]], color="tab:green", label="start", zorder=3)
    axes[0, 0].scatter([pose[-1, 0]], [pose[-1, 1]], color="tab:red", label="end", zorder=3)
    axes[0, 0].set_title("Open-loop planar trajectory")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    axes[0, 1].plot(time, pose[:, 0], label="x")
    axes[0, 1].plot(time, pose[:, 1], label="y")
    axes[0, 1].plot(time, np.rad2deg(pose[:, 2]), label="yaw [deg]")
    axes[0, 1].set_title("Pose evolution")
    axes[0, 1].set_ylabel("state")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(time, body[:, 0], label="v_Rx")
    axes[1, 0].plot(time, body[:, 1], label="v_Ry")
    axes[1, 0].plot(time, body[:, 2], label="omega_0z")
    axes[1, 0].set_title("Body velocities in frame R")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].set_ylabel("velocity")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(time, a_cm[:, 0], label="a_CMx")
    axes[1, 1].plot(time, a_cm[:, 1], label="a_CMy")
    axes[1, 1].plot(time, arrays["epsilon_0"][:, 2], label="epsilon_0z")
    axes[1, 1].set_title("Planar acceleration response")
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].set_ylabel("acceleration")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best")

    fig.suptitle(f"{scenario.title}: motion response")
    fig.tight_layout()

    out_path = out_dir / "01_motion_response.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_scenario_wheels(scenario: Scenario, arrays: dict[str, np.ndarray], out_dir: Path) -> str:
    """Plot wheel angular states and current-derivative channels."""
    time = arrays["time"]
    wheel_omega = arrays["state"][:, 6:10]
    epsilon_i = arrays["epsilon_i"]
    voltage = arrays["voltage"]
    di_i_dt = arrays["di_i_dt"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    _plot_wheel_family(axes[0, 0], time, wheel_omega, "Wheel angular speeds", "omega_i [rad/s]")
    _plot_wheel_family(axes[0, 1], time, epsilon_i, "Wheel angular accelerations", "epsilon_i [rad/s^2]")
    _plot_wheel_family(axes[1, 0], time, di_i_dt, "Current derivatives", "dI_i/dt [A/s]")
    _plot_wheel_family(axes[1, 1], time, voltage, "Repeated voltage view", "U_i [V]")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 1].set_xlabel("time [s]")
    axes[0, 0].legend(loc="upper right", ncol=2)
    fig.suptitle(f"{scenario.title}: wheel and actuator states")
    fig.tight_layout()

    out_path = out_dir / "02_wheel_states.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_scenario_contact(scenario: Scenario, arrays: dict[str, np.ndarray], out_dir: Path) -> str:
    """Plot normal loads, tire forces and vertical friction torques."""
    time = arrays["time"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    _plot_wheel_family(axes[0, 0], time, arrays["F_Aiz"], "Effective normal loads", "F_Aiz [N]")
    _plot_wheel_family(axes[0, 1], time, arrays["F_Aix"], "Longitudinal tire forces", "F_Aix [N]")
    _plot_wheel_family(axes[1, 0], time, arrays["F_Aiy"], "Lateral tire forces", "F_Aiy [N]")
    _plot_wheel_family(axes[1, 1], time, arrays["T_Aiz"], "Vertical friction torques", "T_Aiz [Nm]")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 1].set_xlabel("time [s]")
    axes[0, 0].legend(loc="upper right", ncol=2)
    fig.suptitle(f"{scenario.title}: contact loads and forces")
    fig.tight_layout()

    out_path = out_dir / "03_contact_forces.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_scenario_diagnostics(scenario: Scenario, arrays: dict[str, np.ndarray], out_dir: Path) -> str:
    """Plot slip variables and numerical/regularization diagnostics."""
    time = arrays["time"]
    alpha_deg = np.rad2deg(arrays["alpha_i_eff"])
    raw_minus_eff = arrays["F_Aiz_raw"] - arrays["F_Aiz"]

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    _plot_wheel_family(axes[0, 0], time, arrays["lambda_i_eff"], "Regularized longitudinal slip", "lambda_i [-]")
    _plot_wheel_family(axes[0, 1], time, alpha_deg, "Regularized lateral slip angle", "alpha_i [deg]")
    _plot_wheel_family(axes[1, 0], time, arrays["mu_i"], "Regularized friction coefficient", "mu_i [-]")
    _plot_wheel_family(axes[1, 1], time, raw_minus_eff, "Normal-load clipping amount", "F_Aiz_raw - F_Aiz [N]")
    axes[2, 0].plot(time, _safe_positive(arrays["solver_residual_norm"]), color="tab:red", linewidth=1.8)
    axes[2, 0].set_yscale("log")
    axes[2, 0].set_title("Solver residual norm")
    axes[2, 0].set_ylabel("||residual||")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 1].plot(time, arrays["solver_iterations"], label="iterations")
    axes[2, 1].plot(time, arrays["load_clip_active"], label="clip active")
    axes[2, 1].plot(time, arrays["zero_slip_branch_fraction"], label="zero-slip branch fraction")
    axes[2, 1].set_title("Solver/contact engineering diagnostics")
    axes[2, 1].set_ylabel("diagnostic")
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend(loc="best")
    axes[2, 0].set_xlabel("time [s]")
    axes[2, 1].set_xlabel("time [s]")
    axes[0, 0].legend(loc="upper right", ncol=2)
    fig.suptitle(f"{scenario.title}: slip and solver diagnostics")
    fig.tight_layout()

    out_path = out_dir / "04_slip_solver_diagnostics.png"
    _save_figure(fig, out_path)
    return out_path.name


def _plot_summary_comparison(results: list[tuple[Scenario, dict[str, float]]], out_dir: Path) -> list[str]:
    """Generate cross-scenario comparison figures from the per-scenario summaries."""
    scenario_labels = [scenario.key for scenario, _ in results]
    x = np.arange(len(results), dtype=float)
    width = 0.22

    fig1, axes1 = plt.subplots(1, 3, figsize=(16, 4.8))
    axes1[0].bar(x, [summary["path_length"] for _, summary in results], color="tab:blue")
    axes1[0].set_title("Path length")
    axes1[0].set_ylabel("m")

    axes1[1].bar(x - width / 2.0, [summary["peak_body_speed"] for _, summary in results], width=width, label="peak body speed")
    axes1[1].bar(x + width / 2.0, [summary["peak_yaw_rate"] for _, summary in results], width=width, label="peak yaw rate")
    axes1[1].set_title("Rigid-body peaks")
    axes1[1].legend(loc="best")

    axes1[2].bar(x - width, [summary["peak_wheel_speed"] for _, summary in results], width=width, label="peak wheel speed")
    axes1[2].bar(x, [summary["peak_current"] for _, summary in results], width=width, label="peak current")
    axes1[2].bar(x + width, [summary["peak_torque"] for _, summary in results], width=width, label="peak torque")
    axes1[2].set_title("Actuator peaks")
    axes1[2].legend(loc="best")

    for ax in axes1:
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
    fig1.suptitle("Trojnacki Open-Loop Scenario Comparison: motion and actuation")
    fig1.tight_layout()
    out_path1 = out_dir / "00_summary_motion_actuation.png"
    _save_figure(fig1, out_path1)

    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.8))
    axes2[0].bar(x - width / 2.0, [summary["peak_abs_lambda"] for _, summary in results], width=width, label="|lambda|")
    axes2[0].bar(x + width / 2.0, [summary["peak_abs_alpha_deg"] for _, summary in results], width=width, label="|alpha| [deg]")
    axes2[0].set_title("Slip severity")
    axes2[0].legend(loc="best")

    axes2[1].bar(x - width, [summary["peak_normal_force"] for _, summary in results], width=width, label="peak Fz")
    axes2[1].bar(x, [summary["peak_longitudinal_force"] for _, summary in results], width=width, label="peak |Fx|")
    axes2[1].bar(x + width, [summary["peak_lateral_force"] for _, summary in results], width=width, label="peak |Fy|")
    axes2[1].set_title("Contact-force peaks")
    axes2[1].legend(loc="best")

    axes2[2].bar(x - width, [summary["max_solver_iterations"] for _, summary in results], width=width, label="max solver iter")
    axes2[2].bar(x, [summary["load_clip_fraction"] for _, summary in results], width=width, label="load clip frac")
    axes2[2].bar(x + width, [summary["zero_slip_branch_fraction_mean"] for _, summary in results], width=width, label="zero-slip frac")
    axes2[2].set_title("Solver/regularization activity")
    axes2[2].legend(loc="best")

    for ax in axes2:
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
    fig2.suptitle("Trojnacki Open-Loop Scenario Comparison: slip, contact, and numerical activity")
    fig2.tight_layout()
    out_path2 = out_dir / "01_summary_slip_contact_solver.png"
    _save_figure(fig2, out_path2)

    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4.8))
    residual = _safe_positive([summary["max_solver_residual"] for _, summary in results])
    converged = np.array([summary["solver_converged_fraction"] for _, summary in results], dtype=float)
    axes3[0].bar(x, residual, color="tab:red")
    axes3[0].set_yscale("log")
    axes3[0].set_title("Maximum solver residual")
    axes3[0].set_ylabel("||residual||")
    axes3[1].bar(x, converged, color="tab:green")
    axes3[1].set_title("Converged fraction")
    axes3[1].set_ylim(0.0, 1.05)
    for ax in axes3:
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
    fig3.suptitle("Trojnacki Open-Loop Scenario Comparison: solver quality")
    fig3.tight_layout()
    out_path3 = out_dir / "02_summary_solver_quality.png"
    _save_figure(fig3, out_path3)

    return [out_path1.name, out_path2.name, out_path3.name]


def _write_markdown_report(
    out_dir: Path,
    dt: float,
    summaries: list[tuple[Scenario, dict[str, float]]],
    summary_figures: list[str],
) -> Path:
    """Write a compact rreadable README that mirrors the saved JSON/NPZ artifacts."""
    lines = [
        "# Trojnacki Open-Loop Plant Report",
        "",
        f"- Output directory: `{out_dir}`",
        f"- Integration step: `{dt:.4f} s`",
        "",
        "## Summary Figures",
        "",
    ]
    for filename in summary_figures:
        lines.append(f"- `{filename}`")
    lines.extend(["", "## Scenarios", ""])
    for scenario, summary in summaries:
        lines.append(f"### {scenario.title} (`{scenario.key}`)")
        lines.append("")
        lines.append(f"- Purpose: {scenario.description}")
        lines.append(f"- Duration: `{summary['duration']:.2f} s`")
        lines.append(f"- Path length: `{summary['path_length']:.3f} m`")
        lines.append(
            f"- Final pose: `x={summary['final_x']:.3f} m`, `y={summary['final_y']:.3f} m`, `yaw={summary['final_yaw_deg']:.2f} deg`"
        )
        lines.append(
            f"- Peaks: `body_speed={summary['peak_body_speed']:.3f}`, `yaw_rate={summary['peak_yaw_rate']:.3f}`, `wheel_speed={summary['peak_wheel_speed']:.3f}`, `current={summary['peak_current']:.3f}`, `torque={summary['peak_torque']:.3f}`"
        )
        lines.append(
            f"- Slip/contact: `|lambda|={summary['peak_abs_lambda']:.3f}`, `|alpha|={summary['peak_abs_alpha_deg']:.2f} deg`, `Fz={summary['peak_normal_force']:.2f} N`, `|Fx|={summary['peak_longitudinal_force']:.2f} N`, `|Fy|={summary['peak_lateral_force']:.2f} N`"
        )
        lines.append(
            f"- Solver: `max_residual={summary['max_solver_residual']:.3e}`, `max_iter={summary['max_solver_iterations']:.0f}`, `mean_iter={summary['mean_solver_iterations']:.2f}`, `converged_fraction={summary['solver_converged_fraction']:.3f}`"
        )
        lines.append(
            f"-  activity: `load_clip_fraction={summary['load_clip_fraction']:.3f}`, `zero_slip_branch_fraction_mean={summary['zero_slip_branch_fraction_mean']:.3f}`"
        )
        lines.append("")
    report_path = out_dir / "README.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    """Define the command-line interface of the open-loop analysis script."""
    parser = argparse.ArgumentParser(description="Run open-loop scenario exploration for the Trojnacki Scout plant.")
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
        default=REPO_ROOT / "ros2_ws" / "analysis_out" / "trojnacki_open_loop",
        help="Directory where plots and artifacts are saved.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.002,
        help="Integration step for every scenario.",
    )
    parser.add_argument(
        "--duration-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to every scenario duration. Useful for smoke runs.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        help="Run only the selected scenario key. Repeat for multiple scenarios.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the selected scenarios, save artifacts, and assemble the final manifest."""
    args = parse_args()
    out_dir = _ensure_dir(args.out_dir)
    scenario_dir = _ensure_dir(out_dir / "scenarios")
    parameter_path = args.params.resolve()
    parameter_data = load_parameter_dict(parameter_path)

    catalog = scenario_catalog()
    selected = {item.strip() for item in args.scenario if item.strip()}
    if selected:
        # Filter the built-in catalog while surfacing unknown keys explicitly.
        scenarios = [scenario for scenario in catalog if scenario.key in selected]
        missing = sorted(selected - {scenario.key for scenario in scenarios})
        if missing:
            raise ValueError(f"Unknown scenario keys: {missing}")
    else:
        scenarios = catalog

    summaries: list[tuple[Scenario, dict[str, float]]] = []
    manifest: dict[str, object] = {
        "out_dir": str(out_dir),
        "parameter_file": str(parameter_path),
        "parameter_set": _json_ready(parameter_data.get("metadata", {})),
        "dt": float(args.dt),
        "duration_scale": float(args.duration_scale),
        "scenarios": {},
    }

    for scenario in scenarios:
        # Duration scaling is applied at execution time so the built-in catalog
        # can stay readable and represent the nominal full-length experiments.
        run_scenario = Scenario(
            key=scenario.key,
            title=scenario.title,
            description=scenario.description,
            duration=float(scenario.duration * args.duration_scale),
            voltage_fn=scenario.voltage_fn,
        )

        print(f"[trojnacki_open_loop] running scenario: {run_scenario.key}")
        arrays, summary = _simulate_scenario(run_scenario, args.dt, parameter_path)
        summaries.append((run_scenario, summary))

        this_dir = _ensure_dir(scenario_dir / run_scenario.key)
        # Each scenario gets raw arrays, a small JSON summary and a fixed family
        # of PNG figures to make offline inspection straightforward.
        np.savez_compressed(this_dir / "data.npz", **arrays)
        (this_dir / "summary.json").write_text(
            json.dumps(_json_ready(summary), indent=2, allow_nan=False),
            encoding="utf-8",
        )

        figure_names = [
            _plot_scenario_overview(run_scenario, arrays, this_dir),
            _plot_scenario_motion(run_scenario, arrays, this_dir),
            _plot_scenario_wheels(run_scenario, arrays, this_dir),
            _plot_scenario_contact(run_scenario, arrays, this_dir),
            _plot_scenario_diagnostics(run_scenario, arrays, this_dir),
        ]

        manifest["scenarios"][run_scenario.key] = {
            "title": run_scenario.title,
            "description": run_scenario.description,
            "duration": run_scenario.duration,
            "summary": summary,
            "data_file": str(this_dir / "data.npz"),
            "summary_file": str(this_dir / "summary.json"),
            "figures": [str(this_dir / name) for name in figure_names],
        }

    summary_figures = _plot_summary_comparison(summaries, out_dir)
    report_path = _write_markdown_report(out_dir, args.dt, summaries, summary_figures)
    manifest["summary_figures"] = [str(out_dir / name) for name in summary_figures]
    manifest["report"] = str(report_path)

    # The manifest is the machine-readable index of the whole run.
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(_json_ready(manifest), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"[trojnacki_open_loop] analysis saved in: {out_dir}")
    print(f"[trojnacki_open_loop] manifest: {manifest_path}")


if __name__ == "__main__":
    main()
