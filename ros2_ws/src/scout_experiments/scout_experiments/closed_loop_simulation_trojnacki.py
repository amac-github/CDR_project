# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Closed-loop execution and plotting helpers for Trojnacki controllers.

The module exposes a small reusable API for running one Trojnacki controller on
one scenario and a CLI for producing the standard diagnostic figures used by
the Trojnacki report scripts.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from scout_controllers.common_math import normalize_angle
from scout_controllers.controllers_trojnacki import CONTROLLERS_TROJNACKI
from scout_controllers.gains_trojnacki import default_trojnacki_gains_file, load_trojnacki_gains_profile
from scout_experiments.simulation_engine_trojnacki import (
    ClosedLoopSimulatorTrojnacki,
    SimulationResultTrojnacki,
)
from scout_model_trojnacki.model_bridge_trojnacki import TrojnackiModelBridge
from scout_scenarios.trajectory_generator_trojnacki import TrajectoryGeneratorTrojnacki


CONTROLLERS = CONTROLLERS_TROJNACKI


def run_closed_loop_trojnacki(
    controller_name: str,
    scenario_file: str,
    duration: float | None = None,
    dt: float = 0.005,
    gains_file: str | None = None,
    gains_profile: str | None = None,
    gains_override: dict[str, object] | None = None,
    model_kwargs: dict[str, object] | None = None,
) -> SimulationResultTrojnacki:
    """Instantiate model, controller, and scenario, then run one simulation."""
    if controller_name not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller_name}")

    model = TrojnackiModelBridge(**({} if model_kwargs is None else dict(model_kwargs)))
    trajectory = TrajectoryGeneratorTrojnacki.from_yaml(scenario_file, model=model)
    gains_path = gains_file or default_trojnacki_gains_file()
    gains = load_trojnacki_gains_profile(gains_path, controller_name, gains_profile, strict=True)
    if gains_override:
        gains.update(dict(gains_override))
    controller_cls = CONTROLLERS[controller_name]
    controller = controller_cls(model, gains)
    simulator = ClosedLoopSimulatorTrojnacki(model, controller, trajectory)
    return simulator.run(duration=duration, dt=dt)


def _save_figure(fig: plt.Figure, save_dir: Path | None, filename: str) -> None:
    """Persist a figure only when an output directory was requested."""
    if save_dir is None:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename, dpi=150, bbox_inches="tight")


def _optional_mapping_value(mapping: dict[str, np.ndarray], key: str) -> np.ndarray | None:
    """Fetch one logged signal if present and normalize it to ``ndarray``."""
    if key not in mapping:
        return None
    return np.asarray(mapping[key], dtype=float)


def _aligned_time_and_series(t: np.ndarray, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim one logged series so it matches the available time horizon."""
    arr = np.asarray(series, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = min(len(t), arr.shape[0])
    return np.asarray(t[:n], dtype=float), np.asarray(arr[:n], dtype=float)


def _disable_axis_offset(ax, axis: str = "y") -> None:
    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(False)
    formatter.set_useOffset(False)
    if axis == "y":
        ax.yaxis.set_major_formatter(formatter)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    elif axis == "x":
        ax.xaxis.set_major_formatter(formatter)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    else:
        raise ValueError(f"Unsupported axis specifier: {axis!r}")


def _apply_tight_ylim(ax, series_list: list[np.ndarray], *, zero_floor: float = 1.0e-9) -> None:
    finite_chunks: list[np.ndarray] = []
    for series in series_list:
        arr = np.asarray(series, dtype=float).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            finite_chunks.append(finite)
    if not finite_chunks:
        return

    merged = np.concatenate(finite_chunks)
    ymin = float(np.min(merged))
    ymax = float(np.max(merged))
    max_abs = max(abs(ymin), abs(ymax))
    span = ymax - ymin
    if max_abs <= zero_floor:
        ax.set_ylim(-zero_floor, zero_floor)
        return
    if span <= 1.0e-6 * max_abs:
        pad = max(1.0e-3 * max_abs, zero_floor)
        center = 0.5 * (ymin + ymax)
        ax.set_ylim(center - pad, center + pad)
        return
    pad = max(0.08 * span, zero_floor)
    ax.set_ylim(ymin - pad, ymax + pad)


def _continuous_angle_error(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    actual_arr = np.asarray(actual, dtype=float).reshape(-1)
    ref_arr = np.asarray(reference, dtype=float).reshape(-1)
    n = min(actual_arr.shape[0], ref_arr.shape[0])
    if n == 0:
        return np.zeros(0, dtype=float)
    wrapped0 = normalize_angle(float(actual_arr[0] - ref_arr[0]))
    continuous = np.unwrap(actual_arr[:n]) - np.unwrap(ref_arr[:n])
    offset = 2.0 * np.pi * np.round((continuous[0] - wrapped0) / (2.0 * np.pi))
    return np.asarray(continuous - offset, dtype=float)


def pose_reference_for_report_trojnacki(result: SimulationResultTrojnacki) -> np.ndarray:
    """Choose the best pose reference history available for reporting."""
    tracking_pose = _optional_mapping_value(result.signals, "tracking_reference_pose")
    if tracking_pose is not None and tracking_pose.shape == result.reference["pose"].shape:
        return tracking_pose
    return np.asarray(result.reference["pose"], dtype=float)


def _is_identification_wheel_bench_result(
    result: SimulationResultTrojnacki,
    controller_name: str,
) -> bool:
    """Detect the special wheel-bench identification mode from diagnostics."""
    del controller_name
    bench_flag = _optional_mapping_value(result.diagnostics, "wheel_bench_mode_active")
    if bench_flag is None:
        return False
    bench_arr = np.asarray(bench_flag, dtype=float).reshape(-1)
    if bench_arr.size == 0:
        return False
    return bool(np.mean(bench_arr > 0.5) > 0.5)


def plot_result_trojnacki(
    result: SimulationResultTrojnacki,
    controller_name: str,
    save_dir: str | None = None,
) -> None:
    """Generate the standard Trojnacki diagnostic plots for one simulation."""
    t = np.asarray(result.time, dtype=float)
    pose = np.asarray(result.signals["state_pose"], dtype=float)
    pose_ref = pose_reference_for_report_trojnacki(result)
    body = np.asarray(result.signals["state_body"], dtype=float)
    body_cmd = _optional_mapping_value(result.diagnostics, "body_cmd")
    if body_cmd is not None and body_cmd.shape == body.shape:
        body_target = np.asarray(body_cmd, dtype=float)
        body_labels = ("v_x_cmd", "omega_z_cmd")
    else:
        tracking_body = _optional_mapping_value(result.signals, "tracking_reference_body")
        if tracking_body is not None and tracking_body.shape == body.shape:
            body_target = np.asarray(tracking_body, dtype=float)
        else:
            body_target = np.asarray(result.reference["body"], dtype=float)
        body_labels = ("v_x_ref", "omega_z_ref")
    wheel_omega = np.asarray(result.signals["state_wheel_omega"], dtype=float)
    wheel_omega_ref = np.asarray(result.reference["wheel_omega"], dtype=float)

    yaw_error = _continuous_angle_error(pose[:, 2], pose_ref[:, 2])
    pose_error_xy = pose[:, 0:2] - pose_ref[:, 0:2]
    save_path = None if save_dir is None else Path(save_dir)
    is_identification_bench = _is_identification_wheel_bench_result(result, controller_name)

    if is_identification_bench:
        voltage = _optional_mapping_value(result.control, "voltage")
        current_cmd = _optional_mapping_value(result.control, "current")
        current_state = np.asarray(result.signals["state_current"], dtype=float)
        current_error = _optional_mapping_value(result.diagnostics, "current_error")
        current_ref_dot = _optional_mapping_value(result.diagnostics, "current_ref_dot")
        current_rate_cmd = _optional_mapping_value(result.diagnostics, "current_rate_cmd")
        current_rate_applied = _optional_mapping_value(result.diagnostics, "current_rate_applied")
        adaptation_surface = _optional_mapping_value(result.diagnostics, "adaptation_surface")
        adaptation_regressor = _optional_mapping_value(result.diagnostics, "adaptation_regressor")
        adaptation_gate_scale = _optional_mapping_value(result.diagnostics, "adaptation_gate_scale")
        projection_active = _optional_mapping_value(result.diagnostics, "parameter_projection_active")
        adaptation_actuation_gate = _optional_mapping_value(result.diagnostics, "adaptation_actuation_gate")

        fig, axes = plt.subplots(3, 1, figsize=(9.2, 9.0), sharex=True)
        for idx in range(current_state.shape[1]):
            axes[0].plot(t, current_state[:, idx], label=f"i_{idx+1}")
        if current_cmd is not None:
            t_i, current_cmd = _aligned_time_and_series(t, current_cmd)
            for idx in range(current_cmd.shape[1]):
                axes[0].plot(t_i, current_cmd[:, idx], "--", alpha=0.85, label=f"i_ref_{idx+1}")
        axes[0].set_ylabel("current [A]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="best", ncol=4, fontsize=8)
        _disable_axis_offset(axes[0])

        for idx in range(wheel_omega.shape[1]):
            axes[1].plot(t, wheel_omega[:, idx], label=f"omega_{idx+1}")
            axes[1].plot(t, wheel_omega_ref[:, idx], "--", alpha=0.85, label=f"omega_ref_{idx+1}")
        axes[1].set_ylabel("wheel speed [rad/s]")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best", ncol=4, fontsize=8)

        if voltage is not None:
            t_v, voltage = _aligned_time_and_series(t, voltage)
            for idx in range(voltage.shape[1]):
                axes[2].plot(t_v, voltage[:, idx], label=f"u_{idx+1}")
            axes[2].legend(loc="best", ncol=4, fontsize=8)
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("voltage [V]")
        axes[2].grid(True, alpha=0.3)
        _disable_axis_offset(axes[2])
        fig.tight_layout()
        _save_figure(fig, save_path, "01_pose_path_trojnacki.png")

        fig, axes = plt.subplots(3, 1, figsize=(9.2, 9.0), sharex=True)
        if current_error is not None:
            t_ce, current_error = _aligned_time_and_series(t, current_error)
            for idx in range(current_error.shape[1]):
                axes[0].plot(t_ce, current_error[:, idx], label=f"e_i_{idx+1}")
            axes[0].legend(loc="best", ncol=4, fontsize=8)
            _apply_tight_ylim(axes[0], [current_error])
        axes[0].set_ylabel("current err [A]")
        axes[0].grid(True, alpha=0.3)
        _disable_axis_offset(axes[0])

        wheel_error = wheel_omega - wheel_omega_ref
        for idx in range(4):
            axes[1].plot(t, wheel_error[:, idx], label=f"e_omega_{idx+1}")
        axes[1].set_ylabel("wheel err [rad/s]")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best", ncol=4, fontsize=8)
        _apply_tight_ylim(axes[1], [wheel_error])

        rate_series: list[np.ndarray] = []
        if current_ref_dot is not None:
            t_rd, current_ref_dot = _aligned_time_and_series(t, current_ref_dot)
            ref_dot_norm = np.linalg.norm(current_ref_dot, axis=1)
            axes[2].plot(t_rd, ref_dot_norm, label="||i_ref_dot||", linewidth=1.8)
            rate_series.append(ref_dot_norm)
        if current_rate_cmd is not None:
            t_rc, current_rate_cmd = _aligned_time_and_series(t, current_rate_cmd)
            rate_cmd_norm = np.linalg.norm(current_rate_cmd, axis=1)
            axes[2].plot(t_rc, rate_cmd_norm, label="||di_cmd/dt||", linewidth=1.8)
            rate_series.append(rate_cmd_norm)
        if current_rate_applied is not None:
            t_ra, current_rate_applied = _aligned_time_and_series(t, current_rate_applied)
            rate_applied_norm = np.linalg.norm(current_rate_applied, axis=1)
            axes[2].plot(t_ra, rate_applied_norm, "--", label="||di_applied/dt||", linewidth=1.8)
            rate_series.append(rate_applied_norm)
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("current-rate")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="best")
        if rate_series:
            _apply_tight_ylim(axes[2], rate_series)
        _disable_axis_offset(axes[2])
        fig.tight_layout()
        _save_figure(fig, save_path, "02_pose_body_tracking_trojnacki.png")
    else:
        fig, ax = plt.subplots(figsize=(7.8, 6.0))
        ax.plot(pose_ref[:, 0], pose_ref[:, 1], "--", linewidth=2.0, label="reference")
        ax.plot(pose[:, 0], pose[:, 1], linewidth=2.2, label="state")
        ax.scatter([pose[0, 0]], [pose[0, 1]], c="tab:green", s=50, label="start")
        ax.scatter([pose[-1, 0]], [pose[-1, 1]], c="tab:red", s=50, label="end")
        ax.set_title(f"Trojnacki Closed Loop: {controller_name}")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        _save_figure(fig, save_path, "01_pose_path_trojnacki.png")

        fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.2), sharex=True)
        axes[0].plot(t, pose_error_xy[:, 0], label="e_x")
        axes[0].plot(t, pose_error_xy[:, 1], label="e_y")
        axes[0].set_ylabel("pos err [m]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="best")
        _apply_tight_ylim(axes[0], [pose_error_xy[:, 0], pose_error_xy[:, 1]])

        axes[1].plot(t, yaw_error, color="tab:orange", label="e_yaw")
        axes[1].set_ylabel("yaw err [rad]")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best")
        _apply_tight_ylim(axes[1], [yaw_error])

        axes[2].plot(t, body[:, 0], label="v_x")
        axes[2].plot(t, body_target[:, 0], "--", label=body_labels[0])
        axes[2].plot(t, body[:, 1], label="omega_z")
        axes[2].plot(t, body_target[:, 1], "--", label=body_labels[1])
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("body")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="best", ncol=2)
        fig.tight_layout()
        _save_figure(fig, save_path, "02_pose_body_tracking_trojnacki.png")

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.2), sharex=True)
    for idx in range(4):
        axes[0].plot(t, wheel_omega[:, idx], label=f"omega_{idx+1}")
        axes[0].plot(t, wheel_omega_ref[:, idx], "--", alpha=0.85, label=f"omega_ref_{idx+1}")
    axes[0].set_ylabel("wheel speed [rad/s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", ncol=4, fontsize=8)

    wheel_error = wheel_omega - wheel_omega_ref
    for idx in range(4):
        axes[1].plot(t, wheel_error[:, idx], label=f"e_{idx+1}")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("speed err [rad/s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", ncol=4, fontsize=8)
    _apply_tight_ylim(axes[1], [wheel_error])
    fig.tight_layout()
    _save_figure(fig, save_path, "03_wheel_tracking_trojnacki.png")

    voltage = _optional_mapping_value(result.control, "voltage")
    torque = _optional_mapping_value(result.control, "torque")
    current_cmd = _optional_mapping_value(result.control, "current")
    current_state = np.asarray(result.signals["state_current"], dtype=float)
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 9.0), sharex=True)
    if voltage is not None:
        t_v, voltage = _aligned_time_and_series(t, voltage)
        for idx in range(voltage.shape[1]):
            axes[0].plot(t_v, voltage[:, idx], label=f"u_{idx+1}")
        axes[0].legend(loc="best", ncol=4, fontsize=8)
    axes[0].set_ylabel("voltage [V]")
    axes[0].grid(True, alpha=0.3)
    _disable_axis_offset(axes[0])

    if torque is not None:
        t_tau, torque = _aligned_time_and_series(t, torque)
        for idx in range(torque.shape[1]):
            axes[1].plot(t_tau, torque[:, idx], label=f"tau_{idx+1}")
        axes[1].legend(loc="best", ncol=4, fontsize=8)
    axes[1].set_ylabel("torque [Nm]")
    axes[1].grid(True, alpha=0.3)
    _disable_axis_offset(axes[1])

    for idx in range(current_state.shape[1]):
        axes[2].plot(t, current_state[:, idx], label=f"i_{idx+1}")
    if current_cmd is not None:
        t_i, current_cmd = _aligned_time_and_series(t, current_cmd)
        for idx in range(current_cmd.shape[1]):
            axes[2].plot(t_i, current_cmd[:, idx], "--", alpha=0.85, label=f"i_ref_{idx+1}")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("current [A]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best", ncol=4, fontsize=8)
    _disable_axis_offset(axes[2])
    fig.tight_layout()
    _save_figure(fig, save_path, "04_actuation_trojnacki.png")

    if is_identification_bench:
        adaptation_surface = _optional_mapping_value(result.diagnostics, "adaptation_surface")
        adaptation_regressor = _optional_mapping_value(result.diagnostics, "adaptation_regressor")
        adaptation_gate_scale = _optional_mapping_value(result.diagnostics, "adaptation_gate_scale")
        projection_active = _optional_mapping_value(result.diagnostics, "parameter_projection_active")
        adaptation_actuation_gate = _optional_mapping_value(result.diagnostics, "adaptation_actuation_gate")

        fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.8), sharex=True)
        if adaptation_surface is not None:
            t_s, adaptation_surface = _aligned_time_and_series(t, adaptation_surface)
            for idx in range(adaptation_surface.shape[1]):
                axes[0].plot(t_s, adaptation_surface[:, idx], label=f"res_{idx+1}")
            axes[0].legend(loc="best", ncol=4, fontsize=8)
            _apply_tight_ylim(axes[0], [adaptation_surface])
        axes[0].set_ylabel("regression residual")
        axes[0].grid(True, alpha=0.3)
        _disable_axis_offset(axes[0])

        regressor_series: list[np.ndarray] = []
        if adaptation_regressor is not None:
            regressor = np.asarray(adaptation_regressor, dtype=float)
            if regressor.ndim == 3 and regressor.shape[2] >= 2:
                n = min(len(t), regressor.shape[0])
                reg_r = np.linalg.norm(regressor[:n, :, 0], axis=1)
                reg_ke = np.linalg.norm(regressor[:n, :, 1], axis=1)
                axes[1].plot(t[:n], reg_r, label="||Y_R||", linewidth=1.8)
                axes[1].plot(t[:n], reg_ke, label="||Y_ke||", linewidth=1.8)
                regressor_series.extend([reg_r, reg_ke])
        axes[1].set_ylabel("regressor norm")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best")
        if regressor_series:
            _apply_tight_ylim(axes[1], regressor_series)
        _disable_axis_offset(axes[1])

        gate_series: list[np.ndarray] = []
        if adaptation_gate_scale is not None:
            gate = np.asarray(adaptation_gate_scale, dtype=float)
            if gate.ndim == 1:
                gate = gate[:, None]
            t_g, gate = _aligned_time_and_series(t, gate)
            gate_norm = np.linalg.norm(gate, axis=1)
            axes[2].plot(t_g, gate_norm, label="gate norm", linewidth=1.8)
            gate_series.append(gate_norm)
        if projection_active is not None:
            proj = np.asarray(projection_active, dtype=float)
            if proj.ndim == 1:
                proj = proj[:, None]
            t_p, proj = _aligned_time_and_series(t, proj)
            proj_norm = np.max(proj, axis=1)
            axes[2].plot(t_p, proj_norm, "--", label="projection active", linewidth=1.8)
            gate_series.append(proj_norm)
        if adaptation_actuation_gate is not None:
            act_gate = np.asarray(adaptation_actuation_gate, dtype=float)
            if act_gate.ndim == 1:
                act_gate = act_gate[:, None]
            t_ag, act_gate = _aligned_time_and_series(t, act_gate)
            act_gate_series = act_gate[:, 0]
            axes[2].plot(t_ag, act_gate_series, label="actuation gate", linewidth=1.8)
            gate_series.append(act_gate_series)
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("gate / health")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="best")
        if gate_series:
            _apply_tight_ylim(axes[2], gate_series)
        _disable_axis_offset(axes[2])
        fig.tight_layout()
        _save_figure(fig, save_path, "05_slip_solver_trojnacki.png")
    else:
        slip_ratio = _optional_mapping_value(result.signals, "lambda_i")
        slip_angle = _optional_mapping_value(result.signals, "alpha_i")
        solver_residual = _optional_mapping_value(result.signals, "solver_residual")
        solver_iterations = _optional_mapping_value(result.signals, "solver_iterations")
        fig, axes = plt.subplots(4, 1, figsize=(9.2, 10.0), sharex=True)
        if slip_ratio is not None:
            t_l, slip_ratio = _aligned_time_and_series(t, slip_ratio)
            for idx in range(slip_ratio.shape[1]):
                axes[0].plot(t_l, slip_ratio[:, idx], label=f"lambda_{idx+1}")
            axes[0].legend(loc="best", ncol=4, fontsize=8)
            _apply_tight_ylim(axes[0], [slip_ratio])
        axes[0].set_ylabel("slip ratio")
        axes[0].grid(True, alpha=0.3)

        if slip_angle is not None:
            t_a, slip_angle = _aligned_time_and_series(t, slip_angle)
            for idx in range(slip_angle.shape[1]):
                axes[1].plot(t_a, slip_angle[:, idx], label=f"alpha_{idx+1}")
            axes[1].legend(loc="best", ncol=4, fontsize=8)
            _apply_tight_ylim(axes[1], [slip_angle])
        axes[1].set_ylabel("slip angle [rad]")
        axes[1].grid(True, alpha=0.3)

        if solver_residual is not None:
            t_r, solver_residual = _aligned_time_and_series(t, solver_residual)
            for idx in range(solver_residual.shape[1]):
                axes[2].plot(t_r, solver_residual[:, idx], label=f"res_{idx+1}")
            axes[2].legend(loc="best", ncol=4, fontsize=8)
        axes[2].set_ylabel("solver res")
        axes[2].grid(True, alpha=0.3)
        _disable_axis_offset(axes[2])

        if solver_iterations is not None:
            t_it, solver_iterations = _aligned_time_and_series(t, solver_iterations)
            axes[3].plot(t_it, solver_iterations[:, 0], color="tab:red", label="iterations")
            axes[3].legend(loc="best")
        axes[3].set_xlabel("time [s]")
        axes[3].set_ylabel("solver it")
        axes[3].grid(True, alpha=0.3)
        fig.tight_layout()
        _save_figure(fig, save_path, "05_slip_solver_trojnacki.png")

    parameter_hat_internal = _optional_mapping_value(result.diagnostics, "parameter_hat_internal")
    parameter_true_internal = _optional_mapping_value(result.diagnostics, "parameter_true_internal")
    parameter_hat0_internal = _optional_mapping_value(result.diagnostics, "parameter_hat0_internal")
    parameter_labels = result.diagnostics.get("adaptive_parameter_labels")
    parameter_plot_labels = result.diagnostics.get("adaptive_parameter_plot_labels")
    if isinstance(parameter_labels, np.ndarray) and parameter_labels.ndim >= 2:
        parameter_labels = parameter_labels[0].tolist()
    if isinstance(parameter_plot_labels, np.ndarray) and parameter_plot_labels.ndim >= 2:
        parameter_plot_labels = parameter_plot_labels[0].tolist()
    if isinstance(parameter_labels, list) and parameter_labels and isinstance(parameter_labels[0], list):
        parameter_labels = parameter_labels[0]
    if isinstance(parameter_plot_labels, list) and parameter_plot_labels and isinstance(parameter_plot_labels[0], list):
        parameter_plot_labels = parameter_plot_labels[0]
    if parameter_hat_internal is not None and parameter_true_internal is not None:
        parameter_hat = np.asarray(parameter_hat_internal, dtype=float)
        parameter_true = np.asarray(parameter_true_internal, dtype=float)
        if parameter_hat.ndim == 1:
            parameter_hat = parameter_hat[:, None]
        if parameter_true.ndim == 1:
            parameter_true = np.broadcast_to(parameter_true.reshape(1, -1), parameter_hat.shape)
        parameter_count = int(parameter_hat.shape[1])
        if parameter_hat0_internal is not None:
            parameter_hat0 = np.asarray(parameter_hat0_internal, dtype=float)
            if parameter_hat0.ndim == 1:
                parameter_hat0 = parameter_hat0[None, :]
        else:
            parameter_hat0 = None
        parameter_dot_internal = _optional_mapping_value(result.diagnostics, "parameter_dot_internal")
        adaptation_gate_scale = _optional_mapping_value(result.diagnostics, "adaptation_gate_scale")
        projection_active = _optional_mapping_value(result.diagnostics, "parameter_projection_active")

        if not isinstance(parameter_labels, list) or len(parameter_labels) != parameter_count:
            parameter_labels = [f"param_{idx+1}" for idx in range(parameter_count)]
        if not isinstance(parameter_plot_labels, list) or len(parameter_plot_labels) != parameter_count:
            parameter_plot_labels = [f"{label} hat" for label in parameter_labels]

        fig, axes = plt.subplots(parameter_count + 1, 1, figsize=(9.2, 2.4 * (parameter_count + 1) + 0.4), sharex=True)
        if not isinstance(axes, np.ndarray):
            axes = np.asarray([axes], dtype=object)
        for idx in range(parameter_count):
            ax = axes[idx]
            estimate = np.asarray(parameter_hat[:, idx], dtype=float).reshape(-1)
            true_value = float(np.asarray(parameter_true[0, idx], dtype=float))
            init_value = None if parameter_hat0 is None else float(np.asarray(parameter_hat0[0, idx], dtype=float))
            ax.plot(t[: estimate.shape[0]], estimate, label="estimate", linewidth=2.0)
            ax.axhline(true_value, color="tab:green", linestyle="--", linewidth=1.6, label="true")
            if init_value is not None and np.isfinite(init_value):
                ax.axhline(init_value, color="tab:orange", linestyle=":", linewidth=1.6, label="initial")
            ax.set_ylabel(str(parameter_plot_labels[idx]))
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            ylim_series = [estimate]
            ylim_series.append(np.array([true_value], dtype=float))
            if init_value is not None and np.isfinite(init_value):
                ylim_series.append(np.array([init_value], dtype=float))
            _apply_tight_ylim(ax, ylim_series)

        parameter_dot_norm = np.zeros(1, dtype=float)
        if parameter_dot_internal is not None:
            parameter_dot = np.asarray(parameter_dot_internal, dtype=float)
            if parameter_dot.ndim == 1:
                parameter_dot = parameter_dot[:, None]
            t_dot, parameter_dot = _aligned_time_and_series(t, parameter_dot)
            parameter_dot_norm = np.linalg.norm(parameter_dot, axis=1)
            axes[-1].plot(t_dot, parameter_dot_norm, label="||parameter_dot||", color="tab:blue", linewidth=2.0)

        gate_ax = axes[-1].twinx()
        gate_series = []
        if adaptation_gate_scale is not None:
            gate = np.asarray(adaptation_gate_scale, dtype=float)
            if gate.ndim == 1:
                gate = gate[:, None]
            t_gate, gate = _aligned_time_and_series(t, gate)
            gate_norm = np.linalg.norm(gate, axis=1)
            gate_ax.plot(t_gate, gate_norm, label="gate norm", color="tab:purple")
            gate_series.append(gate_norm)
        if projection_active is not None:
            proj = np.asarray(projection_active, dtype=float)
            if proj.ndim == 1:
                proj = proj[:, None]
            t_proj, proj = _aligned_time_and_series(t, proj)
            projection_norm = np.max(proj, axis=1)
            gate_ax.plot(t_proj, projection_norm, label="projection active", color="tab:red", linestyle="--")
            gate_series.append(projection_norm)
        axes[-1].set_xlabel("time [s]")
        axes[-1].set_ylabel("||parameter_dot||")
        gate_ax.set_ylabel("gate / projection")
        axes[-1].grid(True, alpha=0.3)
        handles_left, labels_left = axes[-1].get_legend_handles_labels()
        handles_right, labels_right = gate_ax.get_legend_handles_labels()
        if handles_left or handles_right:
            axes[-1].legend(handles_left + handles_right, labels_left + labels_right, loc="best")
        _apply_tight_ylim(axes[-1], [parameter_dot_norm])
        if gate_series:
            _apply_tight_ylim(gate_ax, gate_series)
        fig.tight_layout()
        _save_figure(fig, save_path, "06_parameter_estimation_trojnacki.png")

    print(f"Generated diagnostic plots for {controller_name}.")
    if save_path is not None:
        print(f"Saved plots to {save_path}")
    if "agg" in plt.get_backend().lower():
        plt.close("all")
    else:
        plt.show()


run_closed_loop = run_closed_loop_trojnacki
plot_result = plot_result_trojnacki


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        choices=sorted(CONTROLLERS),
        default="joint_pd_trojnacki",
    )
    parser.add_argument("--scenario-file", default="ros2_ws/src/scout_scenarios/config/straight_accel_decel.yaml")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--gains-profile", default="")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    result = run_closed_loop_trojnacki(
        controller_name=args.controller,
        scenario_file=args.scenario_file,
        duration=args.duration,
        dt=args.dt,
        gains_file=args.gains_file,
        gains_profile=args.gains_profile,
    )
    print(result.summary)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result.to_serializable(), indent=2), encoding="utf-8")
        print(f"Saved Trojnacki closed-loop result to {output_path}")
    if not args.no_plots:
        plot_result_trojnacki(result, args.controller, args.save_dir)


if __name__ == "__main__":
    main()
