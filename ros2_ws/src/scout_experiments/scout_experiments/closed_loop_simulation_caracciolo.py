# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Closed-loop execution and plotting helpers for Caracciolo controllers.

This script is both a reusable API and a CLI utility: it instantiates the
requested Caracciolo plant/controller combination, runs one closed-loop
simulation, and optionally generates the diagnostic figures that many reports
reuse as raw visual artifacts.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from scout_controllers.common_math import normalize_angle
from scout_controllers.controllers_caracciolo import CONTROLLERS_CARACCIOLO
from scout_controllers.gains import default_caracciolo_gains_file, load_gains_profile
from scout_experiments.caracciolo_real_rover_bridge import CaraccioloRealRoverBridge
from scout_experiments.simulation_engine_caracciolo import ClosedLoopSimulator
from scout_model_caracciolo.extended_fl_model_bridge import CaraccioloExtendedFLModelBridge
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_scenarios.trajectory_generator_caracciolo import TrajectoryGenerator


CONTROLLERS = CONTROLLERS_CARACCIOLO

CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES = {
    "adaptive_backstepping_caracciolo",
    "adaptive_backstepping_caracciolo_tracking",
    "adaptive_backstepping_caracciolo_identification",
}

CARACCIOLO_CONTROLLER_NAMES = {
    "joint_pd_caracciolo",
    "computed_torque_caracciolo",
    "backstepping_caracciolo",
    "feedback_linearization_caracciolo",
} | CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES

CARACCIOLO_PLANT_MODELS = {"caracciolo", "caracciolo_real_rover"}

CARACCIOLO_EXTENDED_BRIDGE_CONTROLLERS = {
    "feedback_linearization_caracciolo",
}

REAL_ROVER_MODEL_KWARGS = {
    "realism_profile_key",
    "realism_profile_title",
    "realism_note",
    "torque_limit",
    "virtual_input_limit",
    "actuator_time_constant",
    "command_delay",
    "sensor_delay",
    "state_noise_std",
    "random_seed",
}

CARACCIOLO_PURE_POSTURE_REFERENCE_CONTROLLERS = {
    "joint_pd_caracciolo",
    "computed_torque_caracciolo",
    "backstepping_caracciolo",
    "feedback_linearization_caracciolo",
} | CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES


def _is_caracciolo_plant_model(plant_model: str) -> bool:
    """Return ``True`` when the requested plant id belongs to the Caracciolo branch."""
    return plant_model in CARACCIOLO_PLANT_MODELS


def _instantiate_caracciolo_model(controller_name: str, plant_model: str, model_kwargs: dict[str, object]):
    """Build the proper Caracciolo bridge, optionally wrapped by realism."""
    if plant_model == "caracciolo_real_rover":
        base_kwargs = {key: value for key, value in model_kwargs.items() if key not in REAL_ROVER_MODEL_KWARGS}
        realism_kwargs = {key: value for key, value in model_kwargs.items() if key in REAL_ROVER_MODEL_KWARGS}
    else:
        base_kwargs = dict(model_kwargs)
        realism_kwargs = {}

    if controller_name in CARACCIOLO_EXTENDED_BRIDGE_CONTROLLERS:
        base_model = CaraccioloExtendedFLModelBridge(**base_kwargs)
    else:
        base_model = CaraccioloReducedTorqueModelBridge(**base_kwargs)

    if plant_model == "caracciolo_real_rover":
        model = CaraccioloRealRoverBridge(base_model, **realism_kwargs)
    else:
        model = base_model

    setattr(
        model,
        "_pure_posture_reference",
        controller_name in CARACCIOLO_PURE_POSTURE_REFERENCE_CONTROLLERS,
    )
    return model


def run_closed_loop(
    controller_name: str,
    scenario_file: str,
    duration: float | None = None,
    dt: float = 0.005,
    gains_file: str | None = None,
    gains_profile: str | None = None,
    plant_model: str = "caracciolo",
    model_kwargs: dict[str, object] | None = None,
):
    """Instantiate model, controller, and scenario, then run one simulation."""
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)
    if plant_model not in CARACCIOLO_PLANT_MODELS:
        raise ValueError(f"{controller_name} requires a Caracciolo plant model")
    if controller_name not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller_name}")

    model = _instantiate_caracciolo_model(controller_name, plant_model, model_kwargs)
    trajectory = TrajectoryGenerator.from_yaml(scenario_file, model=model)
    gains_path = gains_file or default_caracciolo_gains_file()
    gains = load_gains_profile(gains_path, controller_name, gains_profile, strict=True)
    controller_cls = CONTROLLERS[controller_name]
    controller = controller_cls(model, gains)
    simulator = ClosedLoopSimulator(model, controller, trajectory)
    return simulator.run(duration=duration, dt=dt)


def _save_figure(fig: plt.Figure, save_dir: Path | None, filename: str) -> None:
    """Persist a figure only when an output directory was requested."""
    if save_dir is None:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / filename, dpi=150, bbox_inches="tight")


def _integrate_from_rate(t: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Numerically integrate a sampled rate history with trapezoidal quadrature."""
    dt = np.diff(t)
    integral = np.zeros_like(rate)
    if len(t) <= 1:
        return integral
    integral[1:] = np.cumsum(0.5 * (rate[1:] + rate[:-1]) * dt[:, None], axis=0)
    return integral


def _aligned_time_and_series(t: np.ndarray, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim one logged series so it matches the available time horizon."""
    arr = np.asarray(series, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = min(len(t), arr.shape[0])
    return np.asarray(t[:n], dtype=float), np.asarray(arr[:n], dtype=float)


def _optional_mapping_value(mapping: dict[str, np.ndarray], key: str) -> np.ndarray | None:
    """Fetch one logged signal if present and normalize it to ``ndarray``."""
    if key not in mapping:
        return None
    return np.asarray(mapping[key], dtype=float)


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


def _series_max_abs(series_list: list[np.ndarray]) -> float:
    max_abs = 0.0
    for series in series_list:
        arr = np.asarray(series, dtype=float).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            max_abs = max(max_abs, float(np.max(np.abs(finite))))
    return max_abs


def _annotate_near_zero(ax, message: str) -> None:
    ax.text(
        0.98,
        0.92,
        message,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8, "edgecolor": "#b0b0b0"},
    )


def _caracciolo_plot_pose_reference(
    *,
    controller_name: str,
    plant_model: str,
    diagnostics: dict[str, np.ndarray],
    signals: dict[str, np.ndarray],
    task_mode_code: np.ndarray | None,
    lookahead_state: np.ndarray | None,
    ref_lookahead: np.ndarray | None,
    ref_pose: np.ndarray,
) -> tuple[np.ndarray, bool]:
    tracking_pose = _optional_mapping_value(signals, "tracking_reference_pose")
    if not _is_caracciolo_plant_model(plant_model) or tracking_pose is None:
        return np.asarray(ref_pose, dtype=float), False

    reduced_path_case = any(
        _optional_mapping_value(diagnostics, key) is not None
        for key in ("path_tangential_error", "path_lateral_error", "path_heading_error")
    )
    mode_arr = None if task_mode_code is None else np.asarray(task_mode_code, dtype=float).reshape(-1)
    fl_path_case = (
        controller_name == "feedback_linearization_caracciolo"
        and lookahead_state is not None
        and ref_lookahead is not None
        and mode_arr is not None
        and mode_arr.size > 0
        and bool(np.all(np.isclose(mode_arr, 2.0) | np.isclose(mode_arr, 3.0)))
    )
    if reduced_path_case or fl_path_case:
        return tracking_pose, True
    return np.asarray(ref_pose, dtype=float), False


def pose_reference_for_report(result, controller_name: str, plant_model: str = "caracciolo") -> np.ndarray:
    """Choose the pose reference that best reflects the active control objective."""
    ref_pose = np.asarray(result.reference["pose"], dtype=float)
    diagnostics = result.diagnostics
    lookahead_state = _optional_mapping_value(result.signals, "lookahead_output")
    ref_lookahead = _optional_mapping_value(result.reference, "lookahead_output")
    task_mode_code = _optional_mapping_value(diagnostics, "task_mode_code")
    pose_ref, _uses_tracking_pose_reference = _caracciolo_plot_pose_reference(
        controller_name=controller_name,
        plant_model=plant_model,
        diagnostics=diagnostics,
        signals=result.signals,
        task_mode_code=task_mode_code,
        lookahead_state=lookahead_state,
        ref_lookahead=ref_lookahead,
        ref_pose=ref_pose,
    )
    return pose_ref


def plot_result(result, controller_name: str, save_dir: str | None = None, plant_model: str = "caracciolo") -> None:
    """Generate the standard Caracciolo diagnostic plots for one simulation."""
    t = result.time
    state = result.state
    pose_state = _optional_mapping_value(result.signals, "state_pose")
    if pose_state is None:
        pose_state = state[:, 0:3]
    body_state = _optional_mapping_value(result.signals, "state_body")
    if body_state is None:
        body_state = np.stack([state[:, 3], state[:, 5]], axis=1)
    wheel_speed_state = _optional_mapping_value(result.signals, "state_wheel_omega")
    if wheel_speed_state is None:
        wheel_speed_state = state[:, 6:10]
    current_state = _optional_mapping_value(result.signals, "state_current")
    if current_state is None:
        current_state = state[:, 10:14]
    lookahead_state = _optional_mapping_value(result.signals, "lookahead_output")
    ref_body_dot = result.reference["body_dot"]
    ref_body = result.reference["body"]
    ref_pose = result.reference["pose"]
    ref_lookahead = np.asarray(result.reference["lookahead_output"], dtype=float)
    wheel_theta_ref = result.reference["wheel_theta"]
    wheel_ref = result.reference["wheel_omega"]
    control_voltage = _optional_mapping_value(result.control, "voltage")
    control_torque = _optional_mapping_value(result.control, "torque")
    control_u = _optional_mapping_value(result.control, "u_cmd")
    control_current = _optional_mapping_value(result.control, "current")
    slip_ratio = _optional_mapping_value(result.signals, "slip_ratio")
    slip_angle = _optional_mapping_value(result.signals, "slip_angle")
    f_long = _optional_mapping_value(result.signals, "f_long")
    f_lat = _optional_mapping_value(result.signals, "f_lat")
    f_normal = _optional_mapping_value(result.signals, "f_normal")
    tau_state = _optional_mapping_value(result.signals, "tau_state")
    diagnostics = result.diagnostics
    power_arr = _optional_mapping_value(result.diagnostics, "power")
    power = None if power_arr is None else power_arr[:, 0]
    save_path = None if save_dir is None else Path(save_dir)

    wheel_speed_error = wheel_speed_state - wheel_ref
    body_cmd = _optional_mapping_value(diagnostics, "body_cmd")
    body_cmd_dot = _optional_mapping_value(diagnostics, "body_cmd_dot")
    body_cmd_raw = _optional_mapping_value(diagnostics, "body_cmd_raw")
    body_cmd_raw_dot = _optional_mapping_value(diagnostics, "body_cmd_raw_dot")
    body_cmd_filtered = _optional_mapping_value(diagnostics, "body_cmd_filtered")
    body_cmd_dot_filtered = _optional_mapping_value(diagnostics, "body_cmd_dot_filtered")
    pose_error_body = _optional_mapping_value(diagnostics, "pose_error")
    e_theta = _optional_mapping_value(diagnostics, "e_theta")
    e_omega = _optional_mapping_value(diagnostics, "e_omega")
    dI_cmd = _optional_mapping_value(diagnostics, "dI_cmd")
    wheel_theta = _optional_mapping_value(diagnostics, "theta_i")
    if wheel_theta is None:
        wheel_theta = _integrate_from_rate(t, wheel_speed_state)
    fl_condition = _optional_mapping_value(diagnostics, "decoupling_condition")
    fl_rank = _optional_mapping_value(diagnostics, "decoupling_rank")
    fl_scale = _optional_mapping_value(diagnostics, "governor_scale")
    fl_mode = _optional_mapping_value(diagnostics, "supervisor_mode")
    fl_valid = _optional_mapping_value(diagnostics, "fl_validity_flag")
    fl_fallback = _optional_mapping_value(diagnostics, "fl_fallback_flag")
    task_supervision = _optional_mapping_value(diagnostics, "task_supervision_flag")
    task_mode_code = _optional_mapping_value(diagnostics, "task_mode_code")
    lookahead_error_0 = _optional_mapping_value(diagnostics, "lookahead_error_0")
    lookahead_error_1 = _optional_mapping_value(diagnostics, "lookahead_error_1")
    lookahead_error_2 = _optional_mapping_value(diagnostics, "lookahead_error_2")
    fl_error_0 = _optional_mapping_value(diagnostics, "fl_error_0")
    fl_error_1 = _optional_mapping_value(diagnostics, "fl_error_1")
    fl_error_2 = _optional_mapping_value(diagnostics, "fl_error_2")
    fl_error_3 = _optional_mapping_value(diagnostics, "fl_error_3")
    if lookahead_error_0 is None:
        lookahead_error_0 = fl_error_0
    if lookahead_error_1 is None:
        lookahead_error_1 = fl_error_1
    if lookahead_error_2 is None:
        lookahead_error_2 = fl_error_2
    virtual_input = _optional_mapping_value(diagnostics, "virtual_input")
    jerk_command = _optional_mapping_value(diagnostics, "jerk_command")
    caracciolo_profile = _is_caracciolo_plant_model(plant_model)
    filtered_body_label = "cmd_filt" if body_cmd_raw is not None else "cmd"
    filtered_accel_label = "cmd_filt" if body_cmd_raw_dot is not None else "cmd"
    plot_pose_ref, uses_tracking_pose_reference = _caracciolo_plot_pose_reference(
        controller_name=controller_name,
        plant_model=plant_model,
        diagnostics=diagnostics,
        signals=result.signals,
        task_mode_code=task_mode_code,
        lookahead_state=lookahead_state,
        ref_lookahead=ref_lookahead,
        ref_pose=ref_pose,
    )

    pose_error_world = pose_state[:, 0:2] - plot_pose_ref[:, 0:2]
    yaw_error = _continuous_angle_error(pose_state[:, 2], plot_pose_ref[:, 2])

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    mode_arr = None
    is_posture_case = False
    is_fl_path_case = False
    if task_mode_code is not None:
        mode_arr = np.asarray(task_mode_code, dtype=float).reshape(-1)
        is_posture_case = mode_arr.size > 0 and bool(np.all(np.isclose(mode_arr, 1.0)))
        is_fl_path_case = (
            controller_name == "feedback_linearization_caracciolo"
            and lookahead_state is not None
            and ref_lookahead is not None
            and mode_arr.size > 0
            and bool(np.all(np.isclose(mode_arr, 2.0) | np.isclose(mode_arr, 3.0)))
        )
    elif ref_pose.shape[0] > 0:
        is_posture_case = bool(np.allclose(ref_pose, ref_pose[0:1]))
    if is_fl_path_case:
        ax.plot(lookahead_state[:, 0], lookahead_state[:, 1], label="rover output")
    else:
        ax.plot(pose_state[:, 0], pose_state[:, 1], label="rover")
    if is_posture_case:
        goal = np.asarray(ref_pose[-1], dtype=float)
        ax.scatter([goal[0]], [goal[1]], marker="x", s=80, label="goal")
        arrow_scale = max(
            0.08,
            0.06 * max(np.ptp(pose_state[:, 0]), np.ptp(pose_state[:, 1]), 1.0),
        )
        ax.quiver(
            goal[0],
            goal[1],
            arrow_scale * np.cos(goal[2]),
            arrow_scale * np.sin(goal[2]),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.004,
            color="tab:orange",
            label="goal yaw",
        )
    elif is_fl_path_case:
        ax.plot(ref_lookahead[:, 0], ref_lookahead[:, 1], "--", label="reference")
    elif uses_tracking_pose_reference:
        ax.plot(plot_pose_ref[:, 0], plot_pose_ref[:, 1], "--", label="projected path reference")
    else:
        ax.plot(ref_pose[:, 0], ref_pose[:, 1], "--", label="reference")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    if is_fl_path_case:
        ax.set_title("Planar trajectory (look-ahead output)")
    elif uses_tracking_pose_reference:
        ax.set_title("Planar trajectory relative to projected path reference")
    else:
        ax.set_title("Planar trajectory")
    _save_figure(fig, save_path, "01_planar_trajectory.png")

    fig = plt.figure(figsize=(10, 8))
    axes = fig.subplots(3, 1, sharex=True)
    axes[0].plot(t, pose_error_world[:, 0], label="x - x_ref")
    axes[0].plot(t, pose_error_world[:, 1], label="y - y_ref")
    axes[0].grid(True)
    axes[0].legend()
    axes[0].set_ylabel("[m]")
    pose_error_title = "Pose tracking errors"
    if uses_tracking_pose_reference:
        pose_error_title = "Pose tracking errors relative to projected path reference"
    axes[0].set_title(pose_error_title)
    if pose_error_body is not None:
        axes[1].plot(t, pose_error_body[:, 0], label="e_x body")
        axes[1].plot(t, pose_error_body[:, 1], label="e_y body")
        axes[1].grid(True)
        axes[1].legend()
        axes[1].set_ylabel("[m]")
    else:
        axes[1].axis("off")
    axes[2].plot(t[: yaw_error.shape[0]], yaw_error, label="yaw error (continuous)")
    axes[2].grid(True)
    axes[2].legend()
    axes[2].set_xlabel("t [s]")
    axes[2].set_ylabel("[rad]")
    fig.tight_layout()
    _save_figure(fig, save_path, "02_pose_errors.png")

    fig = plt.figure(figsize=(10, 8))
    axes = fig.subplots(3, 1, sharex=True)
    axes[0].plot(t, body_state[:, 0], label="v_x")
    axes[0].plot(t, ref_body[:, 0], "--", label="v_x_ref")
    if body_cmd is not None:
        axes[0].plot(t, body_cmd[:, 0], ":", label=f"v_x_{filtered_body_label}")
    axes[0].grid(True)
    axes[0].legend()
    axes[0].set_ylabel("[m/s]")
    axes[0].set_title("Body tracking")
    axes[1].plot(t, body_state[:, 1], label="omega_z")
    axes[1].plot(t, ref_body[:, 1], "--", label="omega_z_ref")
    if body_cmd is not None:
        axes[1].plot(t, body_cmd[:, 1], ":", label=f"omega_z_{filtered_body_label}")
    axes[1].grid(True)
    axes[1].legend()
    axes[1].set_ylabel("[rad/s]")
    if controller_name == "computed_torque_caracciolo" and body_cmd is not None:
        axes[2].plot(t, body_state[:, 0] - body_cmd[:, 0], label="v_x - v_x_cmd_filt")
        axes[2].plot(t, body_state[:, 1] - body_cmd[:, 1], label="omega_z - omega_z_cmd_filt")
        axes[2].set_ylabel("inner tracking error")
    else:
        axes[2].plot(t, body_state[:, 0] - ref_body[:, 0], label="v_x error")
        axes[2].plot(t, body_state[:, 1] - ref_body[:, 1], label="omega_z error")
        axes[2].set_ylabel("tracking error")
    axes[2].grid(True)
    axes[2].legend()
    axes[2].set_xlabel("t [s]")
    _apply_tight_ylim(axes[0], [body_state[:, 0], ref_body[:, 0], body_cmd[:, 0]] if body_cmd is not None else [body_state[:, 0], ref_body[:, 0]])
    _apply_tight_ylim(axes[1], [body_state[:, 1], ref_body[:, 1], body_cmd[:, 1]] if body_cmd is not None else [body_state[:, 1], ref_body[:, 1]])
    error_series = [body_state[:, 0] - body_cmd[:, 0], body_state[:, 1] - body_cmd[:, 1]] if controller_name == "computed_torque_caracciolo" and body_cmd is not None else [body_state[:, 0] - ref_body[:, 0], body_state[:, 1] - ref_body[:, 1]]
    _apply_tight_ylim(axes[2], error_series)
    fig.tight_layout()
    _save_figure(fig, save_path, "03_body_tracking.png")

    if body_cmd_dot is not None:
        fig = plt.figure(figsize=(10, 6))
        axes = fig.subplots(2, 1, sharex=True)
        axes[0].plot(t, ref_body_dot[:, 0], "--", label="a_x_ref")
        axes[0].plot(t, body_cmd_dot[:, 0], label=f"a_x_{filtered_accel_label}")
        axes[0].grid(True)
        axes[0].legend()
        axes[0].set_ylabel("[m/s^2]")
        axes[0].set_title("Requested body accelerations")
        axes[1].plot(t, ref_body_dot[:, 1], "--", label="yaw_acc_ref")
        axes[1].plot(t, body_cmd_dot[:, 1], label=f"yaw_acc_{filtered_accel_label}")
        axes[1].grid(True)
        axes[1].legend()
        axes[1].set_xlabel("t [s]")
        axes[1].set_ylabel("[rad/s^2]")
        _apply_tight_ylim(axes[0], [ref_body_dot[:, 0], body_cmd_dot[:, 0]], zero_floor=1.0e-3)
        _apply_tight_ylim(axes[1], [ref_body_dot[:, 1], body_cmd_dot[:, 1]], zero_floor=1.0e-3)
        if _series_max_abs([ref_body_dot[:, 0], body_cmd_dot[:, 0]]) <= 1.0e-8:
            _annotate_near_zero(axes[0], "reference and controller request are effectively zero")
        if _series_max_abs([ref_body_dot[:, 1], body_cmd_dot[:, 1]]) <= 1.0e-8:
            _annotate_near_zero(axes[1], "reference and controller request are effectively zero")
        fig.tight_layout()
        _save_figure(fig, save_path, "04_body_acceleration_requests.png")

    if caracciolo_profile:
        if lookahead_state is not None and ref_lookahead is not None:
            fig = plt.figure(figsize=(10, 6))
            axes = fig.subplots(2, 1, sharex=True)
            axes[0].plot(t, lookahead_state[:, 0], label="D_x")
            axes[0].plot(t, ref_lookahead[:, 0], "--", label="D_x_ref")
            axes[0].grid(True)
            axes[0].legend()
            axes[0].set_ylabel("[m]")
            axes[0].set_title("Look-ahead point tracking")
            axes[1].plot(t, lookahead_state[:, 1], label="D_y")
            axes[1].plot(t, ref_lookahead[:, 1], "--", label="D_y_ref")
            axes[1].grid(True)
            axes[1].legend()
            axes[1].set_ylabel("[m]")
            axes[1].set_xlabel("t [s]")
            fig.tight_layout()
            _save_figure(fig, save_path, "05_lookahead_output_tracking.png")

        fig = plt.figure(figsize=(10, 8))
        axes = fig.subplots(3, 1, sharex=True)
        if lookahead_error_0 is not None:
            t_e0, lookahead_error_0_aligned = _aligned_time_and_series(t, lookahead_error_0)
            for idx in range(lookahead_error_0_aligned.shape[1]):
                axes[0].plot(t_e0, lookahead_error_0_aligned[:, idx], label=f"e_D_{idx + 1}")
            axes[0].grid(True)
            axes[0].legend()
            axes[0].set_ylabel("[m]")
            axes[0].set_title("Look-ahead output error chain")
        else:
            axes[0].axis("off")
        if lookahead_error_1 is not None:
            t_e1, lookahead_error_1_aligned = _aligned_time_and_series(t, lookahead_error_1)
            for idx in range(lookahead_error_1_aligned.shape[1]):
                axes[1].plot(t_e1, lookahead_error_1_aligned[:, idx], label=f"d/dt e_D_{idx + 1}")
            axes[1].grid(True)
            axes[1].legend()
            axes[1].set_ylabel("[m/s]")
        else:
            axes[1].axis("off")
        if lookahead_error_2 is not None:
            t_e2, lookahead_error_2_aligned = _aligned_time_and_series(t, lookahead_error_2)
            for idx in range(lookahead_error_2_aligned.shape[1]):
                axes[2].plot(t_e2, lookahead_error_2_aligned[:, idx], label=f"d^2/dt^2 e_D_{idx + 1}")
            axes[2].grid(True)
            axes[2].legend()
            axes[2].set_ylabel("[m/s^2]")
            axes[2].set_xlabel("t [s]")
        else:
            axes[2].axis("off")
        fig.tight_layout()
        _save_figure(fig, save_path, "06_lookahead_error_chain.png")

        fig = plt.figure(figsize=(10, 6))
        axes = fig.subplots(2, 1, sharex=True)
        figure_07_name = "07_virtual_input_tracking.png"
        if virtual_input is not None:
            t_u, virtual_input_aligned = _aligned_time_and_series(t, virtual_input)
            axes[0].plot(t_u, virtual_input_aligned[:, 0], label="v_1")
            if virtual_input_aligned.shape[1] > 1:
                axes[0].plot(t_u, virtual_input_aligned[:, 1], label="v_2")
            axes[0].grid(True)
            axes[0].legend()
            axes[0].set_ylabel("virtual input")
            axes[0].set_title("Feedback-linearization virtual inputs")
        elif controller_name in {
            "joint_pd_caracciolo",
            "computed_torque_caracciolo",
            "backstepping_caracciolo",
            *CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES,
        } and control_torque is not None:
            t_tau, control_torque_aligned = _aligned_time_and_series(t, control_torque)
            axes[0].plot(t_tau, control_torque_aligned[:, 0], label="tau1")
            if control_torque_aligned.shape[1] > 1:
                axes[0].plot(t_tau, control_torque_aligned[:, 1], label="tau2")
            axes[0].grid(True)
            axes[0].legend()
            axes[0].set_ylabel("[Nm]")
            axes[0].set_title("Wheel-side torque commands")
            figure_07_name = "07_torque_tracking.png"
        else:
            axes[0].axis("off")
        if jerk_command is not None:
            t_j, jerk_command_aligned = _aligned_time_and_series(t, jerk_command)
            axes[1].plot(t_j, jerk_command_aligned[:, 0], label="r_1")
            if jerk_command_aligned.shape[1] > 1:
                axes[1].plot(t_j, jerk_command_aligned[:, 1], label="r_2")
            axes[1].grid(True)
            axes[1].legend()
            axes[1].set_ylabel("reference jerk")
            axes[1].set_xlabel("t [s]")
        elif controller_name in {
            "joint_pd_caracciolo",
            "computed_torque_caracciolo",
            "backstepping_caracciolo",
            *CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES,
        } and control_u is not None:
            t_u_cmd, control_u_aligned = _aligned_time_and_series(t, control_u)
            axes[1].plot(t_u_cmd, control_u_aligned[:, 0], label="u_1 = eta1_dot_cmd")
            if control_u_aligned.shape[1] > 1:
                axes[1].plot(t_u_cmd, control_u_aligned[:, 1], label="u_2 = eta2_dot_cmd")
            axes[1].grid(True)
            axes[1].legend()
            axes[1].set_ylabel("reduced-channel command")
            axes[1].set_xlabel("t [s]")
        else:
            axes[1].axis("off")
        fig.tight_layout()
        _save_figure(fig, save_path, figure_07_name)

        if controller_name in CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES:
            mass_hat = _optional_mapping_value(diagnostics, "mass_hat")
            jc_hat = _optional_mapping_value(diagnostics, "jc_hat")
            terrain_mu_hat = _optional_mapping_value(diagnostics, "terrain_mu_hat")
            terrain_f_r_hat = _optional_mapping_value(diagnostics, "terrain_f_r_hat")
            mass_true = _optional_mapping_value(diagnostics, "mass_true")
            jc_true = _optional_mapping_value(diagnostics, "jc_true")
            terrain_mu_true = _optional_mapping_value(diagnostics, "terrain_mu_true")
            terrain_f_r_true = _optional_mapping_value(diagnostics, "terrain_f_r_true")
            mass_nominal = _optional_mapping_value(diagnostics, "mass_nominal")
            jc_nominal = _optional_mapping_value(diagnostics, "jc_nominal")
            terrain_mu_nominal = _optional_mapping_value(diagnostics, "terrain_mu_nominal")
            terrain_f_r_nominal = _optional_mapping_value(diagnostics, "terrain_f_r_nominal")
            if any(series is not None for series in (mass_hat, jc_hat, terrain_mu_hat, terrain_f_r_hat)):
                fig = plt.figure(figsize=(10, 10))
                axes = fig.subplots(4, 1, sharex=True)
                panels = (
                    (axes[0], mass_hat, "mass_hat", mass_true, mass_nominal, "mass [kg]"),
                    (axes[1], jc_hat, "J_c_hat", jc_true, jc_nominal, "J_c [kg]"),
                    (axes[2], terrain_mu_hat, "terrain_mu_hat", terrain_mu_true, terrain_mu_nominal, "terrain_mu [-]"),
                    (axes[3], terrain_f_r_hat, "terrain_f_r_hat", terrain_f_r_true, terrain_f_r_nominal, "terrain_f_r [-]"),
                )
                for ax, series, label, truth, nominal, ylabel in panels:
                    if series is None:
                        ax.axis("off")
                        continue
                    t_s, series_aligned = _aligned_time_and_series(t, series)
                    ax.plot(t_s, series_aligned[:, 0], label=label)
                    if truth is not None:
                        ax.axhline(
                            float(np.asarray(truth, dtype=float).reshape(-1)[-1]),
                            linestyle="--",
                            color="tab:orange",
                            alpha=0.7,
                            label="true",
                        )
                    if nominal is not None:
                        ax.axhline(
                            float(np.asarray(nominal, dtype=float).reshape(-1)[-1]),
                            linestyle=":",
                            color="#444444",
                            alpha=0.8,
                            label="nominal",
                        )
                    ax.grid(True)
                    ax.legend()
                    ax.set_ylabel(ylabel)
                    _apply_tight_ylim(
                        ax,
                        [
                            series_aligned[:, 0],
                            np.asarray([] if truth is None else np.asarray(truth, dtype=float).reshape(-1), dtype=float),
                            np.asarray([] if nominal is None else np.asarray(nominal, dtype=float).reshape(-1), dtype=float),
                        ],
                        zero_floor=1.0e-6,
                    )
                    _disable_axis_offset(ax)
                axes[0].set_title("Adaptive rover and terrain parameter estimates")
                axes[-1].set_xlabel("t [s]")
                fig.tight_layout()
                _save_figure(fig, save_path, "08_parameter_estimates.png")

        if (
            controller_name == "computed_torque_caracciolo"
            and body_cmd_raw is not None
            and body_cmd_filtered is not None
        ):
            fig = plt.figure(figsize=(11, 8))
            axes = fig.subplots(2, 2, sharex=True)
            axes = axes.flatten()
            t_raw, body_cmd_raw_aligned = _aligned_time_and_series(t, body_cmd_raw)
            t_filt, body_cmd_filtered_aligned = _aligned_time_and_series(t, body_cmd_filtered)
            axes[0].plot(t_raw, body_cmd_raw_aligned[:, 0], "--", label="v_x_raw")
            axes[0].plot(t_filt, body_cmd_filtered_aligned[:, 0], label="v_x_filt")
            axes[0].grid(True)
            axes[0].legend()
            axes[0].set_ylabel("[m/s]")
            axes[0].set_title("Command filter dynamics")
            axes[1].plot(t_raw, body_cmd_raw_aligned[:, 1], "--", label="omega_z_raw")
            axes[1].plot(t_filt, body_cmd_filtered_aligned[:, 1], label="omega_z_filt")
            axes[1].grid(True)
            axes[1].legend()
            axes[1].set_ylabel("[rad/s]")
            delta_body_cmd = body_cmd_raw_aligned - body_cmd_filtered_aligned
            axes[2].plot(t_filt, delta_body_cmd[:, 0], label="v_x_raw - v_x_filt")
            axes[2].grid(True)
            axes[2].legend()
            axes[2].set_ylabel("[m/s]")
            axes[3].plot(t_filt, delta_body_cmd[:, 1], label="omega_z_raw - omega_z_filt")
            axes[3].grid(True)
            axes[3].legend()
            axes[3].set_ylabel("[rad/s]")
            axes[2].set_xlabel("t [s]")
            axes[3].set_xlabel("t [s]")
            _apply_tight_ylim(axes[0], [body_cmd_raw_aligned[:, 0], body_cmd_filtered_aligned[:, 0]])
            _apply_tight_ylim(axes[1], [body_cmd_raw_aligned[:, 1], body_cmd_filtered_aligned[:, 1]])
            _apply_tight_ylim(axes[2], [delta_body_cmd[:, 0]])
            _apply_tight_ylim(axes[3], [delta_body_cmd[:, 1]])
            fig.tight_layout()
            _save_figure(fig, save_path, "08_command_filter_tracking.png")
    else:
        fig = plt.figure(figsize=(12, 8))
        axes = fig.subplots(2, 2, sharex=True)
        axes = axes.flatten()
        for idx, ax in enumerate(axes):
            ax.plot(t, wheel_speed_state[:, idx], label=f"omega_{idx + 1}")
            ax.plot(t, wheel_ref[:, idx], "--", label=f"omega_ref_{idx + 1}")
            ax.grid(True)
            ax.legend()
            ax.set_ylabel("[rad/s]")
        axes[0].set_title("Wheel speed tracking")
        axes[2].set_xlabel("t [s]")
        axes[3].set_xlabel("t [s]")
        fig.tight_layout()
        _save_figure(fig, save_path, "05_wheel_speed_tracking.png")

        fig = plt.figure(figsize=(12, 8))
        axes = fig.subplots(2, 2, sharex=True)
        axes = axes.flatten()
        for idx, ax in enumerate(axes):
            ax.plot(t, wheel_theta[:, idx], label=f"theta_{idx + 1}")
            ax.plot(t, wheel_theta_ref[:, idx], "--", label=f"theta_ref_{idx + 1}")
            ax.grid(True)
            ax.legend()
            ax.set_ylabel("[rad]")
        axes[0].set_title("Reconstructed wheel angle tracking")
        axes[2].set_xlabel("t [s]")
        axes[3].set_xlabel("t [s]")
        fig.tight_layout()
        _save_figure(fig, save_path, "06_wheel_angle_tracking.png")

        fig = plt.figure(figsize=(10, 8))
        axes = fig.subplots(2, 1, sharex=True)
        if e_omega is not None:
            for idx in range(4):
                axes[0].plot(t, e_omega[:, idx], label=f"e_omega_{idx + 1}")
        else:
            for idx in range(4):
                axes[0].plot(t, wheel_speed_error[:, idx], label=f"omega_err_{idx + 1}")
        axes[0].grid(True)
        axes[0].legend(ncol=2)
        axes[0].set_ylabel("[rad/s]")
        axes[0].set_title("Inner-loop wheel errors")
        if e_theta is not None:
            for idx in range(4):
                axes[1].plot(t, e_theta[:, idx], label=f"e_theta_{idx + 1}")
            axes[1].legend(ncol=2)
            axes[1].set_title("Reconstructed wheel-angle errors")
        else:
            axes[1].axis("off")
        axes[1].grid(True)
        axes[1].set_xlabel("t [s]")
        axes[1].set_ylabel("[rad]")
        fig.tight_layout()
        _save_figure(fig, save_path, "07_wheel_tracking_errors.png")

        if (
            control_torque is not None
            and control_current is not None
            and control_voltage is not None
            and tau_state is not None
            and current_state.size > 0
        ):
            fig = plt.figure(figsize=(12, 8))
            axes = fig.subplots(2, 2, sharex=True)
            axes = axes.flatten()
            for idx in range(4):
                axes[0].plot(t, control_torque[:, idx], label=f"tau_cmd_{idx + 1}")
                axes[0].plot(t, tau_state[:, idx], "--", label=f"tau_{idx + 1}")
                axes[1].plot(t, control_current[:, idx], label=f"I_cmd_{idx + 1}")
                axes[1].plot(t, current_state[:, idx], "--", label=f"I_{idx + 1}")
                axes[2].plot(t, control_voltage[:, idx], label=f"U_{idx + 1}")
                if dI_cmd is not None:
                    axes[3].plot(t, dI_cmd[:, idx], label=f"dI_cmd_{idx + 1}")
            axes[0].grid(True)
            axes[0].legend(ncol=2)
            axes[0].set_ylabel("[Nm]")
            axes[0].set_title("Actuation tracking")
            axes[1].grid(True)
            axes[1].legend(ncol=2)
            axes[1].set_ylabel("[A]")
            axes[2].grid(True)
            axes[2].legend(ncol=2)
            axes[2].set_ylabel("[V]")
            axes[2].set_xlabel("t [s]")
            axes[3].grid(True)
            if dI_cmd is not None:
                axes[3].legend(ncol=2)
                axes[3].set_ylabel("[A/s]")
                axes[3].set_title("Current shaping")
            else:
                axes[3].axis("off")
            axes[3].set_xlabel("t [s]")
            fig.tight_layout()
            _save_figure(fig, save_path, "08_actuation_tracking.png")

        if power is not None and np.any(np.isfinite(power)):
            fig = plt.figure(figsize=(10, 4))
            ax = fig.add_subplot(111)
            ax.plot(t, power)
            ax.grid(True)
            ax.set_title("Electrical power")
            ax.set_xlabel("t [s]")
            ax.set_ylabel("P [W]")
            _save_figure(fig, save_path, "09_electrical_power.png")

        if slip_ratio is not None and slip_angle is not None and f_long is not None and f_lat is not None:
            fig = plt.figure(figsize=(12, 8))
            axes = fig.subplots(2, 2, sharex=True)
            axes = axes.flatten()
            for idx in range(4):
                axes[0].plot(t, slip_ratio[:, idx], label=f"lambda_{idx + 1}")
                axes[1].plot(t, slip_angle[:, idx], label=f"alpha_{idx + 1}")
                axes[2].plot(t, f_long[:, idx], label=f"F_x_{idx + 1}")
                axes[3].plot(t, f_lat[:, idx], label=f"F_y_{idx + 1}")
            axes[0].grid(True)
            axes[0].legend(ncol=2)
            axes[0].set_ylabel("[-]")
            axes[0].set_title("Slip and tire-force diagnostics")
            axes[1].grid(True)
            axes[1].legend(ncol=2)
            axes[1].set_ylabel("[rad]")
            axes[2].grid(True)
            axes[2].legend(ncol=2)
            axes[2].set_ylabel("[N]")
            axes[2].set_xlabel("t [s]")
            axes[3].grid(True)
            axes[3].legend(ncol=2)
            axes[3].set_ylabel("[N]")
            axes[3].set_xlabel("t [s]")
            fig.tight_layout()
            _save_figure(fig, save_path, "10_slip_and_tire_forces.png")

        if f_normal is not None:
            fig = plt.figure(figsize=(10, 5))
            ax = fig.add_subplot(111)
            for idx in range(4):
                ax.plot(t, f_normal[:, idx], label=f"F_z_{idx + 1}")
            ax.grid(True)
            ax.legend(ncol=2)
            ax.set_title("Normal load transfer")
            ax.set_xlabel("t [s]")
            ax.set_ylabel("[N]")
            _save_figure(fig, save_path, "11_normal_forces.png")

    if (
        fl_condition is not None
        or fl_rank is not None
        or fl_scale is not None
        or fl_valid is not None
        or fl_fallback is not None
        or fl_mode is not None
        or fl_error_3 is not None
    ):
        fig = plt.figure(figsize=(11, 9))
        axes = fig.subplots(4, 1, sharex=True)
        if fl_condition is not None and fl_rank is not None:
            t_cond, fl_condition_aligned = _aligned_time_and_series(t, fl_condition)
            t_rank, fl_rank_aligned = _aligned_time_and_series(t, fl_rank)
            axes[0].plot(t_cond, fl_condition_aligned[:, 0], label="cond(A)")
            axes[0].plot(t_rank, fl_rank_aligned[:, 0], label="rank(A)")
            axes[0].grid(True)
            axes[0].legend()
            axes[0].set_ylabel("conditioning / rank")
            axes[0].set_title("Feedback-linearization validity and error diagnostics")
        else:
            axes[0].axis("off")
        if fl_scale is not None or fl_valid is not None or fl_fallback is not None or task_supervision is not None:
            if fl_scale is not None:
                t_scale, fl_scale_aligned = _aligned_time_and_series(t, fl_scale)
                axes[1].plot(t_scale, fl_scale_aligned[:, 0], label="governor scale")
            if fl_valid is not None:
                t_valid, fl_valid_aligned = _aligned_time_and_series(t, fl_valid)
                axes[1].plot(t_valid, fl_valid_aligned[:, 0], label="validity flag")
            if fl_fallback is not None:
                t_fallback, fl_fallback_aligned = _aligned_time_and_series(t, fl_fallback)
                axes[1].plot(t_fallback, fl_fallback_aligned[:, 0], label="fallback flag")
            if task_supervision is not None:
                t_sup, task_supervision_aligned = _aligned_time_and_series(t, task_supervision)
                axes[1].plot(t_sup, task_supervision_aligned[:, 0], label="task supervision")
            if fl_mode is not None:
                t_mode, fl_mode_aligned = _aligned_time_and_series(t, fl_mode)
                axes[1].plot(t_mode, fl_mode_aligned[:, 0], label="supervisor mode")
            axes[1].grid(True)
            axes[1].legend()
            axes[1].set_ylabel("mode / flags")
        else:
            axes[1].axis("off")
        if fl_error_0 is not None:
            t_e0, fl_error_0_aligned = _aligned_time_and_series(t, fl_error_0)
            for idx in range(fl_error_0_aligned.shape[1]):
                axes[2].plot(t_e0, fl_error_0_aligned[:, idx], label=f"e_D_{idx + 1}")
            axes[2].grid(True)
            axes[2].legend(ncol=2)
            axes[2].set_ylabel("look-ahead output error")
        else:
            axes[2].axis("off")
        high_order_present = False
        if fl_error_1 is not None:
            t_e1, fl_error_1_aligned = _aligned_time_and_series(t, fl_error_1)
            for idx in range(fl_error_1_aligned.shape[1]):
                axes[3].plot(t_e1, fl_error_1_aligned[:, idx], label=f"e_dot_D_{idx + 1}")
            high_order_present = True
        if fl_error_2 is not None:
            t_e2, fl_error_2_aligned = _aligned_time_and_series(t, fl_error_2)
            for idx in range(fl_error_2_aligned.shape[1]):
                axes[3].plot(t_e2, fl_error_2_aligned[:, idx], "--", label=f"e_ddot_D_{idx + 1}")
            high_order_present = True
        if fl_error_3 is not None:
            t_e3, fl_error_3_aligned = _aligned_time_and_series(t, fl_error_3)
            for idx in range(fl_error_3_aligned.shape[1]):
                axes[3].plot(t_e3, fl_error_3_aligned[:, idx], ":", label=f"e_dddot_D_{idx + 1}")
            high_order_present = True
        if high_order_present:
            axes[3].grid(True)
            axes[3].legend(ncol=2)
            axes[3].set_ylabel("high-order look-ahead error")
            axes[3].set_xlabel("t [s]")
        else:
            axes[3].axis("off")
        fig.tight_layout()
        _save_figure(fig, save_path, "12_feedback_linearization_diagnostics.png")

    print(f"Generated diagnostic plots for {controller_name}.")
    if save_path is not None:
        print(f"Saved plots to {save_path}")
    if "agg" in plt.get_backend().lower():
        plt.close("all")
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        choices=sorted(CONTROLLERS),
        default="computed_torque_caracciolo",
    )
    parser.add_argument("--scenario-file", default="ros2_ws/src/scout_scenarios/config/straight_accel_decel.yaml")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--gains-profile", default="")
    parser.add_argument("--plant-model", choices=sorted(CARACCIOLO_PLANT_MODELS), default="caracciolo")
    args = parser.parse_args()

    result = run_closed_loop(
        args.controller,
        args.scenario_file,
        args.duration,
        args.dt,
        args.gains_file,
        args.gains_profile,
        args.plant_model,
    )
    print(result.summary)
    if not args.no_plots:
        plot_result(result, args.controller, args.save_dir, args.plant_model)


if __name__ == "__main__":
    main()
