# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Final integrated Caracciolo experiment report.

This is the top-level synthesis script: it assembles nominal, structural,
adaptive-identification, and feedback-linearization readings into one matrix
report suitable for a final project or thesis-style discussion.
"""

import argparse
import json
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from typing import TypeVar

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter

from scout_controllers.gains import default_caracciolo_gains_file
from scout_experiments.caracciolo_report_common import (
    ALL_CONTROLLERS,
    CONTROLLER_LABELS,
    ParameterProfile,
    controller_display_name,
    json_ready,
    load_simulation_result_artifact,
    load_caracciolo_structural_summary,
    metric_value,
    model_kwargs_from_parameter_profile,
    nominal_controller_run_dir,
    scenario_config_dir,
    write_simulation_result_artifact,
)
from scout_experiments.closed_loop_simulation_caracciolo import plot_result, run_closed_loop
from scout_model_caracciolo.config import load_config


@dataclass(frozen=True)
class FinalProfile:
    """One physical-mismatch profile used in the final comparison matrix."""

    key: str
    title: str
    parameter_profile: ParameterProfile
    note: str


@dataclass(frozen=True)
class FinalTask:
    """One task used in the final matrix-style controller comparison."""

    key: str
    title: str
    scenario_file: Path
    objective: str
    primary_metric_key: str
    primary_metric_label: str
    excitation_tags: dict[str, str]
    duration: float | None = None
    note: str = ""


PROFILE_ORDER = (
    "nominal",
    "pc1_inertial_mismatch",
    "pc2_terrain_mismatch",
)

TASK_ORDER = (
    "10_posture",
    "20_straight",
    "40_circle",
    "50_figure8",
    "60_track_circle",
    "65_track_figure8",
)

BRIDGE_CASES = (
    ("PC1 poor", "pc1_inertial_mismatch", "20_straight"),
    ("PC1 rich", "pc1_inertial_mismatch", "50_figure8"),
    ("PC2 poor", "pc2_terrain_mismatch", "20_straight"),
    ("PC2 rich", "pc2_terrain_mismatch", "65_track_figure8"),
    ("FL low-speed", "nominal", "10_posture"),
    ("FL positive control", "nominal", "40_circle"),
    ("FL governed dynamic", "nominal", "65_track_figure8"),
)

T = TypeVar("T")
PARAMETER_SOURCES_DOC = "SCOUTMINI_AGILEX_CARACCIOLO_PARAMETER_SOURCES.md"


def _optional_mapping_value(mapping: dict[str, Any], key: str) -> Any | None:
    if key not in mapping:
        return None
    return mapping[key]


def _matrix_case_or_none(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    profile_key: str,
    task_key: str,
) -> dict[str, Any] | None:
    if profile_key not in matrix_cases:
        return None
    profile_cases = matrix_cases[profile_key]
    if task_key not in profile_cases:
        return None
    return profile_cases[task_key]


def _case_runs(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    profile_key: str,
    task_key: str,
) -> list[dict[str, Any]]:
    case = _matrix_case_or_none(matrix_cases, profile_key, task_key)
    if case is None:
        return []
    return list(case["runs"])


def _default_profiles() -> list[FinalProfile]:
    return [
        FinalProfile(
            key="nominal",
            title="Nominal",
            parameter_profile=ParameterProfile(),
            note="Baseline plant used to prove that all controllers close the tasks in clean nominal conditions.",
        ),
        FinalProfile(
            key="pc1_inertial_mismatch",
            title="PC1 inertial mismatch",
            parameter_profile=ParameterProfile(mass_scale=1.30, inertia_scale=1.60),
            note="Wrong inertial parameters on the plant, used to read PC1 sensitivity and adaptive-estimation behavior.",
        ),
        FinalProfile(
            key="pc2_terrain_mismatch",
            title="PC2 terrain mismatch",
            parameter_profile=ParameterProfile(terrain_mu=0.15, terrain_f_r=0.03),
            note="Terrain-induced mismatch on the plant, used to read PC2 sensitivity and FL robustness under richer disturbances.",
        ),
    ]


def _default_tasks() -> list[FinalTask]:
    config_dir = scenario_config_dir()
    return [
        FinalTask(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Terminal posture regulation toward a fixed pose.",
            primary_metric_key="posture_final_position_error",
            primary_metric_label="final position error [m]",
            excitation_tags={
                "nominal": "low-speed / terminal",
                "pc1_inertial_mismatch": "low-speed / terminal",
                "pc2_terrain_mismatch": "low-speed / terminal",
            },
            note="Read together with posture yaw error and, for FL, with supervision/validity diagnostics.",
        ),
        FinalTask(
            key="20_straight",
            title="Trajectory control - straight accel/decel",
            scenario_file=config_dir / "straight_accel_decel.yaml",
            objective="Straight-motion tracking with longitudinal acceleration and deceleration phases.",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            excitation_tags={
                "nominal": "baseline",
                "pc1_inertial_mismatch": "poor",
                "pc2_terrain_mismatch": "poor",
            },
            note="This is the structural poor-excitation reference for both PC1 and PC2, but with a cleaner longitudinal transient than the old constant-speed straight case.",
        ),
        FinalTask(
            key="40_circle",
            title="Trajectory control - circle",
            scenario_file=config_dir / "circle.yaml",
            objective="Circular trajectory tracking.",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            excitation_tags={
                "nominal": "moderate / FL positive control",
                "pc1_inertial_mismatch": "moderate",
                "pc2_terrain_mismatch": "moderate",
            },
            note="Use this as the positive-control FL case in a smooth well-conditioned regime.",
        ),
        FinalTask(
            key="50_figure8",
            title="Trajectory control - figure 8",
            scenario_file=config_dir / "figure8.yaml",
            objective="Curvature-changing trajectory tracking.",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            excitation_tags={
                "nominal": "baseline rich trajectory",
                "pc1_inertial_mismatch": "rich",
                "pc2_terrain_mismatch": "moderate",
            },
            duration=24.0,
            note="This is the main rich-excitation trajectory case for PC1.",
        ),
        FinalTask(
            key="60_track_circle",
            title="Path tracking - circle",
            scenario_file=config_dir / "track_circle.yaml",
            objective="Geometric path following on a circular path.",
            primary_metric_key="path_radial_rms",
            primary_metric_label="path radial RMS [m]",
            excitation_tags={
                "nominal": "moderate path",
                "pc1_inertial_mismatch": "moderate",
                "pc2_terrain_mismatch": "moderate",
            },
            duration=40.0,
            note="Primary metric is geometric path error, not timing-dependent pose RMS.",
        ),
        FinalTask(
            key="65_track_figure8",
            title="Path tracking - figure 8",
            scenario_file=config_dir / "track_figure8.yaml",
            objective="Geometric path following on a noncircular off-path figure-8.",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
            excitation_tags={
                "nominal": "governed dynamic / FL structural",
                "pc1_inertial_mismatch": "moderate",
                "pc2_terrain_mismatch": "rich",
            },
            duration=40.0,
            note="This is the main rich path-following case for PC2 and the main dynamic FL structural case.",
        ),
    ]


def _select_by_keys(items: list[T], requested_keys: set[str] | None) -> list[T]:
    if not requested_keys:
        return list(items)
    return [item for item in items if getattr(item, "key") in requested_keys]


def _run_matrix_case(
    *,
    task: FinalTask,
    profile: FinalProfile,
    controller_name: str,
    dt: float,
    gains_file: str,
    nominal_config,
    out_root: Path,
    controller_reports_root: Path,
) -> tuple[dict[str, Any], Any]:
    run_dir = out_root / profile.key / task.key / controller_name
    run_dir.mkdir(parents=True, exist_ok=True)
    external_artifact = None
    if profile.key == "nominal":
        external_artifact = (
            nominal_controller_run_dir(
                controller_name,
                reports_root=controller_reports_root,
                case_key=task.key,
            )
            / "simulation_result.json"
        )
    if external_artifact is not None and external_artifact.exists():
        result = load_simulation_result_artifact(external_artifact)
    else:
        result = run_closed_loop(
            controller_name=controller_name,
            scenario_file=str(task.scenario_file),
            duration=task.duration,
            dt=dt,
            gains_file=gains_file,
            gains_profile="",
            plant_model="caracciolo",
            model_kwargs=model_kwargs_from_parameter_profile(profile.parameter_profile, nominal_config),
        )
    plot_result(result, controller_name, save_dir=str(run_dir), plant_model="caracciolo")
    write_simulation_result_artifact(result, run_dir)

    summary = dict(result.summary)
    entry = {
        "controller": controller_name,
        "controller_label": controller_display_name(controller_name),
        "output_dir": str(run_dir),
        "summary": summary,
        "primary_metric_key": task.primary_metric_key,
        "primary_metric_label": task.primary_metric_label,
        "primary_metric_value": metric_value(summary, task.primary_metric_key),
    }
    return entry, result


def _case_entry(task: FinalTask, profile: FinalProfile) -> dict[str, Any]:
    return {
        "task_key": task.key,
        "task_title": task.title,
        "scenario_name": task.scenario_file.stem,
        "scenario_file": str(task.scenario_file),
        "duration": task.duration,
        "objective": task.objective,
        "primary_metric_key": task.primary_metric_key,
        "primary_metric_label": task.primary_metric_label,
        "excitation_tag": task.excitation_tags[profile.key],
        "note": task.note,
        "parameter_profile": json_ready(asdict(profile.parameter_profile)),
        "runs": [],
    }


def _heatmap(
    ax: plt.Axes,
    data: np.ndarray,
    *,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    annotations: np.ndarray | None = None,
    fmt: str = "{:.3f}",
    cmap: str = "viridis",
    colorbar_label: str = "",
    log_scale: bool = False,
    diverging_center: float | None = None,
) -> None:
    arr = np.asarray(data, dtype=float)
    display = arr.copy()
    if log_scale:
        arr = np.log10(np.clip(arr, 1.0e-6, None))
    masked = np.ma.masked_invalid(arr)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#d9d9d9")
    kwargs: dict[str, Any] = {"aspect": "auto", "cmap": cmap_obj}
    if diverging_center is not None and np.any(np.isfinite(arr)):
        vmax = float(np.nanmax(np.abs(arr)))
        if vmax > 1.0e-12:
            kwargs["norm"] = TwoSlopeNorm(vmin=-vmax, vcenter=diverging_center, vmax=vmax)
    im = ax.imshow(masked, **kwargs)
    ax.set_xticks(np.arange(len(col_labels)), col_labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if colorbar_label:
        cbar.set_label(colorbar_label)
    ann = display if annotations is None else annotations
    for i in range(display.shape[0]):
        for j in range(display.shape[1]):
            if not np.isfinite(display[i, j]):
                text = "n/a"
                text_color = "black"
            else:
                value = float(ann[i, j])
                if value == 0.0:
                    text = "0"
                elif abs(value) < 1.0e-3:
                    text = f"{value:.1e}"
                elif abs(value) < 1.0e-2:
                    text = f"{value:.4f}"
                elif abs(value) < 1.0e-1:
                    text = f"{value:.3f}"
                else:
                    text = fmt.format(value)
                rgba = im.cmap(im.norm(arr[i, j]))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                text_color = "black" if luminance > 0.55 else "white"
            ax.text(j, i, text, ha="center", va="center", color=text_color, fontsize=8)


def _disable_axis_offset(ax: plt.Axes) -> None:
    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(False)
    formatter.set_useOffset(False)
    ax.yaxis.set_major_formatter(formatter)


def _apply_estimate_ylim(ax: plt.Axes, series: np.ndarray, *, floor: float = 1.0e-6) -> None:
    arr = np.asarray(series, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return
    ymin = float(np.min(finite))
    ymax = float(np.max(finite))
    span = ymax - ymin
    max_abs = max(abs(ymin), abs(ymax), floor)
    if span <= 1.0e-6 * max_abs:
        pad = max(1.0e-3 * max_abs, floor)
        center = 0.5 * (ymin + ymax)
        ax.set_ylim(center - pad, center + pad)
        return
    pad = max(0.08 * span, floor)
    ax.set_ylim(ymin - pad, ymax + pad)


def _task_metric_short_label(task: FinalTask) -> str:
    mapping = {
        "posture_final_position_error": "final pos",
        "pose_rms": "pose RMS",
        "path_radial_rms": "path RMS",
        "path_distance_rms": "path RMS",
    }
    if task.primary_metric_key in mapping:
        return mapping[task.primary_metric_key]
    return task.primary_metric_label


def _task_heatmap_label(task: FinalTask) -> str:
    return f"{task.key}\n{_task_metric_short_label(task)}"


def _matrix_values(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    *,
    profile_key: str,
    tasks: list[FinalTask],
    controllers: list[str],
) -> np.ndarray:
    values = np.full((len(controllers), len(tasks)), np.nan, dtype=float)
    task_map = matrix_cases[profile_key] if profile_key in matrix_cases else {}
    for task_idx, task in enumerate(tasks):
        case = task_map[task.key] if task.key in task_map else None
        if case is None:
            continue
        run_map = {run["controller"]: run for run in case["runs"]}
        for ctrl_idx, controller_name in enumerate(controllers):
            run = run_map[controller_name] if controller_name in run_map else None
            if run is None:
                continue
            values[ctrl_idx, task_idx] = float(run["primary_metric_value"])
    return values


def _plot_metric_matrix(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    *,
    profile: FinalProfile,
    tasks: list[FinalTask],
    controllers: list[str],
    out_path: Path,
) -> str | None:
    values = _matrix_values(matrix_cases, profile_key=profile.key, tasks=tasks, controllers=controllers)
    if not np.any(np.isfinite(values)):
        return None
    fig, ax = plt.subplots(figsize=(2.0 + 1.5 * len(tasks), 2.0 + 0.55 * len(controllers)))
    _heatmap(
        ax,
        values,
        row_labels=[controller_display_name(name) for name in controllers],
        col_labels=[_task_heatmap_label(task) for task in tasks],
        title=f"{profile.title}: primary metric matrix",
        colorbar_label="log10(task metric value [m])",
        log_scale=True,
        cmap="cividis",
    )
    ax.set_xlabel("Task and metric shown in each column label")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_degradation_vs_nominal(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    *,
    profile: FinalProfile,
    tasks: list[FinalTask],
    controllers: list[str],
    out_path: Path,
) -> str | None:
    nominal_values = _matrix_values(matrix_cases, profile_key="nominal", tasks=tasks, controllers=controllers)
    profile_values = _matrix_values(matrix_cases, profile_key=profile.key, tasks=tasks, controllers=controllers)
    degradation = profile_values - nominal_values
    if not np.any(np.isfinite(degradation)):
        return None
    fig, ax = plt.subplots(figsize=(2.0 + 1.5 * len(tasks), 2.0 + 0.55 * len(controllers)))
    _heatmap(
        ax,
        degradation,
        row_labels=[controller_display_name(name) for name in controllers],
        col_labels=[_task_heatmap_label(task) for task in tasks],
        title=f"{profile.title}: degradation vs nominal",
        fmt="{:+.3f}",
        cmap="RdBu_r",
        colorbar_label="delta task metric [m]",
        diverging_center=0.0,
    )
    ax.set_xlabel("Task and metric shown in each column label")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_structural_bridge_overview(structural_summary: dict[str, Any], *, out_path: Path) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    access = structural_summary["accessibility"]
    access_labels = list(access.keys())
    access_values = [float(access[key]["final_rank"]) for key in access_labels]
    axes[0, 0].bar(access_labels, access_values, color="#4e79a7")
    axes[0, 0].set_title("Accessibility closure")
    axes[0, 0].set_ylabel("final accessibility rank")
    axes[0, 0].set_ylim(0.0, 6.5)
    axes[0, 0].tick_params(axis="x", rotation=20)
    axes[0, 0].grid(True, axis="y", alpha=0.3)

    obs_labels = ["Y3 nonlinear", "Y3 linearized", "Z nonlinear", "Z linearized"]
    obs_values = [
        float(structural_summary["observability_y3"]["rest"]["nonlinear_rank"]),
        float(structural_summary["observability_y3"]["rest"]["linearized_rank"]),
        float(structural_summary["observability_z"]["rest"]["nonlinear_rank"]),
        float(structural_summary["observability_z"]["rest"]["linearized_rank"]),
    ]
    axes[0, 1].bar(obs_labels, obs_values, color=["#59a14f", "#76b7b2", "#f28e2b", "#e15759"])
    axes[0, 1].set_title("Observability at rest")
    axes[0, 1].set_ylabel("rank")
    axes[0, 1].set_ylim(0.0, 6.5)
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].grid(True, axis="y", alpha=0.3)

    axes[1, 0].axis("off")
    pc1 = structural_summary["pc1"]
    pc1_lines = [
        "PC1 structural bridge",
        "",
        "Poor bridge task: 20_straight",
        "Rich rover-level proxy task: 50_figure8",
        "",
        f"Excitation candidates: {', '.join(pc1['excitation_candidates'])}",
        f"Identification-success candidates: {', '.join(pc1['identification_success_candidates'])}",
        f"Negative control final error: {pc1['negative_control_final_error']:.3f}",
    ]
    axes[1, 0].text(
        0.02,
        0.98,
        "\n".join(textwrap.fill(line, width=36) if line else "" for line in pc1_lines),
        va="top",
        ha="left",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f6f8fa", "edgecolor": "#c7c7c7"},
    )

    axes[1, 1].axis("off")
    pc2 = structural_summary["pc2"]
    pc2_lines = [
        "PC2 structural bridge",
        "",
        "Poor bridge task: 20_straight",
        "Rich rover-level proxy task: 65_track_figure8",
        "FL structural tasks: 10_posture, 40_circle, 65_track_figure8",
        "",
        f"Excitation candidates: {', '.join(pc2['excitation_candidates'])}",
        f"Identification-success candidates: {', '.join(pc2['identification_success_candidates'])}",
        f"Negative control final error: {pc2['negative_control_final_error']:.3f}",
    ]
    axes[1, 1].text(
        0.02,
        0.98,
        "\n".join(textwrap.fill(line, width=36) if line else "" for line in pc2_lines),
        va="top",
        ha="left",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f6f8fa", "edgecolor": "#c7c7c7"},
    )

    fig.suptitle("Caracciolo structural bridge overview")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_adaptive_pc1_estimates(
    result_index: dict[tuple[str, str, str], Any],
    *,
    out_path: Path,
) -> str | None:
    keys = (
        ("pc1_inertial_mismatch", "20_straight", "adaptive_backstepping_caracciolo", "PC1 poor - straight"),
        ("pc1_inertial_mismatch", "50_figure8", "adaptive_backstepping_caracciolo", "PC1 rich - figure8"),
    )
    available = [(_optional_mapping_value(result_index, (p, t, c)), title) for p, t, c, title in keys]
    available = [(result, title) for result, title in available if result is not None]
    if not available:
        return None

    fig, axes = plt.subplots(len(available), 2, figsize=(11, 3.6 * len(available)), squeeze=False)
    for row_axes, (result, title) in zip(axes, available):
        time = np.asarray(result.time, dtype=float)
        mass = np.asarray(result.diagnostics["mass_hat"], dtype=float).reshape(-1)
        jc = np.asarray(result.diagnostics["jc_hat"], dtype=float).reshape(-1)
        mass_true = float(np.asarray(result.diagnostics["mass_true"], dtype=float).reshape(-1)[-1])
        jc_true = float(np.asarray(result.diagnostics["jc_true"], dtype=float).reshape(-1)[-1])
        mass_nominal = float(np.asarray(result.diagnostics["mass_nominal"], dtype=float).reshape(-1)[-1])
        jc_nominal = float(np.asarray(result.diagnostics["jc_nominal"], dtype=float).reshape(-1)[-1])

        mass_ax, jc_ax = row_axes
        mass_ax.plot(time[: mass.shape[0]], mass, label="mass_hat", color="tab:blue")
        jc_ax.plot(time[: jc.shape[0]], jc, label="J_c_hat", color="tab:orange")
        if np.isfinite(mass_nominal):
            mass_ax.axhline(mass_nominal, linestyle=":", color="#444444", alpha=0.8, label="mass nominal")
        if np.isfinite(jc_nominal):
            jc_ax.axhline(jc_nominal, linestyle=":", color="#444444", alpha=0.8, label="J_c nominal")
        if np.isfinite(mass_true):
            mass_ax.axhline(mass_true, linestyle="--", color="tab:blue", alpha=0.6, label="mass true")
        if np.isfinite(jc_true):
            jc_ax.axhline(jc_true, linestyle="--", color="tab:orange", alpha=0.6, label="J_c true")
        mass_ax.set_title(f"{title}: rover mass estimate")
        jc_ax.set_title(f"{title}: reduced yaw-channel estimate")
        mass_ax.set_ylabel("mass [kg]")
        jc_ax.set_ylabel("J_c")
        mass_ax.grid(True, alpha=0.3)
        jc_ax.grid(True, alpha=0.3)
        mass_ax.legend()
        jc_ax.legend()
        _apply_estimate_ylim(mass_ax, np.concatenate([mass, [mass_nominal, mass_true]]))
        _apply_estimate_ylim(jc_ax, np.concatenate([jc, [jc_nominal, jc_true]]))
        _disable_axis_offset(mass_ax)
        _disable_axis_offset(jc_ax)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle("Adaptive backstepping under PC1 mismatch")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_fl_validity_conditioning_summary(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    *,
    tasks: list[FinalTask],
    profiles: list[FinalProfile],
    out_path: Path,
) -> str | None:
    controller_name = "feedback_linearization_caracciolo"
    metrics = (
        ("fl_valid_fraction", "valid fraction", "viridis", False, None),
        ("fl_fallback_fraction", "fallback fraction", "magma", False, None),
        ("fl_condition_max", "max condition number", "viridis", True, None),
        ("fl_governor_scale_min", "min governor scale", "viridis", False, None),
    )
    profile_labels = [profile.title for profile in profiles]
    task_labels = [_task_heatmap_label(task) for task in tasks]
    values_by_metric: dict[str, np.ndarray] = {}
    for metric_key, _, _, _, _ in metrics:
        grid = np.full((len(profiles), len(tasks)), np.nan, dtype=float)
        for i, profile in enumerate(profiles):
            for j, task in enumerate(tasks):
                case = _matrix_case_or_none(matrix_cases, profile.key, task.key)
                if case is None:
                    continue
                run = next((item for item in case["runs"] if item["controller"] == controller_name), None)
                if run is None:
                    continue
                grid[i, j] = float(run["summary"][metric_key])
        values_by_metric[metric_key] = grid
    if not any(np.any(np.isfinite(values)) for values in values_by_metric.values()):
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), squeeze=False)
    for ax, (metric_key, title, cmap, log_scale, diverging_center) in zip(axes.ravel(), metrics):
        values = values_by_metric[metric_key]
        _heatmap(
            ax,
            values,
            row_labels=profile_labels,
            col_labels=task_labels,
            title=title,
            colorbar_label="log10(value)" if log_scale else "value",
            cmap=cmap,
            log_scale=log_scale,
            diverging_center=diverging_center,
        )
    fig.suptitle("Feedback linearization: validity and conditioning across the full matrix")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _plot_extended_theory_overview(structural_summary: dict[str, Any], *, out_path: Path) -> str | None:
    sections: list[str] = []
    if "zero_dynamics" in structural_summary:
        sections.append("zero_dynamics")
    if "observability_gramian" in structural_summary:
        sections.append("observability_gramian")
    if "controllability" in structural_summary:
        sections.append("controllability")
    if not sections:
        return None

    fig, axes = plt.subplots(1, len(sections), figsize=(5.4 * len(sections), 4.4), squeeze=False)
    axes_list = list(axes.ravel())
    panel_idx = 0

    if "zero_dynamics" in structural_summary:
        data = structural_summary["zero_dynamics"]
        names = list(data.keys())
        x = np.arange(len(names), dtype=float)
        rd_defined = [1.0 if bool(data[name]["relative_degree_defined"]) else 0.0 for name in names]
        manifold_valid = [1.0 if bool(data[name]["formal_zero_manifold_valid"]) else 0.0 for name in names]
        ax = axes_list[panel_idx]
        ax.bar(x - 0.18, rd_defined, width=0.36, label="relative degree defined")
        ax.bar(x + 0.18, manifold_valid, width=0.36, label="zero manifold valid")
        ax.set_title("Zero dynamics")
        ax.set_ylim(0.0, 1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([name.replace("_", "\n") for name in names])
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        panel_idx += 1

    if "observability_gramian" in structural_summary:
        best_cases = structural_summary["observability_gramian"]["best_case_by_output"]
        outputs = list(best_cases.keys())
        values = [float(best_cases[key]["lambda_min"]) for key in outputs]
        ax = axes_list[panel_idx]
        ax.bar(outputs, np.maximum(values, 1.0e-12), color="#59a14f")
        ax.set_yscale("log")
        ax.set_title("Best Gramian case by output")
        ax.set_ylabel(r"$\lambda_{\min}$")
        ax.grid(True, axis="y", alpha=0.3)
        panel_idx += 1

    if "controllability" in structural_summary:
        data = structural_summary["controllability"]
        names = list(data.keys())
        x = np.arange(len(names), dtype=float)
        reachability_rank = [float(data[name]["linearized_reachability_rank"]) for name in names]
        equilibrium = [1.0 if bool(data[name]["is_zero_input_equilibrium"]) else 0.0 for name in names]
        ax = axes_list[panel_idx]
        ax.bar(x - 0.18, reachability_rank, width=0.36, label="linearized reachability")
        ax.bar(x + 0.18, equilibrium, width=0.36, label="zero-input equilibrium")
        ax.set_title("Controllability reading")
        ax.set_ylim(0.0, 6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([name.replace("_", "\n") for name in names])
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Extended Caracciolo theory blocks")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _secondary_summary_text(controller_name: str, summary: dict[str, Any]) -> str:
    parts: list[str] = []
    if controller_name == "feedback_linearization_caracciolo":
        for key, label in (
            ("fl_valid_fraction", "valid"),
            ("fl_fallback_fraction", "fallback"),
            ("fl_condition_max", "cond_max"),
            ("fl_governor_scale_min", "gov_min"),
        ):
            if key in summary:
                parts.append(f"{label}={float(summary[key]):.3f}")
    else:
        for key, label in (
            ("torque_rms", "torque_rms"),
            ("terrain_disturbance_rms", "terrain_rms"),
        ):
            if key in summary:
                parts.append(f"{label}={float(summary[key]):.3f}")
        if controller_name == "adaptive_backstepping_caracciolo":
            for key, label in (
                ("mass_hat_final", "mass_hat"),
                ("jc_hat_final", "Jc_hat"),
                ("terrain_mu_hat_final", "mu_hat"),
                ("terrain_f_r_hat_final", "f_r_hat"),
                ("mass_hat_valid_fraction", "mass_valid"),
                ("jc_hat_valid_fraction", "Jc_valid"),
                ("terrain_mu_hat_valid_fraction", "mu_valid"),
                ("terrain_f_r_hat_valid_fraction", "f_r_valid"),
            ):
                if key in summary:
                    parts.append(f"{label}={float(summary[key]):.3f}")
    return "; ".join(parts) if parts else "-"


def _compute_controller_reading(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    *,
    tasks: list[FinalTask],
    controllers: list[str],
) -> dict[str, dict[str, Any]]:
    readings: dict[str, dict[str, Any]] = {}
    for controller_name in controllers:
        nominal_by_task: dict[str, float] = {}
        pc1_delta_by_task: dict[str, float] = {}
        pc2_delta_by_task: dict[str, float] = {}
        fl_valid_values: list[float] = []
        fl_fallback_values: list[float] = []
        for task in tasks:
            nominal_run = next(
                (
                    run
                    for run in _case_runs(matrix_cases, "nominal", task.key)
                    if run["controller"] == controller_name
                ),
                None,
            )
            pc1_run = next(
                (
                    run
                    for run in _case_runs(matrix_cases, "pc1_inertial_mismatch", task.key)
                    if run["controller"] == controller_name
                ),
                None,
            )
            pc2_run = next(
                (
                    run
                    for run in _case_runs(matrix_cases, "pc2_terrain_mismatch", task.key)
                    if run["controller"] == controller_name
                ),
                None,
            )
            nominal_metric = float(nominal_run["primary_metric_value"]) if nominal_run is not None else np.nan
            if np.isfinite(nominal_metric):
                nominal_by_task[task.key] = nominal_metric
            if nominal_run is not None and pc1_run is not None:
                pc1_delta_by_task[task.key] = float(pc1_run["primary_metric_value"]) - float(nominal_run["primary_metric_value"])
            if nominal_run is not None and pc2_run is not None:
                pc2_delta_by_task[task.key] = float(pc2_run["primary_metric_value"]) - float(nominal_run["primary_metric_value"])
            if controller_name == "feedback_linearization_caracciolo":
                for run in (nominal_run, pc1_run, pc2_run):
                    if run is None:
                        continue
                    summary = run["summary"]
                    if "fl_valid_fraction" in summary:
                        fl_valid_values.append(float(summary["fl_valid_fraction"]))
                    if "fl_fallback_fraction" in summary:
                        fl_fallback_values.append(float(summary["fl_fallback_fraction"]))
        readings[controller_name] = {
            "nominal_by_task": nominal_by_task,
            "pc1_delta_by_task": pc1_delta_by_task,
            "pc2_delta_by_task": pc2_delta_by_task,
            "avg_fl_valid_fraction": float(np.mean(fl_valid_values)) if fl_valid_values else float("nan"),
            "avg_fl_fallback_fraction": float(np.mean(fl_fallback_values)) if fl_fallback_values else float("nan"),
        }
    return readings


def _compute_key_takeaways(
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    controller_reading: dict[str, dict[str, Any]],
    *,
    tasks: list[FinalTask],
) -> dict[str, Any]:
    def _normalized_span(summary: dict[str, Any], span_key: str, ref_keys: tuple[str, str]) -> float:
        if span_key not in summary:
            raise KeyError(f"missing required adaptive summary key '{span_key}'")
        span = float(summary[span_key])
        for ref_key in ref_keys:
            ref_value = float(summary[ref_key]) if ref_key in summary else float("nan")
            if np.isfinite(ref_value) and abs(ref_value) > 1.0e-9:
                return span / abs(ref_value)
        return span

    adaptive_bridge = {
        "poor_task": "20_straight",
        "rich_task": "50_figure8",
        "poor_rover_movement_score": float("nan"),
        "rich_rover_movement_score": float("nan"),
    }
    for task_key, score_key in (("20_straight", "poor_rover_movement_score"), ("50_figure8", "rich_rover_movement_score")):
        run = next(
            (
                item
                for item in _case_runs(matrix_cases, "pc1_inertial_mismatch", task_key)
                if item["controller"] == "adaptive_backstepping_caracciolo"
            ),
            None,
        )
        if run is None:
            continue
        summary = run["summary"]
        adaptive_bridge[score_key] = _normalized_span(summary, "mass_hat_span", ("mass_true", "mass_nominal")) + _normalized_span(
            summary,
            "jc_hat_span",
            ("jc_true", "jc_nominal"),
        )

    adaptive_pc2_bridge = {
        "poor_task": "20_straight",
        "rich_task": "65_track_figure8",
        "poor_terrain_movement_score": float("nan"),
        "rich_terrain_movement_score": float("nan"),
    }
    for task_key, score_key in (("20_straight", "poor_terrain_movement_score"), ("65_track_figure8", "rich_terrain_movement_score")):
        run = next(
            (
                item
                for item in _case_runs(matrix_cases, "pc2_terrain_mismatch", task_key)
                if item["controller"] == "adaptive_backstepping_caracciolo"
            ),
            None,
        )
        if run is None:
            continue
        summary = run["summary"]
        adaptive_pc2_bridge[score_key] = _normalized_span(summary, "terrain_mu_hat_span", ("terrain_mu_true", "terrain_mu")) + _normalized_span(
            summary,
            "terrain_f_r_hat_span",
            ("terrain_f_r_true", "terrain_f_r"),
        )

    fl_delicate: list[tuple[str, str, float]] = []
    for profile_key, tasks_map in matrix_cases.items():
        for task_key, case in tasks_map.items():
            run = next((item for item in case["runs"] if item["controller"] == "feedback_linearization_caracciolo"), None)
            if run is None:
                continue
            fl_delicate.append((profile_key, task_key, float(run["summary"]["fl_valid_fraction"])))
    fl_delicate = [item for item in fl_delicate if np.isfinite(item[2])]
    fl_delicate.sort(key=lambda item: item[2])

    return {
        "pc1_bridge": {"poor_task": "20_straight", "rich_task": "50_figure8"},
        "pc2_bridge": {"poor_task": "20_straight", "rich_task": "65_track_figure8"},
        "adaptive_pc1_bridge": adaptive_bridge,
        "adaptive_pc2_bridge": adaptive_pc2_bridge,
        "fl_most_delicate_case": {
            "profile": fl_delicate[0][0],
            "task": fl_delicate[0][1],
            "valid_fraction": fl_delicate[0][2],
        }
        if fl_delicate
        else None,
    }


def _markdown_for_report(
    *,
    structural_summary: dict[str, Any],
    profiles: list[FinalProfile],
    tasks: list[FinalTask],
    matrix_cases: dict[str, dict[str, dict[str, Any]]],
    summary_figures: list[str],
    controller_reading: dict[str, dict[str, Any]],
    key_takeaways: dict[str, Any],
) -> str:
    accessibility_text = ", ".join(
        f"{point_name}={point_data['final_rank']}"
        for point_name, point_data in structural_summary["accessibility"].items()
    )
    lines: list[str] = [
        "# Caracciolo Final Integrated Report",
        "",
        "This report unifies the Caracciolo structural block and the controller-comparison block in a single final artifact.",
        "",
        "## Structural Bridge",
        "",
        f"- Runtime ScoutMini AgileX parameters are documented in `{PARAMETER_SOURCES_DOC}`.",
        "- Vehicle mass and footprint come from the Scout Mini documentation used for this project; `I_z` is documented as a modeling parameter and enters runtime through the reduced inertial pair `[m, J_c]`, while wheel radius and the Caracciolo look-ahead distance `d0` are explicit modeling choices documented there.",
        "- Reduced/FL plant structure and the look-ahead output interpretation follow the Caracciolo model; the scenario matrix, structural bridge, and integrated reporting are project-level integration work.",
        f"- Accessibility closes at all four operating points: {accessibility_text}.",
        f"- `Y3` stays full-rank at rest with nonlinear rank {structural_summary['observability_y3']['rest']['nonlinear_rank']}.",
        f"- `Z` is the structurally delicate output at rest: nonlinear rank {structural_summary['observability_z']['rest']['nonlinear_rank']}, linearized rank {structural_summary['observability_z']['rest']['linearized_rank']}, linearized condition {structural_summary['observability_z']['rest']['linearized_condition']}.",
        f"- PC1 excitation candidates: {', '.join(structural_summary['pc1']['excitation_candidates'])}.",
        f"- PC1 identification-success candidates: {', '.join(structural_summary['pc1']['identification_success_candidates'])}.",
        f"- PC2 excitation candidates: {', '.join(structural_summary['pc2']['excitation_candidates'])}.",
        f"- PC2 identification-success candidates: {', '.join(structural_summary['pc2']['identification_success_candidates'])}.",
        "- The structural candidate lists above come from dedicated identifiability studies with direct reduced-state measurement. The controller-side `figure8` and `track_figure8` cases are rover-level proxy tasks, useful to discuss estimate movement and robustness, not standalone proofs of true-parameter identification.",
        "- Matrix columns do not all use the same metric: each task carries its own primary metric and the summary heatmaps now show that metric in the column label.",
        "",
    ]
    if "zero_dynamics" in structural_summary:
        zero = structural_summary["zero_dynamics"]
        lines.append(
            f"- Zero dynamics reading: away from rest, including `near_singularity`, the look-ahead output keeps relative degree `{zero['straight_cruise']['relative_degree_vector']}`, but the formal zero manifold is invalid because it collapses to the decoupling singularity."
        )
    if "observability_gramian" in structural_summary and structural_summary["observability_gramian"]["best_case_by_output"]:
        best = structural_summary["observability_gramian"]["best_case_by_output"]
        gramian_text = ", ".join(
            f"{output}->{payload['case_key']} (lambda_min={payload['lambda_min']:.3e})"
            for output, payload in best.items()
        )
        lines.append(f"- Integral observability / Gramian reading: {gramian_text}.")
    if "controllability" in structural_summary:
        ctrl = structural_summary["controllability"]
        lines.append(
            f"- Controllability reading: `rest` stays `{ctrl['rest']['local_weak_controllability_verdict']}`, while moving points remain `{ctrl['straight_cruise']['local_weak_controllability_verdict']}` because the report separates accessibility from stronger LWC claims."
        )
    if any(key in structural_summary for key in ("zero_dynamics", "observability_gramian", "controllability")):
        lines.append("")

    if summary_figures:
        lines.extend(["## Summary Figures", ""])
        for figure in summary_figures:
            lines.append(f"- [{figure}]({figure})")
        lines.append("")

    lines.extend(["### Structural bridge cases", ""])
    for label, profile_key, task_key in BRIDGE_CASES:
        case = _matrix_case_or_none(matrix_cases, profile_key, task_key)
        if case is None:
            continue
        lines.append(f"#### {label}: {case['task_title']} under {profile_key}")
        lines.append("")
        lines.append(f"- Scenario: `{case['scenario_name']}`")
        lines.append(f"- Excitation tag: `{case['excitation_tag']}`")
        lines.append(f"- Objective: {case['objective']}")
        duration = case["duration"]
        if duration is not None:
            lines.append(f"- Duration override: `{float(duration):.1f} s`")
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.append("")
        lines.append("| Controller | Primary metric | Secondary diagnostics |")
        lines.append("| --- | --- | --- |")
        for run in case["runs"]:
            if label.startswith("FL") and run["controller"] != "feedback_linearization_caracciolo":
                continue
            metric_text = f"{float(run['primary_metric_value']):.5f} ({run['primary_metric_label']})"
            lines.append(
                f"| {run['controller_label']} | {metric_text} | {_secondary_summary_text(run['controller'], run['summary'])} |"
            )
        lines.append("")

    lines.extend(["## Complete Comparative Matrix", ""])
    for profile in profiles:
        lines.append(f"### {profile.title}")
        lines.append("")
        lines.append(f"- Plant profile note: {profile.note}")
        lines.append(
            f"- Parameters: mass_scale={profile.parameter_profile.mass_scale:.3f}, inertia_scale={profile.parameter_profile.inertia_scale:.3f}, "
            f"terrain_mu={profile.parameter_profile.terrain_mu:.3f}, terrain_f_r={profile.parameter_profile.terrain_f_r:.3f}"
        )
        lines.append("")
        for task in tasks:
            case = _matrix_case_or_none(matrix_cases, profile.key, task.key)
            if case is None:
                continue
            lines.append(f"#### {task.key} - {task.title}")
            lines.append("")
            lines.append(f"- Scenario: `{case['scenario_name']}`")
            lines.append(f"- Excitation tag: `{case['excitation_tag']}`")
            lines.append(f"- Objective: {case['objective']}")
            duration = case["duration"]
            if duration is not None:
                lines.append(f"- Duration override: `{float(duration):.1f} s`")
            lines.append("")
            lines.append("| Controller | Primary metric | Secondary diagnostics | Output |")
            lines.append("| --- | --- | --- | --- |")
            for run in case["runs"]:
                metric_text = f"{float(run['primary_metric_value']):.5f} ({run['primary_metric_label']})"
                output_rel = Path(run["output_dir"]).relative_to(Path(case["out_root"]))
                lines.append(
                    f"| {run['controller_label']} | {metric_text} | {_secondary_summary_text(run['controller'], run['summary'])} | [{output_rel}]({output_rel}) |"
                )
            lines.append("")

    lines.extend(["## Controller-Specific Reading", ""])
    controller_notes = {
        "joint_pd_caracciolo": "Read mainly as the baseline most exposed to model mismatch because it does not cancel plant dynamics explicitly.",
        "computed_torque_caracciolo": "Read as the controller that benefits most from accurate dynamics and degrades clearly when the plant departs from the nominal model.",
        "backstepping_caracciolo": "Read against computed torque to discuss whether the stabilizing design gives a better mismatch margin.",
        "adaptive_backstepping_caracciolo": "Read through excitation -> parameter-estimate movement -> tracking improvement or lack of improvement.",
        "feedback_linearization_caracciolo": "Read as a protected/hybrid FL branch: Z, validity, fallback, governor, and conditioning matter as much as geometric tracking.",
    }
    for controller_name in ALL_CONTROLLERS:
        reading = controller_reading[controller_name] if controller_name in controller_reading else {}
        lines.append(f"### {controller_display_name(controller_name)}")
        lines.append("")
        lines.append(f"- {controller_notes[controller_name]}")
        lines.append("- Read the matrix task-by-task: columns mix different primary metrics by design.")
        if controller_name == "feedback_linearization_caracciolo":
            if "avg_fl_valid_fraction" in reading and np.isfinite(float(reading["avg_fl_valid_fraction"])):
                lines.append(f"- Mean FL valid fraction across the matrix: {reading['avg_fl_valid_fraction']:.3f}")
            if "avg_fl_fallback_fraction" in reading and np.isfinite(float(reading["avg_fl_fallback_fraction"])):
                lines.append(f"- Mean FL fallback fraction across the matrix: {reading['avg_fl_fallback_fraction']:.3f}")
        lines.append("")

    lines.extend(["## Key Takeaways", ""])
    pc1_bridge = _optional_mapping_value(key_takeaways, "pc1_bridge")
    pc2_bridge = _optional_mapping_value(key_takeaways, "pc2_bridge")
    adaptive_bridge = _optional_mapping_value(key_takeaways, "adaptive_pc1_bridge")
    adaptive_pc2_bridge = _optional_mapping_value(key_takeaways, "adaptive_pc2_bridge")
    fl_delicate = _optional_mapping_value(key_takeaways, "fl_most_delicate_case")
    if pc1_bridge is not None:
        lines.append(
            f"- PC1 bridge is fixed by construction: poor excitation is `{pc1_bridge['poor_task']}`, rich excitation is `{pc1_bridge['rich_task']}`."
        )
    if pc2_bridge is not None:
        lines.append(
            f"- PC2 bridge is fixed by construction: poor excitation is `{pc2_bridge['poor_task']}`, rich excitation is `{pc2_bridge['rich_task']}`."
        )
    if adaptive_bridge is not None:
        lines.append(
            f"- Adaptive PC1 rover-estimate movement is compared on the structural bridge itself: `{adaptive_bridge['poor_task']}` score = {adaptive_bridge['poor_rover_movement_score']:.5f}, `{adaptive_bridge['rich_task']}` score = {adaptive_bridge['rich_rover_movement_score']:.5f}."
        )
    if adaptive_pc2_bridge is not None:
        lines.append(
            f"- Adaptive PC2 terrain-estimate movement is compared on the structural bridge itself: `{adaptive_pc2_bridge['poor_task']}` score = {adaptive_pc2_bridge['poor_terrain_movement_score']:.5f}, `{adaptive_pc2_bridge['rich_task']}` score = {adaptive_pc2_bridge['rich_terrain_movement_score']:.5f}."
        )
    if fl_delicate is not None:
        lines.append(
            f"- Most delicate FL matrix case: `{fl_delicate['profile']}/{fl_delicate['task']}` with valid fraction {fl_delicate['valid_fraction']:.3f}"
        )
    lines.extend(
        [
            "- The intended project narrative is now explicit: structural analysis -> excitation richness -> estimate movement quality, terrain-parameter adaptation quality, and controller behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report(
    *,
    out_root: str,
    structural_root: str,
    dt: float,
    gains_file: str,
    controller_reports_root: str,
    profile_keys: set[str] | None = None,
    task_keys: set[str] | None = None,
    controller_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Generate the full integrated Caracciolo report bundle."""
    out_path = Path(out_root)
    summary_dir = out_path / "summary"
    out_path.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    structural_path = Path(structural_root)
    controller_reports_path = Path(controller_reports_root)
    structural_summary = load_caracciolo_structural_summary(structural_path)
    nominal_config = load_config()

    profiles = _select_by_keys(_default_profiles(), profile_keys)
    tasks = _select_by_keys(_default_tasks(), task_keys)
    controllers = [name for name in ALL_CONTROLLERS if controller_keys is None or name in controller_keys]

    matrix_cases: dict[str, dict[str, dict[str, Any]]] = {}
    result_index: dict[tuple[str, str, str], Any] = {}
    for profile in profiles:
        profile_cases: dict[str, dict[str, Any]] = {}
        for task in tasks:
            case_entry = _case_entry(task, profile)
            case_entry["out_root"] = str(out_path)
            for controller_name in controllers:
                run_entry, result = _run_matrix_case(
                    task=task,
                    profile=profile,
                    controller_name=controller_name,
                    dt=dt,
                    gains_file=gains_file,
                    nominal_config=nominal_config,
                    out_root=out_path,
                    controller_reports_root=controller_reports_path,
                )
                case_entry["runs"].append(json_ready(run_entry))
                result_index[(profile.key, task.key, controller_name)] = result
            profile_cases[task.key] = case_entry
        matrix_cases[profile.key] = profile_cases

    summary_figures: list[str] = []
    summary_figures.append(_plot_structural_bridge_overview(structural_summary, out_path=summary_dir / "00_structural_bridge_overview.png"))
    for profile, filename in (
        (next((item for item in profiles if item.key == "nominal"), None), "01_nominal_matrix.png"),
        (next((item for item in profiles if item.key == "pc1_inertial_mismatch"), None), "02_pc1_matrix.png"),
        (next((item for item in profiles if item.key == "pc2_terrain_mismatch"), None), "03_pc2_matrix.png"),
    ):
        if profile is None:
            continue
        fig_rel = _plot_metric_matrix(matrix_cases, profile=profile, tasks=tasks, controllers=controllers, out_path=summary_dir / filename)
        if fig_rel is not None:
            summary_figures.append(fig_rel)
    for profile, filename in (
        (next((item for item in profiles if item.key == "pc1_inertial_mismatch"), None), "04_pc1_degradation_vs_nominal.png"),
        (next((item for item in profiles if item.key == "pc2_terrain_mismatch"), None), "05_pc2_degradation_vs_nominal.png"),
    ):
        if profile is None or "nominal" not in matrix_cases:
            continue
        fig_rel = _plot_degradation_vs_nominal(
            matrix_cases,
            profile=profile,
            tasks=tasks,
            controllers=controllers,
            out_path=summary_dir / filename,
        )
        if fig_rel is not None:
            summary_figures.append(fig_rel)
    fig_rel = _plot_adaptive_pc1_estimates(result_index, out_path=summary_dir / "06_adaptive_pc1_estimates.png")
    if fig_rel is not None:
        summary_figures.append(fig_rel)
    fig_rel = _plot_fl_validity_conditioning_summary(
        matrix_cases,
        tasks=tasks,
        profiles=profiles,
        out_path=summary_dir / "07_fl_validity_conditioning_summary.png",
    )
    if fig_rel is not None:
        summary_figures.append(fig_rel)
    fig_rel = _plot_extended_theory_overview(
        structural_summary,
        out_path=summary_dir / "08_extended_theory_overview.png",
    )
    if fig_rel is not None:
        summary_figures.append(fig_rel)

    controller_reading = _compute_controller_reading(matrix_cases, tasks=tasks, controllers=controllers)
    key_takeaways = _compute_key_takeaways(matrix_cases, controller_reading, tasks=tasks)

    manifest = {
        "analysis_scope": "Caracciolo final integrated structural-control report",
        "out_root": str(out_path),
        "structural_root": str(structural_path),
        "controller_reports_root": str(controller_reports_path),
        "dt": float(dt),
        "gains_file": str(gains_file),
        "profiles": json_ready([asdict(profile) for profile in profiles]),
        "tasks": json_ready([asdict(task) for task in tasks]),
        "controllers": list(controllers),
        "structural_summary": json_ready(structural_summary),
        "matrix": json_ready(matrix_cases),
        "summary_figures": summary_figures,
        "controller_specific_reading": json_ready(controller_reading),
        "key_takeaways": json_ready(key_takeaways),
    }

    report_json = out_path / "caracciolo_final_integrated_report.json"
    report_md = out_path / "caracciolo_final_integrated_report.md"
    report_json.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(
        _markdown_for_report(
            structural_summary=structural_summary,
            profiles=profiles,
            tasks=tasks,
            matrix_cases=matrix_cases,
            summary_figures=summary_figures,
            controller_reading=controller_reading,
            key_takeaways=key_takeaways,
        ),
        encoding="utf-8",
    )
    return manifest


def _parse_csv_filter(raw: str) -> set[str] | None:
    if raw.strip() == "":
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Caracciolo final integrated structural-control report.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/controllers/caracciolo/final_integrated_report",
    )
    parser.add_argument(
        "--structural-root",
        default="ros2_ws/analysis_out/structural/Caracciolo",
    )
    parser.add_argument(
        "--controller-reports-root",
        default="analysis_out/controllers/caracciolo",
    )
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default=default_caracciolo_gains_file())
    parser.add_argument(
        "--profiles",
        default="",
        help="Comma-separated subset of profiles: nominal,pc1_inertial_mismatch,pc2_terrain_mismatch",
    )
    parser.add_argument(
        "--tasks",
        default="",
        help="Comma-separated subset of tasks, for example 10_posture,20_straight,65_track_figure8",
    )
    parser.add_argument(
        "--controllers",
        default="",
        help="Comma-separated subset of controller names.",
    )
    args = parser.parse_args()

    manifest = build_report(
        out_root=args.out_root,
        structural_root=args.structural_root,
        controller_reports_root=args.controller_reports_root,
        dt=args.dt,
        gains_file=args.gains_file,
        profile_keys=_parse_csv_filter(args.profiles),
        task_keys=_parse_csv_filter(args.tasks),
        controller_keys=_parse_csv_filter(args.controllers),
    )
    print(json.dumps({"report": str(Path(manifest["out_root"]) / "caracciolo_final_integrated_report.json")}, indent=2))


if __name__ == "__main__":
    main()
