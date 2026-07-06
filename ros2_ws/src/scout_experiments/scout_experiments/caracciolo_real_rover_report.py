# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Real-rover robustness report for Caracciolo controllers.

The report compares several Caracciolo controllers across a matrix of
realism-layer profiles and representative tasks to show how nominal controller
families behave once actuator/sensor nonidealities and parameter mismatch are
introduced.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from scout_experiments.caracciolo_real_rover_profiles import (
    default_real_rover_profiles,
    real_rover_model_kwargs,
    real_rover_parameter_profile,
)
from scout_experiments.caracciolo_report_common import (
    controller_display_name,
    json_ready,
    scenario_config_dir,
    write_simulation_result_artifact,
)
from scout_experiments.closed_loop_simulation_caracciolo import plot_result, run_closed_loop
from scout_model_caracciolo.config import load_config


CONTROLLERS = (
    "joint_pd_caracciolo",
    "computed_torque_caracciolo",
    "backstepping_caracciolo",
    "adaptive_backstepping_caracciolo_tracking",
    "feedback_linearization_caracciolo",
)


@dataclass(frozen=True)
class RealRoverTask:
    """One task used in the realistic Caracciolo controller comparison."""

    key: str
    title: str
    scenario_file: Path
    objective: str
    primary_metric_key: str
    primary_metric_label: str
    note: str = ""


@dataclass(frozen=True)
class RealRoverProfileDef:
    """Lightweight descriptor for one realism profile family."""

    key: str
    title: str
    note: str


def _default_tasks() -> list[RealRoverTask]:
    """Return the canonical task set used by the real-rover report."""
    config_dir = scenario_config_dir()
    return [
        RealRoverTask(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Terminal posture regulation under actuator/sensor realism.",
            primary_metric_key="posture_final_position_error",
            primary_metric_label="final position error [m]",
        ),
        RealRoverTask(
            key="20_straight",
            title="Straight accel/decel",
            scenario_file=config_dir / "straight_accel_decel.yaml",
            objective="Longitudinal trajectory tracking with delay, lag, and sensor corruption.",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
        ),
        RealRoverTask(
            key="40_circle",
            title="Circle",
            scenario_file=config_dir / "circle.yaml",
            objective="Smooth curved trajectory tracking under practical nonidealities.",
            primary_metric_key="path_radial_rms",
            primary_metric_label="path radial RMS [m]",
        ),
        RealRoverTask(
            key="50_figure8",
            title="Figure-8",
            scenario_file=config_dir / "figure8.yaml",
            objective="Curvature-changing trajectory tracking under practical nonidealities.",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
        ),
        RealRoverTask(
            key="60_track_circle",
            title="Track circle",
            scenario_file=config_dir / "track_circle.yaml",
            objective="Path-following robustness on a circular track under realistic actuation and sensing.",
            primary_metric_key="path_radial_rms",
            primary_metric_label="path radial RMS [m]",
        ),
        RealRoverTask(
            key="65_track_figure8",
            title="Track figure-8",
            scenario_file=config_dir / "track_figure8.yaml",
            objective="Path-following robustness on a figure-8 under realistic actuation and sensing.",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
        ),
    ]


def _default_profiles() -> list[RealRoverProfileDef]:
    return [
        RealRoverProfileDef(key=profile.key, title=profile.title, note=profile.note)
        for profile in default_real_rover_profiles().values()
    ]


def _metric(summary: dict[str, Any], key: str) -> float:
    value = summary.get(key, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _run_case(
    *,
    task: RealRoverTask,
    profile: RealRoverProfileDef,
    controller_name: str,
    dt: float,
    gains_file: str,
    nominal_config,
    out_root: Path,
) -> dict[str, Any]:
    run_dir = out_root / profile.key / task.key / controller_name
    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_closed_loop(
        controller_name=controller_name,
        scenario_file=str(task.scenario_file),
        dt=dt,
        gains_file=gains_file,
        plant_model="caracciolo_real_rover",
        model_kwargs=real_rover_model_kwargs(profile.key, nominal_config),
    )
    plot_result(result, controller_name, save_dir=str(run_dir), plant_model="caracciolo_real_rover")
    write_simulation_result_artifact(result, run_dir)
    summary = dict(result.summary)
    return {
        "controller": controller_name,
        "controller_label": controller_display_name(controller_name),
        "output_dir": str(run_dir),
        "summary": summary,
        "primary_metric_value": _metric(summary, task.primary_metric_key),
    }


def _plot_primary_metric_heatmap(
    *,
    profile: RealRoverProfileDef,
    tasks: list[RealRoverTask],
    controller_results: dict[str, dict[str, dict[str, Any]]],
    out_root: Path,
) -> None:
    matrix = np.full((len(CONTROLLERS), len(tasks)), np.nan, dtype=float)
    for row_idx, controller_name in enumerate(CONTROLLERS):
        for col_idx, task in enumerate(tasks):
            try:
                matrix[row_idx, col_idx] = float(controller_results[profile.key][task.key][controller_name]["primary_metric_value"])
            except KeyError:
                continue

    fig, ax = plt.subplots(figsize=(1.8 * len(tasks) + 2.0, 0.7 * len(CONTROLLERS) + 2.0))
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(tasks)), [task.key for task in tasks], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(CONTROLLERS)), [controller_display_name(name) for name in CONTROLLERS])
    ax.set_title(f"{profile.title}: primary tracking metric")
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            if not np.isfinite(value):
                text = "n/a"
                color = "black"
            else:
                text = f"{value:.3f}" if abs(value) >= 1.0e-3 else f"{value:.1e}"
                rgba = image.cmap(image.norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                color = "black" if luminance > 0.55 else "white"
            ax.text(col_idx, row_idx, text, ha="center", va="center", color=color, fontsize=8)
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("primary metric")
    fig.tight_layout()
    fig.savefig(out_root / profile.key / "00_primary_metric_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _markdown(
    *,
    dt: float,
    profiles: list[RealRoverProfileDef],
    tasks: list[RealRoverTask],
    controller_results: dict[str, dict[str, dict[str, Any]]],
) -> str:
    lines = [
        "# Caracciolo Real Rover Report",
        "",
        "This report studies practical robustness by wrapping the reduced / extended Caracciolo plant with actuator and sensor realism, while keeping the controller laws unchanged.",
        "",
        f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
        "",
    ]
    for profile in profiles:
        lines.extend(
            [
                f"## {profile.title}",
                "",
                profile.note,
                "",
            ]
        )
        for task in tasks:
            lines.extend(
                [
                    f"### {task.key} - {task.title}",
                    "",
                    f"- Objective: {task.objective}",
                    f"- Primary metric: `{task.primary_metric_key}` ({task.primary_metric_label})",
                    "",
                ]
            )
            for controller_name in CONTROLLERS:
                result = controller_results[profile.key][task.key][controller_name]
                summary = result["summary"]
                extras: list[str] = []
                if "real_rover_command_saturation_fraction" in summary:
                    extras.append(f"sat={summary['real_rover_command_saturation_fraction']:.3f}")
                if "real_rover_measurement_error_rms" in summary:
                    extras.append(f"meas_rms={summary['real_rover_measurement_error_rms']:.4f}")
                if "real_rover_command_gap_norm_rms" in summary:
                    extras.append(f"cmd_gap={summary['real_rover_command_gap_norm_rms']:.4f}")
                if "torque_effort" in summary:
                    extras.append(f"torque_effort={summary['torque_effort']:.3f}")
                extras_text = ", ".join(extras) if extras else "no extra realism diagnostics"
                lines.append(
                    f"- {controller_display_name(controller_name)}: `{task.primary_metric_key} = {result['primary_metric_value']:.6f}`, {extras_text}"
                )
            lines.extend(["", ""])
    return "\n".join(lines)


def build_report(
    *,
    dt: float,
    out_root: Path,
    gains_file: str,
    cases: list[str] | None = None,
    profiles: list[str] | None = None,
) -> dict[str, Any]:
    """Generate the Caracciolo real-rover comparison report bundle."""
    nominal_config = load_config()
    all_tasks = _default_tasks()
    all_profiles = _default_profiles()
    if cases is not None:
        case_filter = set(cases)
        all_tasks = [task for task in all_tasks if task.key in case_filter]
    if profiles is not None:
        profile_filter = set(profiles)
        all_profiles = [profile for profile in all_profiles if profile.key in profile_filter]

    controller_results: dict[str, dict[str, dict[str, Any]]] = {}
    manifest_profiles: list[dict[str, Any]] = []
    for profile in all_profiles:
        controller_results[profile.key] = {}
        manifest_profile = {
            "key": profile.key,
            "title": profile.title,
            "note": profile.note,
            "parameter_profile": json_ready(asdict(real_rover_parameter_profile(profile.key))),
            "cases": [],
        }
        for task in all_tasks:
            controller_results[profile.key][task.key] = {}
            case_entry = {
                "key": task.key,
                "title": task.title,
                "scenario_file": str(task.scenario_file),
                "objective": task.objective,
                "primary_metric_key": task.primary_metric_key,
                "primary_metric_label": task.primary_metric_label,
                "runs": [],
            }
            for controller_name in CONTROLLERS:
                run = _run_case(
                    task=task,
                    profile=profile,
                    controller_name=controller_name,
                    dt=dt,
                    gains_file=gains_file,
                    nominal_config=nominal_config,
                    out_root=out_root,
                )
                controller_results[profile.key][task.key][controller_name] = run
                case_entry["runs"].append(json_ready(run))
            manifest_profile["cases"].append(case_entry)
        manifest_profiles.append(manifest_profile)
        _plot_primary_metric_heatmap(
            profile=profile,
            tasks=all_tasks,
            controller_results=controller_results,
            out_root=out_root,
        )

    manifest = {
        "dt": float(dt),
        "controllers": list(CONTROLLERS),
        "profiles": manifest_profiles,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "caracciolo_real_rover_report.json").write_text(
        json.dumps(json_ready(manifest), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (out_root / "caracciolo_real_rover_report.md").write_text(
        _markdown(
            dt=dt,
            profiles=all_profiles,
            tasks=all_tasks,
            controller_results=controller_results,
        ),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the realistic Caracciolo rover robustness matrix.")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--profiles", nargs="*", default=None)
    args = parser.parse_args()

    manifest = build_report(
        dt=float(args.dt),
        out_root=Path(args.out_root),
        gains_file=str(args.gains_file),
        cases=args.cases,
        profiles=args.profiles,
    )
    print(json.dumps(json_ready(manifest), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
