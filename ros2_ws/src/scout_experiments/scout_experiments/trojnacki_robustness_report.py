# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Robustness matrix report for Trojnacki controllers.

This report perturbs selected Trojnacki plant parameters and compares how the
controller families degrade on nominal tasks and on the wheel-bench adaptive
identification bridge cases.
"""

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from typing import TypeVar

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

from scout_controllers.controllers_trojnacki import CONTROLLERS_TROJNACKI
from scout_controllers.gains_trojnacki import (
    default_trojnacki_gains_file,
    load_trojnacki_gains_profile,
)
from scout_experiments.closed_loop_report_trojnacki import (
    ReportCaseTrojnacki,
    _drive_resistance_nominal_from_result,
    _final_drive_resistance_hat_from_result,
    _identification_cases_trojnacki,
    _is_identification_pc1_case,
    _is_identification_pc2_case,
    _summarize_case_trojnacki,
    _tracking_cases_trojnacki,
    build_report_trojnacki,
    plot_result_trojnacki,
)
from scout_experiments.report_common_trojnacki import (
    CONTROLLER_LABELS_TROJNACKI,
    CONTROLLER_REPORT_DIRS_TROJNACKI,
    controller_display_name_trojnacki,
    json_ready_trojnacki,
    load_json_trojnacki,
    nominal_controller_report_dir_trojnacki,
    write_simulation_result_artifact_trojnacki,
)
from scout_experiments.simulation_engine_trojnacki import ClosedLoopSimulatorTrojnacki
from scout_model_trojnacki.model_bridge_trojnacki import TrojnackiModelBridge
from scout_scenarios.trajectory_generator_trojnacki import TrajectoryGeneratorTrojnacki


CONTROLLERS = tuple(CONTROLLER_LABELS_TROJNACKI.keys())
TASK_COLOR_MAP = {
    "joint_pd_trojnacki": "#4e79a7",
    "computed_torque_trojnacki": "#f28e2b",
    "backstepping_trojnacki": "#59a14f",
    "adaptive_backstepping_trojnacki": "#e15759",
}

T = TypeVar("T")


@dataclass(frozen=True)
class RobustnessTaskTrojnacki:
    """One rover-level task used in the robustness study."""

    key: str
    title: str
    primary_metric_key: str
    primary_metric_label: str
    note: str = ""


@dataclass(frozen=True)
class RobustnessProfileTrojnacki:
    """One parameter-mismatch profile used in the robustness matrix."""

    key: str
    title: str
    note: str
    scale_factors: dict[str, float]
    absolute_overrides: dict[str, Any]
    affects_electrical_adaptation: bool = False


def _default_tasks() -> list[RobustnessTaskTrojnacki]:
    return [
        RobustnessTaskTrojnacki(
            key="20_straight",
            title="Straight accel/decel",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="Poor-excitation nominal motion used as the clean baseline.",
        ),
        RobustnessTaskTrojnacki(
            key="50_figure8",
            title="Figure-8 trajectory",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="Main curvature-changing stress task for rover tracking.",
        ),
        RobustnessTaskTrojnacki(
            key="60_track_circle",
            title="Track circle",
            primary_metric_key="path_radial_rms",
            primary_metric_label="path radial RMS [m]",
            note="Geometric path-following task on a smooth closed curve.",
        ),
        RobustnessTaskTrojnacki(
            key="65_track_figure8",
            title="Track figure-8",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
            note="Main path-following stress task under changing curvature and off-path initialization.",
        ),
    ]


def _default_identification_cases() -> list[ReportCaseTrojnacki]:
    case_map = {case.key: case for case in _identification_cases_trojnacki()}
    ordered_keys = ("10_pc1_common_reversal", "30_pc2_highspeed_multisine")
    return [case_map[key] for key in ordered_keys]


def _default_profiles() -> list[RobustnessProfileTrojnacki]:
    return [
        RobustnessProfileTrojnacki(
            key="nominal",
            title="Nominal reference",
            note="Controller and plant share the same nominal Trojnacki parameter set.",
            scale_factors={},
            absolute_overrides={},
            affects_electrical_adaptation=False,
        ),
        RobustnessProfileTrojnacki(
            key="payload_inertia_mismatch",
            title="Payload / inertia mismatch",
            note="Plant-only increase in total mass, platform inertia, center-of-mass height, and softer vertical stiffness to mimic payload uncertainty.",
            scale_factors={
                "platform.m_R_kg": 1.10,
                "platform.I_R_kg_m2": 1.15,
                "platform.z_CM_m": 1.10,
                "platform.k_r_N_per_m": 0.90,
            },
            absolute_overrides={},
            affects_electrical_adaptation=False,
        ),
        RobustnessProfileTrojnacki(
            key="terrain_friction_mismatch",
            title="Terrain / friction mismatch",
            note="Plant-only change in rolling resistance and Dugoff tire parameters to emulate a rougher, lower-friction contact patch than the nominal design model.",
            scale_factors={
                "wheel.f_r": 1.25,
                "dugoff.mu_0": 0.90,
                "dugoff.C_a_N": 0.90,
                "dugoff.C_b_N": 0.90,
            },
            absolute_overrides={},
            affects_electrical_adaptation=False,
        ),
        RobustnessProfileTrojnacki(
            key="electrical_drive_mismatch",
            title="Electrical drive mismatch",
            note="Plant-only mismatch on the wheel-drive electrical constants used by the adaptive branch, plus a small efficiency drift on the actuator chain.",
            scale_factors={
                "drive_unit.R_a_ohm": 1.10,
                "drive_unit.k_b_V_s_per_rad": 1.08,
                "drive_unit.k_t_N_m_per_A": 0.94,
                "drive_unit.eta_d": 0.95,
            },
            absolute_overrides={},
            affects_electrical_adaptation=True,
        ),
        RobustnessProfileTrojnacki(
            key="combined_mismatch",
            title="Combined mismatch",
            note="Moderate simultaneous payload, terrain, and electrical mismatch on the plant while the controller remains nominal.",
            scale_factors={
                "platform.m_R_kg": 1.08,
                "platform.I_R_kg_m2": 1.10,
                "platform.z_CM_m": 1.08,
                "platform.k_r_N_per_m": 0.92,
                "wheel.f_r": 1.15,
                "dugoff.mu_0": 0.92,
                "dugoff.C_a_N": 0.92,
                "dugoff.C_b_N": 0.92,
                "drive_unit.R_a_ohm": 1.08,
                "drive_unit.k_b_V_s_per_rad": 1.06,
                "drive_unit.k_t_N_m_per_A": 0.95,
                "drive_unit.eta_d": 0.96,
            },
            absolute_overrides={},
            affects_electrical_adaptation=True,
        ),
    ]


def _select_by_keys(items: list[T], requested_keys: set[str] | None) -> list[T]:
    if not requested_keys:
        return list(items)
    return [item for item in items if getattr(item, "key") in requested_keys]


def _report_has_cases(report: dict[str, Any], required_case_keys: set[str]) -> bool:
    case_keys = {str(case["key"]) for case in report.get("cases", [])}
    return required_case_keys.issubset(case_keys)


def _case_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(case["key"]): dict(case) for case in report.get("cases", [])}


def _float_or_none(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _primary_metric_value(case_summary: dict[str, Any], metric_key: str) -> float:
    if metric_key not in case_summary:
        raise KeyError(f"missing required Trojnacki robustness metric {metric_key!r}")
    return float(case_summary[metric_key])


def _get_dotted_parameter(mapping: dict[str, Any], dotted_path: str) -> Any:
    current: Any = mapping
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"unknown Trojnacki parameter path {dotted_path!r}")
        current = current[part]
    return current


def _set_dotted_parameter(mapping: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    current = mapping
    for part in parts[:-1]:
        next_value = current.get(part)
        if not isinstance(next_value, dict):
            raise KeyError(f"unknown Trojnacki parameter path {dotted_path!r}")
        current = next_value
    current[parts[-1]] = value


def _scaled_parameter_value(value: Any, scale: float) -> Any:
    array = np.asarray(value, dtype=float)
    scaled = array * float(scale)
    if np.isscalar(value) or array.ndim == 0:
        return float(np.asarray(scaled, dtype=float).reshape(-1)[0])
    return scaled.tolist()


def _build_parameter_data_for_profile(
    base_parameter_data: dict[str, Any],
    profile: RobustnessProfileTrojnacki,
) -> dict[str, Any]:
    parameter_data = copy.deepcopy(base_parameter_data)
    for dotted_path, scale in profile.scale_factors.items():
        current_value = _get_dotted_parameter(parameter_data, dotted_path)
        _set_dotted_parameter(parameter_data, dotted_path, _scaled_parameter_value(current_value, scale))
    for dotted_path, value in profile.absolute_overrides.items():
        _set_dotted_parameter(parameter_data, dotted_path, copy.deepcopy(value))
    return parameter_data


def run_closed_loop_trojnacki_perturbed(
    controller_name: str,
    scenario_file: str,
    *,
    duration: float | None = None,
    dt: float = 0.005,
    gains_file: str | None = None,
    gains_profile: str | None = None,
    gains_override: dict[str, object] | None = None,
    plant_parameter_data: dict[str, Any] | None = None,
    controller_config_path: str | None = None,
) -> Any:
    if controller_name not in CONTROLLERS_TROJNACKI:
        raise ValueError(f"Unknown Trojnacki controller: {controller_name}")

    controller_model = TrojnackiModelBridge(config_path=controller_config_path)
    plant_model = TrojnackiModelBridge(
        config_path=controller_config_path,
        parameter_data=controller_model.make_parameter_dict() if plant_parameter_data is None else plant_parameter_data,
    )
    trajectory = TrajectoryGeneratorTrojnacki.from_yaml(scenario_file, model=controller_model)
    gains_path = gains_file or default_trojnacki_gains_file()
    gains = load_trojnacki_gains_profile(gains_path, controller_name, gains_profile, strict=True)
    if gains_override:
        gains.update(dict(gains_override))
    controller_cls = CONTROLLERS_TROJNACKI[controller_name]
    controller = controller_cls(controller_model, gains)
    simulator = ClosedLoopSimulatorTrojnacki(plant_model, controller, trajectory)
    return simulator.run(duration=duration, dt=dt)


def _load_or_generate_nominal_report(
    controller_name: str,
    *,
    controller_reports_root: Path,
    generated_reports_root: Path,
    required_case_keys: set[str],
    dt: float,
    gains_file: str,
    duration_override: float | None,
) -> tuple[dict[str, Any], Path, str]:
    external_dir = nominal_controller_report_dir_trojnacki(controller_name, reports_root=controller_reports_root)
    external_json = external_dir / "closed_loop_report_trojnacki.json"
    if external_json.exists():
        external_report = load_json_trojnacki(external_json)
        if _report_has_cases(external_report, required_case_keys):
            return external_report, external_dir, "external"

    generated_dir = generated_reports_root / "nominal" / CONTROLLER_REPORT_DIRS_TROJNACKI[controller_name]
    generated_dir.mkdir(parents=True, exist_ok=True)
    report = build_report_trojnacki(
        str(generated_dir),
        controller_name=controller_name,
        dt=dt,
        gains_file=gains_file,
        case_keys=required_case_keys,
        duration_override=duration_override,
    )
    return report, generated_dir, "generated"


def _run_mismatch_case(
    *,
    task: RobustnessTaskTrojnacki,
    profile: RobustnessProfileTrojnacki,
    case: ReportCaseTrojnacki,
    controller_name: str,
    dt: float,
    gains_file: str,
    duration_override: float | None,
    report_root: Path,
    base_parameter_data: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    out_dir = report_root / "generated_artifacts" / "profiles" / profile.key / task.key / controller_name
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_closed_loop_trojnacki_perturbed(
        controller_name=controller_name,
        scenario_file=str(case.scenario_file),
        duration=duration_override,
        dt=dt,
        gains_file=gains_file,
        gains_profile=case.gains_profile,
        plant_parameter_data=_build_parameter_data_for_profile(base_parameter_data, profile),
    )
    plot_result_trojnacki(result, controller_name, str(out_dir))
    write_simulation_result_artifact_trojnacki(result, out_dir)
    summary = _summarize_case_trojnacki(result, case, out_dir, report_root)
    return summary, result


def _run_identification_case(
    *,
    case: ReportCaseTrojnacki,
    profile: RobustnessProfileTrojnacki,
    dt: float,
    gains_file: str,
    duration_override: float | None,
    report_root: Path,
    base_parameter_data: dict[str, Any],
    gains_override: dict[str, object] | None = None,
) -> tuple[dict[str, Any], Any]:
    out_dir = report_root / "generated_artifacts" / "identification" / profile.key / case.key
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_closed_loop_trojnacki_perturbed(
        controller_name="adaptive_backstepping_trojnacki",
        scenario_file=str(case.scenario_file),
        duration=duration_override,
        dt=dt,
        gains_file=gains_file,
        gains_profile=case.gains_profile,
        gains_override=gains_override,
        plant_parameter_data=_build_parameter_data_for_profile(base_parameter_data, profile),
    )
    plot_result_trojnacki(result, "adaptive_backstepping_trojnacki", str(out_dir))
    write_simulation_result_artifact_trojnacki(result, out_dir)
    summary = _summarize_case_trojnacki(result, case, out_dir, report_root)
    return summary, result


def _annotate_heatmap(ax: plt.Axes, image, matrix: np.ndarray, *, formatter: str) -> None:
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            if not np.isfinite(value):
                text = "n/a"
                color = "black"
            else:
                text = format(value, formatter)
                rgba = image.cmap(image.norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                color = "black" if luminance > 0.55 else "white"
            ax.text(col_idx, row_idx, text, ha="center", va="center", color=color, fontsize=8)


def _plot_profile_matrix(
    *,
    profiles: list[dict[str, Any]],
    tasks: list[RobustnessTaskTrojnacki],
    controllers: list[str],
    value_key: str,
    title: str,
    colorbar_label: str,
    out_path: Path,
    formatter: str = ".3f",
) -> str | None:
    if not profiles:
        return None

    cols = min(2, max(len(profiles), 1))
    rows = int(np.ceil(len(profiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 3.1 * rows + 0.6), squeeze=False)
    axes_flat = list(axes.ravel())
    last_image = None
    for ax, profile in zip(axes_flat, profiles):
        matrix = np.full((len(controllers), len(tasks)), np.nan, dtype=float)
        case_map = {str(case["key"]): case for case in profile["cases"]}
        for row_idx, controller_name in enumerate(controllers):
            for col_idx, task in enumerate(tasks):
                case = case_map.get(task.key)
                if case is None:
                    continue
                run = next((item for item in case["runs"] if item["controller"] == controller_name), None)
                if run is None:
                    continue
                value = run.get(value_key)
                if value is None:
                    value = run.get("summary", {}).get(value_key)
                if value is None and value_key == "primary_metric_value":
                    value = run.get("primary_metric_value")
                if value is None:
                    continue
                matrix[row_idx, col_idx] = float(value)
        masked = np.ma.masked_invalid(matrix)
        image = ax.imshow(masked, aspect="auto", cmap="viridis")
        last_image = image
        ax.set_title(str(profile["title"]))
        ax.set_xticks(np.arange(len(tasks)), [task.key for task in tasks], rotation=20, ha="right")
        ax.set_yticks(np.arange(len(controllers)), [controller_display_name_trojnacki(name) for name in controllers])
        _annotate_heatmap(ax, image, matrix, formatter=formatter)
    for ax in axes_flat[len(profiles) :]:
        ax.axis("off")
    if last_image is not None:
        cbar = fig.colorbar(last_image, ax=axes_flat[: len(profiles)], fraction=0.025, pad=0.03)
        cbar.set_label(colorbar_label)
    fig.suptitle(title)
    fig.subplots_adjust(left=0.12, right=0.92, top=0.88, bottom=0.16, wspace=0.32, hspace=0.38)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parent.parent))


def _plot_average_degradation(
    *,
    profiles: list[dict[str, Any]],
    controllers: list[str],
    out_path: Path,
) -> str | None:
    mismatch_profiles = [profile for profile in profiles if str(profile["key"]) != "nominal"]
    if not mismatch_profiles:
        return None

    x = np.arange(len(mismatch_profiles), dtype=float)
    width = min(0.72 / max(len(controllers), 1), 0.24)
    fig, ax = plt.subplots(figsize=(1.5 * len(mismatch_profiles) + 4.4, 4.2))
    for idx, controller_name in enumerate(controllers):
        values: list[float] = []
        for profile in mismatch_profiles:
            ratios: list[float] = []
            for case in profile["cases"]:
                run = next((item for item in case["runs"] if item["controller"] == controller_name), None)
                if run is None:
                    continue
                ratio = _float_or_none(run.get("primary_metric_degradation_ratio"))
                if ratio is not None:
                    ratios.append(float(ratio))
            values.append(float(np.mean(ratios)) if ratios else float("nan"))
        offset = (idx - 1.5) * width
        ax.bar(
            x + (idx - 0.5 * (len(controllers) - 1)) * width,
            values,
            width=width,
            color=TASK_COLOR_MAP.get(controller_name, "#4e79a7"),
            label=controller_display_name_trojnacki(controller_name),
        )
    ax.axhline(1.0, linestyle="--", color="black", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x, [str(profile["key"]) for profile in mismatch_profiles], rotation=20, ha="right")
    ax.set_ylabel("mean primary-metric ratio vs nominal")
    ax.set_title("Trojnacki robustness: average degradation vs nominal")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parent.parent))


def _plot_adaptive_identification_under_mismatch(
    *,
    identification_profiles: list[dict[str, Any]],
    out_path: Path,
) -> str | None:
    if not identification_profiles:
        return None

    cols = min(2, max(len(identification_profiles), 1))
    rows = int(np.ceil(len(identification_profiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows), squeeze=False)
    axes_flat = list(axes.ravel())
    for ax, profile in zip(axes_flat, identification_profiles):
        labels = [str(case["title"]) for case in profile["cases"]]
        values = [float(case["parameter_true_rel_error_final"]) for case in profile["cases"]]
        colors = [
            "#4e79a7" if str(case["parameter_label"]) == "R_d" else "#e15759"
            for case in profile["cases"]
        ]
        x = np.arange(len(labels), dtype=float)
        ax.bar(x, values, color=colors)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel("final target-param rel. error")
        ax.set_title(str(profile["title"]))
        ax.grid(True, axis="y", alpha=0.3)
        for idx, case in enumerate(profile["cases"]):
            ratio = _float_or_none(case.get("identified_parameter_true_relative_error_rms_ratio"))
            if ratio is None:
                ratio_text = "-"
            else:
                ratio_text = f"err ratio={ratio:.3f}"
            ax.text(x[idx], values[idx] + 0.01, ratio_text, ha="center", va="bottom", fontsize=8)
    for ax in axes_flat[len(identification_profiles) :]:
        ax.axis("off")
    fig.suptitle("Adaptive electrical identification under plant mismatch")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parent.parent))


def _profile_change_summary(profile: RobustnessProfileTrojnacki) -> str:
    items: list[str] = []
    for dotted_path, scale in profile.scale_factors.items():
        items.append(f"{dotted_path} x{float(scale):.3f}")
    for dotted_path, value in profile.absolute_overrides.items():
        items.append(f"{dotted_path} -> {value}")
    return ", ".join(items) if items else "no parameter changes"


def _best_controller_for_profile(profile_entry: dict[str, Any]) -> str | None:
    averages: list[tuple[str, float]] = []
    controllers = sorted({str(run["controller"]) for case in profile_entry["cases"] for run in case["runs"]})
    for controller_name in controllers:
        ratios: list[float] = []
        for case in profile_entry["cases"]:
            run = next((item for item in case["runs"] if item["controller"] == controller_name), None)
            if run is None:
                continue
            ratio = _float_or_none(run.get("primary_metric_degradation_ratio"))
            if ratio is not None:
                ratios.append(ratio)
        if ratios:
            averages.append((controller_name, float(np.mean(ratios))))
    if not averages:
        return None
    averages.sort(key=lambda item: item[1])
    return controller_display_name_trojnacki(averages[0][0])


def _most_sensitive_task_for_profile(profile_entry: dict[str, Any]) -> str | None:
    task_scores: list[tuple[str, float]] = []
    for case in profile_entry["cases"]:
        ratios = [
            float(run["primary_metric_degradation_ratio"])
            for run in case["runs"]
            if _float_or_none(run.get("primary_metric_degradation_ratio")) is not None
        ]
        if ratios:
            task_scores.append((str(case["title"]), float(np.mean(ratios))))
    if not task_scores:
        return None
    task_scores.sort(key=lambda item: item[1], reverse=True)
    return task_scores[0][0]


def _compute_key_takeaways(
    *,
    profiles: list[dict[str, Any]],
    identification_profiles: list[dict[str, Any]],
) -> list[str]:
    takeaways: list[str] = []
    mismatch_profiles = [profile for profile in profiles if str(profile["key"]) != "nominal"]
    for profile in mismatch_profiles:
        best = _best_controller_for_profile(profile)
        sensitive_task = _most_sensitive_task_for_profile(profile)
        if best is not None:
            takeaways.append(
                f"{profile['title']}: best average primary-metric robustness belongs to {best}."
            )
        if sensitive_task is not None:
            takeaways.append(
                f"{profile['title']}: the most sensitive task by average degradation is {sensitive_task}."
            )

    for profile in identification_profiles:
        best_case = min(profile["cases"], key=lambda case: float(case["parameter_true_rel_error_final"]))
        takeaways.append(
            f"{profile['title']}: adaptive electrical identification remains most accurate in {best_case['title']} "
            f"(final rel. error {float(best_case['parameter_true_rel_error_final']):.4f})."
        )

    takeaways.append(
        "All mismatch profiles keep the controller internal model nominal; only the plant parameters are perturbed, so the report reads as a true robustness study rather than a retuned redesign."
    )
    return takeaways


def _markdown_for_report(
    *,
    dt: float,
    profiles: list[dict[str, Any]],
    tasks: list[RobustnessTaskTrojnacki],
    nominal_cases: list[dict[str, Any]],
    mismatch_profiles: list[dict[str, Any]],
    identification_profiles: list[dict[str, Any]],
    summary_figures: list[str],
    key_takeaways: list[str],
) -> str:
    lines = [
        "# Trojnacki Robustness Report",
        "",
        "This report studies robustness to parameter variations and model uncertainty on the Trojnacki branch by keeping the controller design nominal and perturbing only the plant parameters.",
        "",
        f"Sampling step used in all runs: `dt = {float(dt):.6f} s`.",
        "",
        "## Methodological Position",
        "",
        "- Full-order control tasks are still evaluated on the full Trojnacki rover plant.",
        "- The controller internal model remains nominal in every profile.",
        "- Robustness is read from plant-only parameter perturbations, so any degradation is genuine model-mismatch sensitivity.",
        "- The electrical mismatch profiles perturb the same wheel-drive constants that matter to the adaptive branch, while payload and terrain profiles probe the rest of the rover dynamics.",
        "",
        "## Plant Uncertainty Profiles",
        "",
        "| Profile | Meaning | Parameter changes |",
        "| --- | --- | --- |",
    ]
    for profile in profiles:
        lines.append(
            f"| {profile['title']} | {profile['note']} | {profile['change_summary']} |"
        )
    lines.append("")

    if summary_figures:
        lines.extend(["## Summary Figures", ""])
        for figure in summary_figures:
            lines.append(f"- [{figure}]({figure})")
        lines.append("")

    lines.extend(["## Nominal Reference", ""])
    for case in nominal_cases:
        lines.append(f"### {case['title']}")
        lines.append("")
        lines.append(f"- Primary metric: `{case['primary_metric_label']}`")
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.append("")
        lines.append("| Controller | Primary metric | Peak slip ratio | Torque effort |")
        lines.append("| --- | --- | --- | --- |")
        for run in case["runs"]:
            summary = run["summary"]
            slip = _float_or_none(summary.get("slip_ratio_peak"))
            effort = _float_or_none(summary.get("torque_effort"))
            slip_text = "-" if slip is None else f"{slip:.6f}"
            effort_text = "-" if effort is None else f"{effort:.6f}"
            lines.append(
                f"| {run['controller_label']} | {float(run['primary_metric_value']):.6f} | {slip_text} | {effort_text} |"
            )
        lines.append("")

    lines.extend(["## Mismatch Robustness Matrix", ""])
    for profile in mismatch_profiles:
        lines.append(f"### {profile['title']}")
        lines.append("")
        lines.append(f"- Meaning: {profile['note']}")
        lines.append(f"- Parameter changes: {profile['change_summary']}")
        lines.append("")
        for case in profile["cases"]:
            lines.append(f"#### {case['title']}")
            lines.append("")
            lines.append(f"- Primary metric: `{case['primary_metric_label']}`")
            if case["note"]:
                lines.append(f"- Note: {case['note']}")
            lines.append("")
            lines.append("| Controller | Primary metric | Ratio vs nominal | Peak slip ratio | Solver converged fraction |")
            lines.append("| --- | --- | --- | --- | --- |")
            for run in case["runs"]:
                summary = run["summary"]
                slip = _float_or_none(summary.get("slip_ratio_peak"))
                solver = _float_or_none(summary.get("solver_converged_fraction"))
                slip_text = "-" if slip is None else f"{slip:.6f}"
                solver_text = "-" if solver is None else f"{solver:.6f}"
                lines.append(
                    f"| {run['controller_label']} | {float(run['primary_metric_value']):.6f} | {float(run['primary_metric_degradation_ratio']):.6f} | {slip_text} | {solver_text} |"
                )
            lines.append("")

    if identification_profiles:
        lines.extend(["## Adaptive Electrical Mismatch Readout", ""])
        lines.append(
            "These cases keep the adaptive controller nominal while perturbing the plant-side wheel-drive constants. "
            "The point is not perfect identification under uncertainty, but whether the estimate motion remains meaningful and whether the target parameter error stays bounded under practical mismatch."
        )
        lines.append("")
        for profile in identification_profiles:
            lines.append(f"### {profile['title']}")
            lines.append("")
            lines.append(f"- Parameter changes: {profile['change_summary']}")
            lines.append("")
            lines.append("| Case | Target parameter | Final rel. error | Identified-param RMS ratio | Gate nonzero fraction |")
            lines.append("| --- | --- | --- | --- | --- |")
            for case in profile["cases"]:
                ratio = _float_or_none(case.get("identified_parameter_true_relative_error_rms_ratio"))
                gate = _float_or_none(case.get("adaptation_gate_nonzero_fraction"))
                ratio_text = "-" if ratio is None else f"{ratio:.6f}"
                gate_text = "-" if gate is None else f"{gate:.6f}"
                lines.append(
                    f"| {case['title']} | {case['parameter_label']} | {float(case['parameter_true_rel_error_final']):.6f} | {ratio_text} | {gate_text} |"
                )
            lines.append("")

    lines.extend(["## Key Takeaways", ""])
    for takeaway in key_takeaways:
        lines.append(f"- {takeaway}")
    lines.append("")
    return "\n".join(lines)


def _parse_csv_filter(raw: str) -> set[str] | None:
    if raw.strip() == "":
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def build_report(
    *,
    out_root: str,
    controller_reports_root: str,
    dt: float,
    gains_file: str,
    controller_keys: set[str] | None = None,
    task_keys: set[str] | None = None,
    profile_keys: set[str] | None = None,
    identification_case_keys: set[str] | None = None,
    duration_override: float | None = None,
) -> dict[str, Any]:
    out_path = Path(out_root)
    summary_dir = out_path / "summary"
    generated_dir = out_path / "generated_artifacts"
    out_path.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    tasks = _select_by_keys(_default_tasks(), task_keys)
    if not tasks:
        raise ValueError("No Trojnacki robustness tasks selected")
    task_key_set = {task.key for task in tasks}
    task_case_map = {case.key: case for case in _tracking_cases_trojnacki()}

    profiles = _select_by_keys(_default_profiles(), profile_keys)
    if not profiles:
        raise ValueError("No Trojnacki robustness profiles selected")

    identification_cases = _select_by_keys(_default_identification_cases(), identification_case_keys)
    identification_case_key_set = {case.key for case in identification_cases}

    controllers = [
        controller_name
        for controller_name in CONTROLLERS
        if controller_keys is None or controller_name in controller_keys
    ]
    if not controllers:
        raise ValueError("No Trojnacki robustness controllers selected")

    controller_reports_path = Path(controller_reports_root)
    nominal_reports_root = generated_dir / "nominal_controller_reports"
    nominal_reports_root.mkdir(parents=True, exist_ok=True)

    controller_payloads: dict[str, dict[str, Any]] = {}
    for controller_name in controllers:
        report, report_root, source_kind = _load_or_generate_nominal_report(
            controller_name,
            controller_reports_root=controller_reports_path,
            generated_reports_root=nominal_reports_root,
            required_case_keys=task_key_set,
            dt=dt,
            gains_file=gains_file,
            duration_override=duration_override,
        )
        controller_payloads[controller_name] = {
            "report": report,
            "report_root": str(report_root),
            "source_kind": source_kind,
        }

    report_case_maps = {
        controller_name: _case_map(payload["report"])
        for controller_name, payload in controller_payloads.items()
    }

    nominal_cases: list[dict[str, Any]] = []
    nominal_primary_lookup: dict[tuple[str, str], float] = {}
    for task in tasks:
        case_entry: dict[str, Any] = {
            "key": task.key,
            "title": task.title,
            "primary_metric_key": task.primary_metric_key,
            "primary_metric_label": task.primary_metric_label,
            "note": task.note,
            "runs": [],
        }
        for controller_name in controllers:
            case = report_case_maps[controller_name][task.key]
            summary = dict(case["summary"])
            primary_value = _primary_metric_value(summary, task.primary_metric_key)
            nominal_primary_lookup[(task.key, controller_name)] = primary_value
            case_entry["runs"].append(
                {
                    "controller": controller_name,
                    "controller_label": controller_display_name_trojnacki(controller_name),
                    "primary_metric_value": primary_value,
                    "summary": summary,
                    "source_kind": controller_payloads[controller_name]["source_kind"],
                    "report_root": controller_payloads[controller_name]["report_root"],
                    "case_output_dir": str(case["output_dir"]),
                }
            )
        nominal_cases.append(case_entry)

    nominal_base_model = TrojnackiModelBridge()
    base_parameter_data = nominal_base_model.make_parameter_dict()

    profile_entries: list[dict[str, Any]] = []
    identification_profile_entries: list[dict[str, Any]] = []
    for profile in profiles:
        if profile.key == "nominal":
            profile_entries.append(
                {
                    "key": profile.key,
                    "title": profile.title,
                    "note": profile.note,
                    "change_summary": _profile_change_summary(profile),
                    "cases": nominal_cases,
                }
            )
            continue

        profile_cases: list[dict[str, Any]] = []
        for task in tasks:
            report_case = task_case_map[task.key]
            case_entry: dict[str, Any] = {
                "key": task.key,
                "title": task.title,
                "primary_metric_key": task.primary_metric_key,
                "primary_metric_label": task.primary_metric_label,
                "note": task.note,
                "runs": [],
            }
            for controller_name in controllers:
                summary_case, _result = _run_mismatch_case(
                    task=task,
                    profile=profile,
                    case=report_case,
                    controller_name=controller_name,
                    dt=dt,
                    gains_file=gains_file,
                    duration_override=duration_override,
                    report_root=out_path,
                    base_parameter_data=base_parameter_data,
                )
                summary = dict(summary_case["summary"])
                primary_value = _primary_metric_value(summary, task.primary_metric_key)
                nominal_value = nominal_primary_lookup[(task.key, controller_name)]
                degradation_ratio = primary_value / max(nominal_value, 1.0e-12)
                case_entry["runs"].append(
                    {
                        "controller": controller_name,
                        "controller_label": controller_display_name_trojnacki(controller_name),
                        "primary_metric_value": primary_value,
                        "primary_metric_degradation_ratio": float(degradation_ratio),
                        "summary": summary,
                        "output_dir": str(summary_case["output_dir"]),
                        "key_figures": list(summary_case["key_figures"]),
                    }
                )
            profile_cases.append(case_entry)

        profile_entries.append(
            {
                "key": profile.key,
                "title": profile.title,
                "note": profile.note,
                "change_summary": _profile_change_summary(profile),
                "cases": profile_cases,
            }
        )

        if profile.affects_electrical_adaptation and identification_cases and "adaptive_backstepping_trojnacki" in controllers:
            seed_drive_resistance: float | None = None
            seed_drive_resistance_raw: float | None = None
            seed_source_keys: list[str] = []
            stage1_estimates: list[float] = []
            stage1_nominals: list[float] = []
            case_entries: list[dict[str, Any]] = []

            gains_profile = load_trojnacki_gains_profile(
                gains_file,
                "adaptive_backstepping_trojnacki",
                strict=True,
            )
            stage2_seed_min_scale = float(
                gains_profile.get("identification_stage2_drive_seed_min_scale", 0.75)
            )
            stage2_seed_max_scale = float(
                gains_profile.get("identification_stage2_drive_seed_max_scale", 0.95)
            )

            selected_pc1 = [case for case in identification_cases if _is_identification_pc1_case(case)]
            selected_pc2 = [case for case in identification_cases if _is_identification_pc2_case(case)]
            if selected_pc2 and not selected_pc1:
                selected_pc1 = [case for case in _default_identification_cases() if _is_identification_pc1_case(case)]

            for case in selected_pc1:
                summary_case, result = _run_identification_case(
                    case=case,
                    profile=profile,
                    dt=dt,
                    gains_file=gains_file,
                    duration_override=duration_override,
                    report_root=out_path,
                    base_parameter_data=base_parameter_data,
                )
                estimate = _final_drive_resistance_hat_from_result(result)
                if estimate is not None and np.isfinite(estimate):
                    stage1_estimates.append(float(estimate))
                    seed_source_keys.append(case.key)
                nominal = _drive_resistance_nominal_from_result(result)
                if nominal is not None and np.isfinite(nominal):
                    stage1_nominals.append(float(nominal))
                summary = dict(summary_case["summary"])
                case_entries.append(
                    {
                        "key": case.key,
                        "title": case.title,
                        "parameter_label": "R_d",
                        "parameter_true_rel_error_final": float(summary["r_d_hat_true_rel_error_final"]),
                        "identified_parameter_true_relative_error_rms_ratio": float(
                            summary["identified_parameter_true_relative_error_rms_ratio"]
                        ),
                        "adaptation_gate_nonzero_fraction": _float_or_none(
                            summary.get("adaptation_gate_nonzero_fraction")
                        ),
                        "output_dir": str(summary_case["output_dir"]),
                    }
                )

            if stage1_estimates:
                seed_drive_resistance_raw = float(np.median(np.asarray(stage1_estimates, dtype=float)))
                seed_drive_resistance = seed_drive_resistance_raw
                if stage1_nominals:
                    nominal_drive_resistance = float(np.median(np.asarray(stage1_nominals, dtype=float)))
                    lower = max(stage2_seed_min_scale * nominal_drive_resistance, 1.0e-9)
                    upper = max(stage2_seed_max_scale * nominal_drive_resistance, lower)
                    seed_drive_resistance = float(np.clip(seed_drive_resistance_raw, lower, upper))

            for case in selected_pc2:
                gains_override: dict[str, object] | None = None
                if seed_drive_resistance is not None:
                    gains_override = {
                        "staged_seed_drive_resistance_absolute": seed_drive_resistance,
                    }
                summary_case, _result = _run_identification_case(
                    case=case,
                    profile=profile,
                    dt=dt,
                    gains_file=gains_file,
                    duration_override=duration_override,
                    report_root=out_path,
                    base_parameter_data=base_parameter_data,
                    gains_override=gains_override,
                )
                summary = dict(summary_case["summary"])
                entry = {
                    "key": case.key,
                    "title": case.title,
                    "parameter_label": "k_e*n_d",
                    "parameter_true_rel_error_final": float(summary["k_e_n_d_hat_true_rel_error_final"]),
                    "identified_parameter_true_relative_error_rms_ratio": float(
                        summary["identified_parameter_true_relative_error_rms_ratio"]
                    ),
                    "adaptation_gate_nonzero_fraction": _float_or_none(
                        summary.get("adaptation_gate_nonzero_fraction")
                    ),
                    "output_dir": str(summary_case["output_dir"]),
                }
                if seed_drive_resistance is not None:
                    entry["staged_seed_drive_resistance_absolute"] = float(seed_drive_resistance)
                if seed_drive_resistance_raw is not None:
                    entry["staged_seed_drive_resistance_raw_absolute"] = float(seed_drive_resistance_raw)
                if seed_source_keys:
                    entry["staged_seed_source_keys"] = list(seed_source_keys)
                case_entries.append(entry)

            identification_profile_entries.append(
                {
                    "key": profile.key,
                    "title": profile.title,
                    "note": profile.note,
                    "change_summary": _profile_change_summary(profile),
                    "cases": case_entries,
                }
            )

    summary_figures: list[str] = []
    primary_fig = _plot_profile_matrix(
        profiles=profile_entries,
        tasks=tasks,
        controllers=controllers,
        value_key="primary_metric_value",
        title="Trojnacki robustness: primary metrics across nominal and mismatched plants",
        colorbar_label="primary metric",
        out_path=summary_dir / "00_primary_metric_matrix.png",
        formatter=".3f",
    )
    if primary_fig is not None:
        summary_figures.append(primary_fig)
    degradation_fig = _plot_average_degradation(
        profiles=profile_entries,
        controllers=controllers,
        out_path=summary_dir / "01_average_degradation_vs_nominal.png",
    )
    if degradation_fig is not None:
        summary_figures.append(degradation_fig)
    slip_fig = _plot_profile_matrix(
        profiles=profile_entries,
        tasks=tasks,
        controllers=controllers,
        value_key="slip_ratio_peak",
        title="Trojnacki robustness: peak slip ratios across profiles",
        colorbar_label="peak slip ratio",
        out_path=summary_dir / "02_peak_slip_matrix.png",
        formatter=".3f",
    )
    if slip_fig is not None:
        summary_figures.append(slip_fig)
    identification_fig = _plot_adaptive_identification_under_mismatch(
        identification_profiles=identification_profile_entries,
        out_path=summary_dir / "03_adaptive_identification_under_mismatch.png",
    )
    if identification_fig is not None:
        summary_figures.append(identification_fig)

    key_takeaways = _compute_key_takeaways(
        profiles=profile_entries,
        identification_profiles=identification_profile_entries,
    )

    manifest = {
        "analysis_scope": "Trojnacki robustness report",
        "out_root": str(out_path),
        "controller_reports_root": str(controller_reports_path),
        "generated_artifacts_root": str(generated_dir),
        "dt": float(dt),
        "gains_file": str(gains_file),
        "duration_override": duration_override,
        "controllers": list(controllers),
        "tasks": json_ready_trojnacki([asdict(task) for task in tasks]),
        "profiles": json_ready_trojnacki(
            [
                {
                    **asdict(profile),
                    "change_summary": _profile_change_summary(profile),
                }
                for profile in profiles
            ]
        ),
        "nominal_cases": json_ready_trojnacki(nominal_cases),
        "profile_cases": json_ready_trojnacki(profile_entries),
        "adaptive_identification_profiles": json_ready_trojnacki(identification_profile_entries),
        "summary_figures": summary_figures,
        "key_takeaways": key_takeaways,
    }

    report_json = out_path / "trojnacki_robustness_report.json"
    report_md = out_path / "trojnacki_robustness_report.md"
    report_json.write_text(
        json.dumps(json_ready_trojnacki(manifest), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_md.write_text(
        _markdown_for_report(
            dt=dt,
            profiles=[
                {
                    "title": profile.title,
                    "note": profile.note,
                    "change_summary": _profile_change_summary(profile),
                }
                for profile in profiles
            ],
            tasks=tasks,
            nominal_cases=nominal_cases,
            mismatch_profiles=[profile for profile in profile_entries if str(profile["key"]) != "nominal"],
            identification_profiles=identification_profile_entries,
            summary_figures=summary_figures,
            key_takeaways=key_takeaways,
        ),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Trojnacki robustness report under plant mismatch.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/controllers/trojnacki/robustness_report",
    )
    parser.add_argument(
        "--controller-reports-root",
        default="ros2_ws/analysis_out/controllers/trojnacki",
    )
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default=default_trojnacki_gains_file())
    parser.add_argument("--duration-override", type=float, default=None)
    parser.add_argument("--controller-keys", default="")
    parser.add_argument("--task-keys", default="")
    parser.add_argument("--profile-keys", default="")
    parser.add_argument("--identification-case-keys", default="")
    args = parser.parse_args()

    manifest = build_report(
        out_root=args.out_root,
        controller_reports_root=args.controller_reports_root,
        dt=args.dt,
        gains_file=args.gains_file,
        controller_keys=_parse_csv_filter(args.controller_keys),
        task_keys=_parse_csv_filter(args.task_keys),
        profile_keys=_parse_csv_filter(args.profile_keys),
        identification_case_keys=_parse_csv_filter(args.identification_case_keys),
        duration_override=args.duration_override,
    )
    print(
        json.dumps(
            {
                "report": str(Path(manifest["out_root"]) / "trojnacki_robustness_report.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
