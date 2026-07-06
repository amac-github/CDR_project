# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Real-rover identification-focused Caracciolo experiment report.

This report repeats the rover-level PC1/PC2 adaptive identification study with
the realism wrapper enabled so the identification trends can be read under
delay, lag, saturation, and noisy sensing.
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

from scout_controllers.gains import default_caracciolo_gains_file
from scout_experiments.caracciolo_real_rover_profiles import (
    default_real_rover_profiles,
    real_rover_model_kwargs,
    real_rover_parameter_profile,
)
from scout_experiments.caracciolo_report_common import (
    controller_display_name,
    json_ready,
    load_caracciolo_structural_summary,
    scenario_config_dir,
    write_simulation_result_artifact,
)
from scout_experiments.closed_loop_simulation_caracciolo import plot_result, run_closed_loop
from scout_model_caracciolo.config import CaraccioloConfig, load_config


IDENTIFICATION_CONTROLLERS = (
    "adaptive_backstepping_caracciolo_tracking",
    "adaptive_backstepping_caracciolo_identification",
)


@dataclass(frozen=True)
class ReportCase:
    """One realistic rover-level identification scenario used in the report."""

    key: str
    title: str
    scenario_file: Path
    structural_channel: str
    excitation_profile: str
    real_rover_profile_key: str
    objective: str
    note: str = ""


def _default_cases() -> list[ReportCase]:
    config_dir = scenario_config_dir()
    return [
        ReportCase(
            key="10_pc1_differential_mode_multisine",
            title="PC1 differential-mode multisine",
            scenario_file=config_dir / "id_pc1_differential_mode_multisine.yaml",
            structural_channel="PC1",
            excitation_profile="differential_mode_multisine",
            real_rover_profile_key="real_rover_mass_inertia",
            objective="PC1 identification excitation on the realistic rover wrapper with inertial mismatch, delay, lag, and noisy state feedback.",
            note="This is the real-rover counterpart of the clean PC1 differential-mode identification case.",
        ),
        ReportCase(
            key="20_pc1_combined_multisine",
            title="PC1 combined multisine",
            scenario_file=config_dir / "id_pc1_combined_multisine.yaml",
            structural_channel="PC1",
            excitation_profile="combined_multisine",
            real_rover_profile_key="real_rover_mass_inertia",
            objective="Mixed common/differential PC1 excitation on the realistic rover wrapper with inertial mismatch.",
            note="Useful to assess whether identification survives a less ideal but still PC1-rich excitation.",
        ),
        ReportCase(
            key="30_pc2_chirp_sumdiff",
            title="PC2 chirp sum/diff",
            scenario_file=config_dir / "id_pc2_chirp_sumdiff.yaml",
            structural_channel="PC2",
            excitation_profile="chirp_sumdiff",
            real_rover_profile_key="real_rover_terrain",
            objective="PC2 identification excitation on the realistic rover wrapper with terrain mismatch, delay, lag, and noisy state feedback.",
            note="This is the real-rover counterpart of the clean PC2 chirp sum/difference identification case.",
        ),
        ReportCase(
            key="40_pc2_combined_multisine",
            title="PC2 combined multisine",
            scenario_file=config_dir / "id_pc2_combined_multisine.yaml",
            structural_channel="PC2",
            excitation_profile="combined_multisine",
            real_rover_profile_key="real_rover_terrain",
            objective="Mixed broadband PC2 excitation on the realistic rover wrapper with terrain mismatch.",
            note="Useful to assess whether practical realism preserves the trend seen in the clean PC2 identification block.",
        ),
    ]


def _channel_error_keys(structural_channel: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    channel = str(structural_channel).strip().upper()
    if channel == "PC1":
        return (
            ("mass_hat_true_abs_error_final", "jc_hat_true_abs_error_final"),
            ("mass_hat_nominal_abs_error_final", "jc_hat_nominal_abs_error_final"),
        )
    if channel == "PC2":
        return (
            ("terrain_mu_hat_true_abs_error_final", "terrain_f_r_hat_true_abs_error_final"),
            ("terrain_mu_hat_nominal_abs_error_final", "terrain_f_r_hat_nominal_abs_error_final"),
        )
    raise ValueError(f"Unsupported identification structural channel: {structural_channel!r}")


def _error_norm_from_summary(summary: dict[str, Any], keys: tuple[str, ...]) -> float:
    values: list[float] = []
    for key in keys:
        if key not in summary:
            return float("nan")
        values.append(float(summary[key]))
    return float(np.linalg.norm(np.asarray(values, dtype=float)))


def _excitation_metrics(regressor: np.ndarray, dt: float) -> dict[str, float]:
    reg = np.asarray(regressor, dtype=float)
    if reg.size == 0:
        return {
            "excitation_sigma_min": float("nan"),
            "excitation_sigma_max": float("nan"),
            "excitation_condition_number": float("nan"),
            "excitation_trace": float("nan"),
        }
    if reg.ndim == 3:
        gramian = np.einsum("twi,twj->ij", reg, reg) * float(dt)
    elif reg.ndim == 2:
        gramian = reg.T @ reg * float(dt)
    else:
        return {
            "excitation_sigma_min": float("nan"),
            "excitation_sigma_max": float("nan"),
            "excitation_condition_number": float("nan"),
            "excitation_trace": float("nan"),
        }
    singular = np.linalg.svd(gramian, compute_uv=False)
    sigma_max = float(singular[0])
    sigma_min = float(singular[-1])
    cond = float("nan")
    if sigma_max > 1.0e-12:
        cond = float("inf") if sigma_min <= 1.0e-12 else float(sigma_max / sigma_min)
    return {
        "excitation_sigma_min": sigma_min,
        "excitation_sigma_max": sigma_max,
        "excitation_condition_number": cond,
        "excitation_trace": float(np.trace(gramian)),
    }


def _adaptation_gate_metrics(diagnostics: dict[str, np.ndarray]) -> dict[str, float]:
    if "adaptation_gate_scale" not in diagnostics:
        return {
            "adaptation_gate_scale_mean": float("nan"),
            "adaptation_gate_scale_min": float("nan"),
            "adaptation_gate_zero_fraction": float("nan"),
        }
    gate = np.asarray(diagnostics["adaptation_gate_scale"], dtype=float)
    if gate.ndim == 2:
        gate_values = gate[:, 0]
    else:
        gate_values = gate.reshape(-1)
    return {
        "adaptation_gate_scale_mean": float(np.mean(gate_values)),
        "adaptation_gate_scale_min": float(np.min(gate_values)),
        "adaptation_gate_zero_fraction": float(np.mean(np.isclose(gate_values, 0.0))),
    }


def _realism_metrics(summary: dict[str, Any]) -> dict[str, float]:
    keys = (
        "real_rover_measurement_error_rms",
        "real_rover_command_gap_norm_rms",
        "real_rover_actuator_lag_rms",
        "real_rover_command_saturation_fraction",
        "real_rover_command_delay_steps",
        "real_rover_sensor_delay_steps",
    )
    return {key: float(summary[key]) for key in keys if key in summary}


def _run_case(
    case: ReportCase,
    *,
    controller_name: str,
    nominal_config: CaraccioloConfig,
    dt: float,
    gains_file: str,
    out_root: Path,
) -> tuple[dict[str, Any], Any]:
    run_dir = out_root / case.key / controller_name
    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_closed_loop(
        controller_name=controller_name,
        scenario_file=str(case.scenario_file),
        duration=None,
        dt=dt,
        gains_file=gains_file,
        gains_profile="",
        plant_model="caracciolo_real_rover",
        model_kwargs=real_rover_model_kwargs(case.real_rover_profile_key, nominal_config),
    )
    plot_result(result, controller_name, save_dir=str(run_dir), plant_model="caracciolo_real_rover")
    write_simulation_result_artifact(result, run_dir)

    summary = dict(result.summary)
    true_keys, nominal_keys = _channel_error_keys(case.structural_channel)
    excitation = _excitation_metrics(
        np.asarray(result.diagnostics["adaptation_regressor"], dtype=float),
        dt=float(result.time[1] - result.time[0]) if len(result.time) > 1 else 0.0,
    )
    gate_metrics = _adaptation_gate_metrics(result.diagnostics)
    run_entry = {
        "controller": controller_name,
        "controller_label": controller_display_name(controller_name),
        "output_dir": str(run_dir),
        "summary": summary,
        "realism_metrics": _realism_metrics(summary),
        "relevant_true_error_keys": list(true_keys),
        "relevant_nominal_error_keys": list(nominal_keys),
        "true_parameter_error_norm_final": _error_norm_from_summary(summary, true_keys),
        "nominal_parameter_error_norm_final": _error_norm_from_summary(summary, nominal_keys),
        "excitation_metrics": excitation,
        "gate_metrics": gate_metrics,
    }
    return run_entry, result


def _plot_error_norm_bars(
    case_entries: list[dict[str, Any]],
    out_path: Path,
    *,
    value_key: str,
    title: str,
    ylabel: str,
) -> str | None:
    if not case_entries:
        return None
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(case_entries), dtype=float)
    width = 0.34
    for idx, controller_name in enumerate(IDENTIFICATION_CONTROLLERS):
        values = []
        for case in case_entries:
            run = next(item for item in case["runs"] if item["controller"] == controller_name)
            values.append(float(run[value_key]))
        offset = (-0.5 + idx) * width
        ax.bar(
            x + offset,
            values,
            width=width,
            label=controller_display_name(controller_name),
        )
    ax.set_xticks(x, [case["title"] for case in case_entries], rotation=15)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.name


def _plot_tracking_vs_effective_shift(case_entries: list[dict[str, Any]], out_path: Path) -> str | None:
    if not case_entries:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    markers = {"PC1": "o", "PC2": "s"}
    colors = {
        "adaptive_backstepping_caracciolo_tracking": "tab:blue",
        "adaptive_backstepping_caracciolo_identification": "tab:orange",
    }
    for case in case_entries:
        for run in case["runs"]:
            ax.scatter(
                float(run["summary"]["pose_rms"]),
                float(run["nominal_parameter_error_norm_final"]),
                marker=markers.get(case["structural_channel"], "o"),
                color=colors.get(run["controller"], "tab:gray"),
                s=70,
                alpha=0.85,
            )
            ax.annotate(
                str(case["key"]).split("_", maxsplit=1)[0],
                (
                    float(run["summary"]["pose_rms"]),
                    float(run["nominal_parameter_error_norm_final"]),
                ),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=8,
            )
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color="tab:blue", label=controller_display_name(IDENTIFICATION_CONTROLLERS[0])),
        plt.Line2D([0], [0], marker="o", linestyle="", color="tab:orange", label=controller_display_name(IDENTIFICATION_CONTROLLERS[1])),
        plt.Line2D([0], [0], marker="o", linestyle="", color="black", label="PC1 case"),
        plt.Line2D([0], [0], marker="s", linestyle="", color="black", label="PC2 case"),
    ]
    ax.legend(handles=handles, loc="best")
    ax.set_xlabel("pose RMS [m]")
    ax.set_ylabel("final distance from nominal parameter vector")
    ax.set_title("Tracking vs effective-parameter shift under realism")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.name


def _best_controller_for_case(case_entry: dict[str, Any]) -> tuple[str, float]:
    runs = sorted(
        case_entry["runs"],
        key=lambda item: float(item["true_parameter_error_norm_final"]),
    )
    best = runs[0]
    return str(best["controller_label"]), float(best["true_parameter_error_norm_final"])


def _markdown_for_report(
    *,
    case_entries: list[dict[str, Any]],
    summary_figures: list[str],
    structural_summary: dict[str, Any] | None,
) -> str:
    lines = [
        "# Caracciolo Real-Rover Identification Robustness Report",
        "",
        "This report replays the PC1/PC2 excitation-rich identification scenarios on the realistic Caracciolo rover wrapper with delay, lag, noise, and saturation.",
        "",
        "Interpretation rule: on the realistic plant, convergence toward the true reduced parameters is informative but not mandatory; the main question is whether the identification-oriented branch still moves the estimates meaningfully away from the nominal model under practical nonidealities.",
        "",
        "## Structural Anchor",
        "",
    ]
    if structural_summary is None:
        lines.extend(
            [
                "- Structural summary not found on disk while generating this report.",
                "- The selected rover-level cases still correspond to the official excitation families encoded in the scenario names.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"- PC1 identification-success candidates from the structural block: {', '.join(structural_summary['pc1']['identification_success_candidates'])}.",
                f"- PC2 identification-success candidates from the structural block: {', '.join(structural_summary['pc2']['identification_success_candidates'])}.",
                "- The four cases below are those same excitation families, but now exercised on the realistic rover wrapper rather than on the clean reduced plant.",
                "",
            ]
        )

    lines.extend(
        [
            "## Cases",
            "",
        ]
    )
    for case in case_entries:
        lines.extend(
            [
                f"### {case['key']} - {case['title']}",
                "",
                f"- Structural channel: {case['structural_channel']}",
                f"- Excitation profile: {case['excitation_profile']}",
                f"- Real-rover profile: {case['real_rover_profile_key']}",
                f"- Objective: {case['objective']}",
                f"- Note: {case['note']}",
            ]
        )
        best_label, best_norm = _best_controller_for_case(case)
        lines.append(f"- Best final true-parameter error norm: {best_label} ({best_norm:.4g})")
        for run in case["runs"]:
            summary = run["summary"]
            gate = run["gate_metrics"]
            realism = run["realism_metrics"]
            realism_parts = []
            if "real_rover_measurement_error_rms" in realism:
                realism_parts.append(f"meas_rms={realism['real_rover_measurement_error_rms']:.4g}")
            if "real_rover_command_gap_norm_rms" in realism:
                realism_parts.append(f"cmd_gap={realism['real_rover_command_gap_norm_rms']:.4g}")
            if "real_rover_command_saturation_fraction" in realism:
                realism_parts.append(f"sat_frac={realism['real_rover_command_saturation_fraction']:.4g}")
            realism_text = ", ".join(realism_parts) if realism_parts else "no realism metrics"
            lines.append(
                "- "
                f"{run['controller_label']}: pose_rms={float(summary['pose_rms']):.4g}, "
                f"true_error_norm={float(run['true_parameter_error_norm_final']):.4g}, "
                f"nominal_error_norm={float(run['nominal_parameter_error_norm_final']):.4g}, "
                f"gate_mean={float(gate['adaptation_gate_scale_mean']):.4g}, "
                f"{realism_text}"
            )
        lines.append("")

    if summary_figures:
        lines.extend(
            [
                "## Summary Figures",
                "",
            ]
        )
        for figure_name in summary_figures:
            lines.append(f"- `{figure_name}`")
        lines.append("")

    return "\n".join(lines)


def build_report(
    *,
    dt: float,
    out_root: Path,
    gains_file: str,
    structural_root: Path,
    case_keys: set[str] | None = None,
) -> dict[str, Any]:
    nominal_config = load_config()
    profiles = default_real_rover_profiles()
    selected_cases = [
        case
        for case in _default_cases()
        if case_keys is None or case.key in case_keys
    ]
    if not selected_cases:
        raise ValueError("No real-rover identification report cases selected")

    out_root.mkdir(parents=True, exist_ok=True)
    structural_summary = None
    try:
        structural_summary = load_caracciolo_structural_summary(structural_root)
    except FileNotFoundError:
        structural_summary = None

    manifest_cases: list[dict[str, Any]] = []
    for case in selected_cases:
        profile = profiles[case.real_rover_profile_key]
        case_entry = {
            "key": case.key,
            "title": case.title,
            "scenario_name": case.scenario_file.stem,
            "scenario_file": str(case.scenario_file),
            "structural_channel": case.structural_channel,
            "excitation_profile": case.excitation_profile,
            "real_rover_profile_key": case.real_rover_profile_key,
            "real_rover_profile_title": profile.title,
            "objective": case.objective,
            "parameter_profile": json_ready(asdict(real_rover_parameter_profile(case.real_rover_profile_key))),
            "realism_profile": json_ready(asdict(profile)),
            "note": case.note,
            "runs": [],
        }
        for controller_name in IDENTIFICATION_CONTROLLERS:
            run_entry, _result = _run_case(
                case,
                controller_name=controller_name,
                nominal_config=nominal_config,
                dt=dt,
                gains_file=gains_file,
                out_root=out_root,
            )
            case_entry["runs"].append(run_entry)
        manifest_cases.append(case_entry)

    summary_figures: list[str] = []
    true_error_figure = _plot_error_norm_bars(
        manifest_cases,
        out_root / "01_true_parameter_error_norms.png",
        value_key="true_parameter_error_norm_final",
        title="Real-rover identification cases: final distance to true reduced parameters",
        ylabel="final true-parameter error norm",
    )
    if true_error_figure is not None:
        summary_figures.append(true_error_figure)
    nominal_error_figure = _plot_error_norm_bars(
        manifest_cases,
        out_root / "02_nominal_parameter_error_norms.png",
        value_key="nominal_parameter_error_norm_final",
        title="Real-rover identification cases: final distance from nominal parameter vector",
        ylabel="final nominal-parameter error norm",
    )
    if nominal_error_figure is not None:
        summary_figures.append(nominal_error_figure)
    tradeoff_figure = _plot_tracking_vs_effective_shift(
        manifest_cases,
        out_root / "03_tracking_vs_effective_shift_tradeoff.png",
    )
    if tradeoff_figure is not None:
        summary_figures.append(tradeoff_figure)

    markdown = _markdown_for_report(
        case_entries=manifest_cases,
        summary_figures=summary_figures,
        structural_summary=structural_summary,
    )
    report_md = out_root / "caracciolo_real_rover_identification_report.md"
    report_md.write_text(markdown, encoding="utf-8")

    manifest = {
        "report_name": "caracciolo_real_rover_identification_report",
        "out_root": str(out_root),
        "dt": float(dt),
        "controllers": list(IDENTIFICATION_CONTROLLERS),
        "structural_root": str(structural_root),
        "summary_figures": summary_figures,
        "structural_summary": json_ready(structural_summary) if structural_summary is not None else None,
        "cases": json_ready(manifest_cases),
    }
    report_json = out_root / "caracciolo_real_rover_identification_report.json"
    report_json.write_text(json.dumps(json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Caracciolo real-rover identification robustness report")
    parser.add_argument("--dt", type=float, default=0.005, help="Simulation time step [s]")
    parser.add_argument("--out-root", type=Path, required=True, help="Output directory for the report")
    parser.add_argument(
        "--gains-file",
        type=str,
        default=default_caracciolo_gains_file(),
        help="YAML file with Caracciolo controller gains",
    )
    parser.add_argument(
        "--structural-root",
        type=Path,
        default=Path("ros2_ws/analysis_out/structural/Caracciolo"),
        help="Root directory of the structural Caracciolo analysis outputs",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional subset of case keys to run",
    )
    args = parser.parse_args()

    manifest = build_report(
        dt=args.dt,
        out_root=args.out_root,
        gains_file=args.gains_file,
        structural_root=args.structural_root,
        case_keys=None if args.cases is None else set(args.cases),
    )
    print(json.dumps({"report": str(Path(manifest["out_root"]) / "caracciolo_real_rover_identification_report.json")}, indent=2))


if __name__ == "__main__":
    main()
