# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Integrated structural-control bridge report for Caracciolo controllers.

This script ties together closed-loop controller results and the structural
analysis summaries so each family of experiments can be interpreted through the
PC1/PC2 excitation story and the FL validity/conditioning story.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from scout_experiments.caracciolo_report_common import (
    write_simulation_result_artifact,
    controller_display_name,
    default_structural_report_cases,
    family_heading,
    json_ready,
    load_simulation_result_artifact,
    load_caracciolo_structural_summary,
    metric_value,
    nominal_controller_run_dir,
    report_case_dict,
    case_model_kwargs,
    ReportCase,
)
from scout_controllers.gains import default_caracciolo_gains_file
from scout_experiments.closed_loop_simulation_caracciolo import plot_result, run_closed_loop
from scout_model_caracciolo.config import CaraccioloConfig, load_config


def _case_model_kwargs(case: ReportCase, controller_name: str, nominal_config: CaraccioloConfig) -> dict[str, Any]:
    """Resolve the plant-mismatch kwargs associated with one structural case."""
    return case_model_kwargs(case, controller_name, nominal_config)


def _metric_value(summary: dict[str, Any], metric_key: str) -> float:
    """Read one scalar metric from a case summary using common report rules."""
    return metric_value(summary, metric_key)


def _run_case(
    case: ReportCase,
    *,
    controller_name: str,
    nominal_config: CaraccioloConfig,
    gains_file: str,
    dt: float,
    out_root: Path,
    controller_reports_root: Path,
) -> tuple[dict[str, Any], Any]:
    """Reuse or generate one controller/case run for the bridge report."""
    run_dir = out_root / case.key / controller_name
    run_dir.mkdir(parents=True, exist_ok=True)
    external_artifact = nominal_controller_run_dir(
        controller_name,
        reports_root=controller_reports_root,
        case_key=case.key,
    ) / "simulation_result.json"
    if external_artifact.exists():
        result = load_simulation_result_artifact(external_artifact)
    else:
        result = run_closed_loop(
            controller_name=controller_name,
            scenario_file=str(case.scenario_file),
            duration=None,
            dt=dt,
            gains_file=gains_file,
            gains_profile="",
            plant_model="caracciolo",
            model_kwargs=_case_model_kwargs(case, controller_name, nominal_config),
        )
    plot_result(result, controller_name, save_dir=str(run_dir), plant_model="caracciolo")
    write_simulation_result_artifact(result, run_dir)

    summary = dict(result.summary)
    primary_value = _metric_value(summary, case.primary_metric_key)
    entry = {
        "controller": controller_name,
        "controller_label": controller_display_name(controller_name),
        "output_dir": str(run_dir),
        "summary": summary,
        "primary_metric_key": case.primary_metric_key,
        "primary_metric_label": case.primary_metric_label,
        "primary_metric_value": primary_value,
    }
    return entry, result


def _plot_reduced_family_comparison(
    manifest_cases: list[dict[str, Any]],
    *,
    families: tuple[str, str],
    out_path: Path,
    title: str,
) -> str | None:
    selected = [case for case in manifest_cases if case["family"] in families]
    if not selected:
        return None

    fig, axes = plt.subplots(1, len(selected), figsize=(5.5 * len(selected), 4.5), squeeze=False)
    for ax, case in zip(axes.ravel(), selected):
        runs = [run for run in case["runs"] if "feedback_linearization" not in run["controller"]]
        labels = [run["controller_label"] for run in runs]
        values = [float(run["primary_metric_value"]) for run in runs]
        ax.bar(labels, values, color=["#4e79a7", "#f28e2b", "#59a14f", "#e15759"][: len(values)])
        ax.set_title(case["title"])
        ax.set_ylabel(case["primary_metric_label"])
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.name


def _plot_adaptive_parameter_traces(
    case_results: dict[tuple[str, str], Any],
    *,
    poor_case_key: str,
    rich_case_key: str,
    out_path: Path,
) -> str | None:
    poor = case_results[(poor_case_key, "adaptive_backstepping_caracciolo")] if (poor_case_key, "adaptive_backstepping_caracciolo") in case_results else None
    rich = case_results[(rich_case_key, "adaptive_backstepping_caracciolo")] if (rich_case_key, "adaptive_backstepping_caracciolo") in case_results else None
    if poor is None or rich is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex="col", squeeze=False)
    for row_axes, result, title in (
        (axes[0], poor, "PC1 poor excitation"),
        (axes[1], rich, "PC1 rich excitation"),
    ):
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
            mass_ax.axhline(mass_nominal, linestyle=":", color="tab:blue", alpha=0.7, label="mass nominal")
        if np.isfinite(jc_nominal):
            jc_ax.axhline(jc_nominal, linestyle=":", color="tab:orange", alpha=0.7, label="J_c nominal")
        if np.isfinite(mass_true):
            mass_ax.axhline(mass_true, linestyle="--", color="tab:blue", alpha=0.6, label="mass true")
        if np.isfinite(jc_true):
            jc_ax.axhline(jc_true, linestyle="--", color="tab:orange", alpha=0.6, label="J_c true")
        mass_ax.set_title(f"{title}: mass")
        jc_ax.set_title(f"{title}: J_c")
        mass_ax.set_ylabel("mass [kg]")
        jc_ax.set_ylabel("J_c [kg]")
        for ax in (mass_ax, jc_ax):
            ax.grid(True, alpha=0.3)
            ax.legend()
            formatter = ScalarFormatter(useMathText=False)
            formatter.set_scientific(False)
            formatter.set_useOffset(False)
            ax.yaxis.set_major_formatter(formatter)
    axes[-1, 0].set_xlabel("time [s]")
    axes[-1, 1].set_xlabel("time [s]")
    fig.suptitle("Adaptive backstepping: PC1 estimate behavior")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.name


def _plot_fl_structural_diagnostics(
    manifest_cases: list[dict[str, Any]],
    *,
    out_path: Path,
) -> str | None:
    fl_case_order = (
        "F10_fl_posture_low_speed",
        "F20_fl_circle_nominal",
        "F30_fl_track_figure8_governed",
    )
    fl_case_map = {case["key"]: case for case in manifest_cases}
    fl_cases = [fl_case_map[key] for key in fl_case_order if key in fl_case_map]
    if not fl_cases:
        return None

    labels: list[str] = []
    valid: list[float] = []
    fallback: list[float] = []
    condition: list[float] = []
    governor: list[float] = []
    for case in fl_cases:
        run = next((item for item in case["runs"] if item["controller"] == "feedback_linearization_caracciolo"), None)
        if run is None:
            continue
        labels.append(case["title"])
        valid.append(float(run["summary"]["fl_valid_fraction"]))
        fallback.append(float(run["summary"]["fl_fallback_fraction"]))
        condition.append(float(run["summary"]["fl_condition_max"]))
        governor.append(float(run["summary"]["fl_governor_scale_min"]))
    if not labels:
        return None

    x = np.arange(len(labels), dtype=float)
    width = 0.25
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(x - width, valid, width=width, label="valid fraction")
    ax1.bar(x, fallback, width=width, label="fallback fraction")
    ax1.set_ylabel("fraction")
    ax1.set_xticks(x, labels, rotation=15)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x + width, condition, "o-", color="tab:red", label="max condition")
    ax2.plot(x + width, governor, "s--", color="tab:green", label="min governor scale")
    ax2.set_ylabel("condition number")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    ax1.set_title("Feedback linearization: structural validity diagnostics")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.name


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

    fig, axes = plt.subplots(1, len(sections), figsize=(5.2 * len(sections), 4.4), squeeze=False)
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
    return out_path.name


def _markdown_for_report(
    report_path: Path,
    *,
    structural_summary: dict[str, Any],
    case_entries: list[dict[str, Any]],
    summary_figures: list[str],
) -> str:
    del report_path
    accessibility_text = ", ".join(
        f"{point_name}={point_data['final_rank']}"
        for point_name, point_data in structural_summary["accessibility"].items()
    )
    lines: list[str] = [
        "# Caracciolo Milestone 4: Structural-Control Report",
        "",
        "This report connects the official Caracciolo structural block to controller behavior under nominal and perturbed conditions.",
        "",
        "## Structural Bridge",
        "",
        f"- Accessibility closes at all four operating points: {accessibility_text}.",
        f"- `Z` is structurally weakest at rest: nonlinear rank {structural_summary['observability_z']['rest']['nonlinear_rank']}, linearized rank {structural_summary['observability_z']['rest']['linearized_rank']}, linearized condition {structural_summary['observability_z']['rest']['linearized_condition']}.",
        f"- `Y3` stays full-rank even at rest: nonlinear rank {structural_summary['observability_y3']['rest']['nonlinear_rank']}.",
        f"- PC1 excitation candidates: {', '.join(structural_summary['pc1']['excitation_candidates'])}.",
        f"- PC1 identification-success candidates: {', '.join(structural_summary['pc1']['identification_success_candidates'])}.",
        f"- PC1 negative control (`common_mode_multisine`) final error norm: {structural_summary['pc1']['negative_control_final_error']:.3f}.",
        f"- PC2 excitation candidates: {', '.join(structural_summary['pc2']['excitation_candidates'])}.",
        f"- PC2 identification-success candidates: {', '.join(structural_summary['pc2']['identification_success_candidates'])}.",
        f"- PC2 negative control (`common_mode_multisine`) final error norm: {structural_summary['pc2']['negative_control_final_error']:.3f}.",
        "- Families C/E are rover-level proxy tasks only. The identification-success lists above come from the dedicated structural excitation studies with direct reduced-state measurement, not from the closed-loop `figure8` and `track_figure8` controller runs in this report.",
        "",
    ]
    if "zero_dynamics" in structural_summary:
        zero = structural_summary["zero_dynamics"]
        lines.extend(
            [
                f"- Zero dynamics reading: `straight_cruise`, `turn_cruise`, and `near_singularity` keep relative degree defined {zero['straight_cruise']['relative_degree_vector']} / {zero['turn_cruise']['relative_degree_vector']} / {zero['near_singularity']['relative_degree_vector']}, but the formal zero manifold is invalid at every operating point because it falls on the decoupling singularity.",
            ]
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
            f"- Controllability reading: `rest` stays a zero-input equilibrium with verdict `{ctrl['rest']['local_weak_controllability_verdict']}`, while moving operating points are reported as `{ctrl['straight_cruise']['local_weak_controllability_verdict']}` because accessibility and linearized reachability are not upgraded automatically to LWC away from equilibrium."
        )
    if any(key in structural_summary for key in ("zero_dynamics", "observability_gramian", "controllability")):
        lines.append("")

    if summary_figures:
        lines.extend(["## Summary Figures", ""])
        for figure in summary_figures:
            lines.append(f"- [{figure}]({figure})")
        lines.append("")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in case_entries:
        grouped.setdefault(case["family"], []).append(case)

    lines.append("## Families")
    lines.append("")
    for family in ("A_nominal", "B_pc1_poor", "C_pc1_rich", "D_pc2_poor", "E_pc2_rich", "F_fl_structural"):
        cases = grouped[family] if family in grouped else []
        if not cases:
            continue
        lines.append(f"### {family_heading(family)}")
        lines.append("")
        for case in cases:
            lines.append(f"#### {case['title']}")
            lines.append("")
            lines.append(f"- Scenario: `{case['scenario_name']}`")
            lines.append(f"- Structural channel: `{case['structural_channel']}`")
            lines.append(f"- Excitation class: `{case['excitation_class']}`")
            lines.append(f"- Objective: {case['objective']}")
            if case["note"]:
                lines.append(f"- Note: {case['note']}")
            profile = case["parameter_profile"]
            lines.append(
                f"- Plant profile: mass_scale={profile['mass_scale']:.3f}, inertia_scale={profile['inertia_scale']:.3f}, "
                f"terrain_mu={profile['terrain_mu']:.3f}, terrain_f_r={profile['terrain_f_r']:.3f}"
            )
            lines.append("")
            lines.append("| Controller | Primary metric | Key secondary diagnostics |")
            lines.append("| --- | --- | --- |")
            for run in case["runs"]:
                summary = run["summary"]
                extras: list[str] = []
                if "feedback_linearization" in run["controller"]:
                    if "fl_valid_fraction" in summary:
                        extras.append(f"valid={summary['fl_valid_fraction']:.3f}")
                    if "fl_fallback_fraction" in summary:
                        extras.append(f"fallback={summary['fl_fallback_fraction']:.3f}")
                    if "fl_condition_max" in summary:
                        extras.append(f"cond_max={summary['fl_condition_max']:.1f}")
                else:
                    if "torque_rms" in summary:
                        extras.append(f"torque_rms={summary['torque_rms']:.3f}")
                    if "terrain_disturbance_rms" in summary:
                        extras.append(f"terrain_rms={summary['terrain_disturbance_rms']:.3f}")
                    if run["controller"] == "adaptive_backstepping_caracciolo":
                        if "mass_hat_final" in summary:
                            extras.append(f"mass_hat={summary['mass_hat_final']:.3f}")
                        if "jc_hat_final" in summary:
                            extras.append(f"Jc_hat={summary['jc_hat_final']:.3f}")
                        if "terrain_mu_hat_final" in summary:
                            extras.append(f"mu_hat={summary['terrain_mu_hat_final']:.3f}")
                        if "terrain_f_r_hat_final" in summary:
                            extras.append(f"f_r_hat={summary['terrain_f_r_hat_final']:.3f}")
                        if "mass_hat_valid_fraction" in summary:
                            extras.append(f"mass_valid={summary['mass_hat_valid_fraction']:.3f}")
                        if "jc_hat_valid_fraction" in summary:
                            extras.append(f"Jc_valid={summary['jc_hat_valid_fraction']:.3f}")
                metric_text = f"{run['primary_metric_value']:.5f} ({run['primary_metric_label']})"
                lines.append(
                    f"| {run['controller_label']} | {metric_text} | {'; '.join(extras) if extras else '-'} |"
                )
            lines.append("")

    lines.extend(
        [
            "## Reading Guide",
            "",
            "- Families B/C tie the official PC1 structural results to inertial mismatch sensitivity and to adaptive estimate behavior.",
            "- Families D/E tie the official PC2 structural results to terrain-mismatch sensitivity across reduced-model controllers.",
            "- Family A stays as the nominal baseline shared by all controllers.",
            "- Family F isolates the FL story: `Z`, validity fractions, fallback fractions, governor action, and conditioning near delicate regions.",
            "- The intended narrative is: structural analysis -> dedicated excitation certificates -> rover-level proxy tasks -> estimate movement quality and controller behavior.",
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
    cases: list[ReportCase] | None = None,
) -> dict[str, Any]:
    """Generate the integrated Caracciolo structural-control report bundle."""
    out_path = Path(out_root)
    out_path.mkdir(parents=True, exist_ok=True)
    structural_path = Path(structural_root)
    controller_reports_path = Path(controller_reports_root)
    structural_summary = load_caracciolo_structural_summary(structural_path)
    nominal_config = load_config()
    case_defs = default_structural_report_cases() if cases is None else list(cases)

    manifest_cases: list[dict[str, Any]] = []
    case_results: dict[tuple[str, str], Any] = {}
    for case in case_defs:
        case_entry = report_case_dict(case)
        for controller_name in case.controllers:
            run_entry, result = _run_case(
                case,
                controller_name=controller_name,
                nominal_config=nominal_config,
                gains_file=gains_file,
                dt=dt,
                out_root=out_path,
                controller_reports_root=controller_reports_path,
            )
            case_entry["runs"].append(json_ready(run_entry))
            case_results[(case.key, controller_name)] = result
        manifest_cases.append(case_entry)

    summary_figures: list[str] = []
    figure_01 = _plot_reduced_family_comparison(
        manifest_cases,
        families=("B_pc1_poor", "C_pc1_rich"),
        out_path=out_path / "01_pc1_family_comparison.png",
        title="Reduced-model controllers: PC1 mismatch under poor vs rich excitation",
    )
    if figure_01 is not None:
        summary_figures.append(figure_01)
    figure_02 = _plot_reduced_family_comparison(
        manifest_cases,
        families=("D_pc2_poor", "E_pc2_rich"),
        out_path=out_path / "02_pc2_family_comparison.png",
        title="Reduced-model controllers: PC2 mismatch under poor vs rich excitation",
    )
    if figure_02 is not None:
        summary_figures.append(figure_02)
    figure_03 = _plot_adaptive_parameter_traces(
        case_results,
        poor_case_key="B10_pc1_poor_straight",
        rich_case_key="C10_pc1_rich_figure8",
        out_path=out_path / "03_adaptive_pc1_parameter_traces.png",
    )
    if figure_03 is not None:
        summary_figures.append(figure_03)
    figure_04 = _plot_fl_structural_diagnostics(
        manifest_cases,
        out_path=out_path / "04_fl_structural_diagnostics.png",
    )
    if figure_04 is not None:
        summary_figures.append(figure_04)
    figure_05 = _plot_extended_theory_overview(
        structural_summary,
        out_path=out_path / "05_extended_theory_overview.png",
    )
    if figure_05 is not None:
        summary_figures.append(figure_05)

    manifest = {
        "analysis_scope": "Caracciolo milestone-4 structural-control report",
        "out_root": str(out_path),
        "structural_root": str(structural_path),
        "controller_reports_root": str(controller_reports_path),
        "dt": float(dt),
        "gains_file": str(gains_file),
        "structural_summary": json_ready(structural_summary),
        "cases": json_ready(manifest_cases),
        "summary_figures": summary_figures,
    }
    report_json = out_path / "caracciolo_structural_control_report.json"
    report_md = out_path / "caracciolo_structural_control_report.md"
    report_json.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(
        _markdown_for_report(
            report_md,
            structural_summary=structural_summary,
            case_entries=manifest_cases,
            summary_figures=summary_figures,
        ),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Caracciolo milestone-4 structural-control report.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/controllers/caracciolo/structural_control_report",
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
    args = parser.parse_args()

    manifest = build_report(
        out_root=args.out_root,
        structural_root=args.structural_root,
        controller_reports_root=args.controller_reports_root,
        dt=args.dt,
        gains_file=args.gains_file,
    )
    print(json.dumps({"report": str(Path(manifest["out_root"]) / "caracciolo_structural_control_report.json")}, indent=2))


if __name__ == "__main__":
    main()
