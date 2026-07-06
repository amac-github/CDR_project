# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Finite-horizon observability-Gramian report for Caracciolo experiments.

The report compares trajectory-level Gramian metrics against the existing local
nonlinear and linearized observability analyses.  Its purpose is to connect
task-level closed-loop motion with how much output information is accumulated
along the trajectory, especially for the FL look-ahead output ``Z``.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from scout_controllers.gains import default_caracciolo_gains_file
from scout_experiments.caracciolo_report_common import (
    json_ready,
    load_simulation_result_artifact,
    nominal_controller_run_dir,
    scenario_config_dir,
)
from scout_experiments.closed_loop_simulation_caracciolo import run_closed_loop
from scout_experiments.simulation_engine_caracciolo import SimulationResult
from scout_structural_analysis.observability_caracciolo import (
    linearized_observability_caracciolo,
    local_observability_codistribution_caracciolo,
)
from scout_structural_analysis.observability_gramian_caracciolo import (
    trajectory_observability_gramian_caracciolo,
)
from scout_model_caracciolo.plant import CaraccioloPlant


OUTPUTS = ("Y1", "Y2", "Y3", "Z")


@dataclass(frozen=True)
class GramianCase:
    """One nominal task used for the Gramian comparison study."""

    key: str
    title: str
    scenario_file: Path
    note: str = ""


def _default_cases() -> list[GramianCase]:
    """Return the canonical nominal tasks used by the Gramian report."""
    config_dir = scenario_config_dir()
    return [
        GramianCase("10_posture", "Posture", config_dir / "posture.yaml"),
        GramianCase("20_straight", "Straight", config_dir / "straight_accel_decel.yaml"),
        GramianCase("40_circle", "Circle", config_dir / "circle.yaml"),
        GramianCase("50_figure8", "Figure 8", config_dir / "figure8.yaml"),
        GramianCase("65_track_figure8", "Track Figure 8", config_dir / "track_figure8.yaml"),
    ]


def _load_or_run_case(
    case: GramianCase,
    *,
    controller_reports_root: Path | None,
    gains_file: str,
    dt: float,
) -> SimulationResult:
    """Reuse an existing FL simulation artifact or generate it on demand."""
    if controller_reports_root is not None:
        artifact = nominal_controller_run_dir(
            "feedback_linearization_caracciolo",
            reports_root=controller_reports_root,
            case_key=case.key,
        ) / "simulation_result.json"
        if artifact.exists():
            return load_simulation_result_artifact(artifact)
    return run_closed_loop(
        controller_name="feedback_linearization_caracciolo",
        scenario_file=str(case.scenario_file),
        duration=None,
        dt=dt,
        gains_file=gains_file,
        gains_profile="",
        plant_model="caracciolo",
        model_kwargs={},
    )


def _heatmap(
    values: np.ndarray,
    *,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    out_path: Path,
    log_scale: bool = False,
) -> str:
    """Render a labeled matrix figure for Gramian ranks or eigenvalue scales."""
    arr = np.asarray(values, dtype=float)
    plot_arr = arr.copy()
    if log_scale:
        plot_arr = np.log10(np.maximum(plot_arr, 1.0e-12))
    fig, ax = plt.subplots(figsize=(2.0 + 1.4 * arr.shape[1], 2.4 + 0.6 * arr.shape[0]))
    im = ax.imshow(plot_arr, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(arr.shape[1]))
    ax.set_xticklabels(col_labels, rotation=20)
    ax.set_yticks(np.arange(arr.shape[0]))
    ax.set_yticklabels(row_labels)
    ax.set_title(title)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:.2e}" if log_scale else f"{arr[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parents[1]))


def _markdown(cases: list[dict[str, Any]], figures: list[str]) -> str:
    """Render the Markdown summary accompanying the Gramian figures."""
    lines = [
        "# Caracciolo Observability Gramian Report",
        "",
        "This report compares finite-horizon observability Gramians along nominal Caracciolo trajectories against the existing local codistribution and linearized observability readings.",
        "",
    ]
    if figures:
        lines.extend(["## Figures", ""])
        for figure in figures:
            lines.append(f"- [{figure}]({figure})")
        lines.append("")
    lines.extend(["## Cases", ""])
    for case in cases:
        lines.append(f"### {case['title']}")
        lines.append("")
        lines.append(f"- Scenario: `{case['scenario_file']}`")
        lines.append("| Output | Gramian rank | lambda_min | cond | initial nonlinear rank | initial linearized rank |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for output_key in OUTPUTS:
            entry = case["outputs"][output_key]
            lines.append(
                f"| {output_key} | {entry['gramian_rank']} | {entry['gramian_lambda_min']:.6f} | {entry['gramian_condition']:.6f} | {entry['initial_nonlinear_rank']} | {entry['initial_linearized_rank']} |"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_report(
    *,
    out_root: str,
    controller_reports_root: str | None = None,
    gains_file: str | None = None,
    dt: float = 0.005,
    case_keys: set[str] | None = None,
    case_results: dict[str, SimulationResult] | None = None,
) -> dict[str, Any]:
    """Generate the Caracciolo observability-Gramian report bundle."""
    out_path = Path(out_root)
    summary_dir = out_path / "summary"
    out_path.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    reports_root = None if controller_reports_root is None else Path(controller_reports_root)
    gains_path = gains_file or default_caracciolo_gains_file()
    selected_cases = [case for case in _default_cases() if case_keys is None or case.key in case_keys]
    if not selected_cases:
        raise ValueError("No Caracciolo observability-Gramian cases selected")

    model = CaraccioloPlant()
    case_payloads: list[dict[str, Any]] = []
    for case in selected_cases:
        result = case_results[case.key] if case_results is not None and case.key in case_results else _load_or_run_case(
            case,
            controller_reports_root=reports_root,
            gains_file=gains_path,
            dt=dt,
        )
        control = result.control.get("virtual_input")
        outputs: dict[str, Any] = {}
        for output_key in OUTPUTS:
            gramian = trajectory_observability_gramian_caracciolo(
                model,
                result.state,
                result.time,
                output_set=output_key,
                control_history=control,
            )
            initial_state = np.asarray(result.state[0], dtype=float)
            nonlinear = local_observability_codistribution_caracciolo(model, initial_state, output_set=output_key, max_depth=2)
            linearized = linearized_observability_caracciolo(model, initial_state, output_set=output_key)
            outputs[output_key] = {
                "gramian_rank": int(gramian["rank"]),
                "gramian_lambda_min": float(gramian["lambda_min"]),
                "gramian_condition": float(gramian["metrics"]["condition_number"]),
                "gramian_trace": float(gramian["trace"]),
                "initial_nonlinear_rank": int(nonlinear["rank"]),
                "initial_linearized_rank": int(linearized["rank"]),
            }
        case_payloads.append(
            {
                "key": case.key,
                "title": case.title,
                "scenario_file": str(case.scenario_file),
                "outputs": outputs,
            }
        )

    lambda_grid = np.array([[case["outputs"][output]["gramian_lambda_min"] for case in case_payloads] for output in OUTPUTS], dtype=float)
    rank_grid = np.array([[case["outputs"][output]["gramian_rank"] for case in case_payloads] for output in OUTPUTS], dtype=float)
    figures = [
        _heatmap(
            lambda_grid,
            row_labels=list(OUTPUTS),
            col_labels=[case["title"] for case in case_payloads],
            title="Observability Gramian lambda_min across tasks",
            out_path=summary_dir / "00_lambda_min_matrix.png",
            log_scale=True,
        ),
        _heatmap(
            rank_grid,
            row_labels=list(OUTPUTS),
            col_labels=[case["title"] for case in case_payloads],
            title="Observability Gramian rank across tasks",
            out_path=summary_dir / "01_rank_matrix.png",
            log_scale=False,
        ),
    ]

    manifest = {
        "analysis_scope": "Caracciolo observability Gramian report",
        "out_root": str(out_path),
        "cases": json_ready(case_payloads),
        "summary_figures": figures,
    }
    report_json = out_path / "caracciolo_observability_gramian_report.json"
    report_md = out_path / "caracciolo_observability_gramian_report.md"
    report_json.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(_markdown(case_payloads, figures), encoding="utf-8")
    return manifest


def _parse_csv_filter(raw: str) -> set[str] | None:
    """Parse an optional comma-separated case filter from the CLI."""
    if raw.strip() == "":
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def main() -> None:
    """CLI entry point for the observability-Gramian report generator."""
    parser = argparse.ArgumentParser(description="Generate the Caracciolo observability-Gramian report.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/structural/caracciolo/observability_gramian_report",
        help="Output directory for the report.",
    )
    parser.add_argument(
        "--controller-reports-root",
        default="analysis_out/controllers/caracciolo",
        help="Root directory containing nominal controller report artifacts.",
    )
    parser.add_argument("--gains-file", default=default_caracciolo_gains_file())
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--case-keys", default="", help="Optional comma-separated subset of case keys.")
    args = parser.parse_args()
    manifest = build_report(
        out_root=args.out_root,
        controller_reports_root=args.controller_reports_root,
        gains_file=args.gains_file,
        dt=args.dt,
        case_keys=_parse_csv_filter(args.case_keys),
    )
    print(json.dumps({"report": str(Path(manifest["out_root"]) / "caracciolo_observability_gramian_report.json")}, indent=2))


if __name__ == "__main__":
    main()
