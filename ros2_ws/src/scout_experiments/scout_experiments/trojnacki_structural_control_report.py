# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Integrated structural-control bridge report for Trojnacki controllers.

This script connects full-order Trojnacki closed-loop behavior with the reduced
wheel-drive structural-analysis block that underpins the adaptive electrical
identification story.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from typing import TypeVar

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

from scout_controllers.gains_trojnacki import default_trojnacki_gains_file
from scout_experiments.closed_loop_report_trojnacki import build_report_trojnacki
from scout_experiments.report_common_trojnacki import (
    CONTROLLER_LABELS_TROJNACKI,
    CONTROLLER_REPORT_DIRS_TROJNACKI,
    controller_display_name_trojnacki,
    json_ready_trojnacki,
    load_json_trojnacki,
    load_trojnacki_structural_summary,
    nominal_controller_report_dir_trojnacki,
)


@dataclass(frozen=True)
class NominalTaskTrojnacki:
    """One nominal rover-level task used in the structural bridge report."""

    key: str
    title: str
    primary_metric_key: str
    primary_metric_label: str
    note: str = ""


@dataclass(frozen=True)
class IdentificationBridgeCaseTrojnacki:
    """One identification case used to bridge control and structural results."""

    key: str
    title: str
    parameter_key: str
    parameter_label: str
    parameter_error_key: str
    structural_window: str
    bridge_role: str
    note: str = ""


T = TypeVar("T")

CONTROLLER_COLOR_MAP = {
    "joint_pd_trojnacki": "#4e79a7",
    "computed_torque_trojnacki": "#f28e2b",
    "backstepping_trojnacki": "#59a14f",
    "adaptive_backstepping_trojnacki": "#e15759",
}

STRUCTURAL_WINDOW_ORDER = (
    "rest",
    "current_rich",
    "speed_rich",
    "mixed_excitation",
)

OBSERVABILITY_OUTPUT_ORDER = ("I", "W", "Z")


def _default_nominal_tasks() -> list[NominalTaskTrojnacki]:
    return [
        NominalTaskTrojnacki(
            key="10_posture",
            title="Posture control",
            primary_metric_key="posture_final_position_error",
            primary_metric_label="final position error [m]",
            note="Terminal regulation on the full Trojnacki plant.",
        ),
        NominalTaskTrojnacki(
            key="20_straight",
            title="Trajectory control - straight accel/decel",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="Reference poor-excitation rover motion: it is dynamically clean, but not rich for adaptive electrical identification.",
        ),
        NominalTaskTrojnacki(
            key="40_circle",
            title="Trajectory control - circle",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="Curved tracking on the full plant.",
        ),
        NominalTaskTrojnacki(
            key="50_figure8",
            title="Trajectory control - figure 8",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="Main trajectory stress case with curvature sign changes.",
        ),
        NominalTaskTrojnacki(
            key="60_track_circle",
            title="Path following - circle",
            primary_metric_key="path_radial_rms",
            primary_metric_label="path radial RMS [m]",
            note="Geometric path-following metric.",
        ),
        NominalTaskTrojnacki(
            key="65_track_figure8",
            title="Path following - figure 8",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
            note="Main path-following stress case on the full plant.",
        ),
    ]


def _default_identification_bridge_cases() -> list[IdentificationBridgeCaseTrojnacki]:
    return [
        IdentificationBridgeCaseTrojnacki(
            key="10_pc1_common_reversal",
            title="PC1 wheel-bench common reversal",
            parameter_key="r_d",
            parameter_label="R_d",
            parameter_error_key="r_d_hat_true_rel_error_final",
            structural_window="current_rich",
            bridge_role="R_d-favored current-biased proxy",
            note="Stage-1 wheel-bench proxy of the structural current-rich direction; it biases the adaptive law toward R_d without removing the speed channel entirely.",
        ),
        IdentificationBridgeCaseTrojnacki(
            key="20_pc1_differential_reversal",
            title="PC1 wheel-bench differential reversal",
            parameter_key="r_d",
            parameter_label="R_d",
            parameter_error_key="r_d_hat_true_rel_error_final",
            structural_window="current_rich",
            bridge_role="R_d-favored current-biased proxy",
            note="Stage-1 cross-check under left/right antisymmetry; it remains R_d-favored but still keeps a weak speed-side contribution.",
        ),
        IdentificationBridgeCaseTrojnacki(
            key="30_pc2_highspeed_multisine",
            title="PC2 wheel-bench high-speed multisine",
            parameter_key="k_e_n_d",
            parameter_label="k_e*n_d",
            parameter_error_key="k_e_n_d_hat_true_rel_error_final",
            structural_window="speed_rich",
            bridge_role="k_e*n_d-favored speed-biased proxy",
            note="Stage-2 wheel-bench proxy of the structural speed-rich direction with the staged R_d seed carried in from PC1.",
        ),
        IdentificationBridgeCaseTrojnacki(
            key="40_pc2_highspeed_broadband",
            title="PC2 wheel-bench high-speed broadband",
            parameter_key="k_e_n_d",
            parameter_label="k_e*n_d",
            parameter_error_key="k_e_n_d_hat_true_rel_error_final",
            structural_window="speed_rich",
            bridge_role="k_e*n_d-favored speed-biased proxy",
            note="Stage-2 broadband cross-check; it remains k_e*n_d-favored over a wider speed band rather than enforcing a pure one-channel excitation.",
        ),
    ]


def _select_by_keys(items: list[T], requested_keys: set[str] | None) -> list[T]:
    if not requested_keys:
        return list(items)
    return [item for item in items if getattr(item, "key") in requested_keys]


def _report_has_cases(report: dict[str, Any], required_case_keys: set[str]) -> bool:
    case_keys = {str(case["key"]) for case in report.get("cases", [])}
    return required_case_keys.issubset(case_keys)


def _load_or_generate_tracking_report(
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

    generated_dir = generated_reports_root / "tracking" / CONTROLLER_REPORT_DIRS_TROJNACKI[controller_name]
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


def _load_or_generate_adaptive_identification_report(
    *,
    generated_reports_root: Path,
    required_case_keys: set[str],
    dt: float,
    gains_file: str,
    duration_override: float | None,
) -> tuple[dict[str, Any], Path]:
    report_dir = generated_reports_root / "adaptive_identification_bridge"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = build_report_trojnacki(
        str(report_dir),
        controller_name="adaptive_backstepping_trojnacki",
        dt=dt,
        gains_file=gains_file,
        case_keys=required_case_keys,
        duration_override=duration_override,
    )
    return report, report_dir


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
        raise KeyError(f"missing required Trojnacki metric {metric_key!r}")
    return float(case_summary[metric_key])


def _short_case_label(case_key: str) -> str:
    labels = {
        "10_posture": "posture",
        "20_straight": "straight",
        "40_circle": "circle",
        "50_figure8": "figure8",
        "60_track_circle": "track_circle",
        "65_track_figure8": "track_figure8",
        "10_pc1_common_reversal": "pc1_common",
        "20_pc1_differential_reversal": "pc1_diff",
        "30_pc2_highspeed_multisine": "pc2_multisine",
        "40_pc2_highspeed_broadband": "pc2_broadband",
    }
    return labels.get(case_key, case_key)


def _axes_grid(count: int, *, max_cols: int = 3) -> tuple[plt.Figure, np.ndarray]:
    cols = min(max_cols, max(count, 1))
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 4.1 * rows), squeeze=False)
    return fig, axes


def _plot_structural_bridge_overview(structural_summary: dict[str, Any], *, out_path: Path) -> str:
    ident = structural_summary["identifiability"]["windows"]
    accessibility = structural_summary["accessibility"]
    observability = structural_summary["observability"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), squeeze=False)
    ax_ident, ax_obs, ax_acc = axes[0]

    ident_labels = [window.replace("_", "\n") for window in STRUCTURAL_WINDOW_ORDER if window in ident]
    ident_ranks = [float(ident[window]["rank"]) for window in STRUCTURAL_WINDOW_ORDER if window in ident]
    ident_colors = [
        "#9c755f" if ident[window]["rank"] >= 2 else "#bab0ab"
        for window in STRUCTURAL_WINDOW_ORDER
        if window in ident
    ]
    x_ident = np.arange(len(ident_labels), dtype=float)
    ax_ident.bar(x_ident, ident_ranks, color=ident_colors)
    ax_ident.set_title("Identifiability Windows")
    ax_ident.set_ylabel("parameter rank")
    ax_ident.set_xticks(x_ident, ident_labels)
    ax_ident.set_ylim(0.0, 2.35)
    ax_ident.grid(True, axis="y", alpha=0.3)
    for idx, window in enumerate(window for window in STRUCTURAL_WINDOW_ORDER if window in ident):
        ax_ident.text(
            x_ident[idx],
            ident_ranks[idx] + 0.06,
            ident[window]["dominant_parameter"],
            ha="center",
            va="bottom",
            fontsize=8,
        )

    obs_labels = list(OBSERVABILITY_OUTPUT_ORDER)
    obs_ranks = [
        float(observability[output_key]["rest"]["nonlinear_rank"])
        for output_key in OBSERVABILITY_OUTPUT_ORDER
    ]
    x_obs = np.arange(len(obs_labels), dtype=float)
    ax_obs.bar(x_obs, obs_ranks, color=["#4e79a7", "#f28e2b", "#59a14f"])
    ax_obs.set_title("Observability Outputs At Rest")
    ax_obs.set_ylabel("nonlinear rank")
    ax_obs.set_xticks(x_obs, obs_labels)
    ax_obs.set_ylim(0.0, 2.35)
    ax_obs.grid(True, axis="y", alpha=0.3)
    for idx, output_key in enumerate(obs_labels):
        cond = _float_or_none(observability[output_key]["rest"]["nonlinear_condition_number"])
        cond_text = "inf" if cond is None else f"cond={cond:.2f}"
        ax_obs.text(x_obs[idx], obs_ranks[idx] + 0.06, cond_text, ha="center", va="bottom", fontsize=8)

    acc_labels = [point.replace("_", "\n") for point in STRUCTURAL_WINDOW_ORDER if point in accessibility]
    acc_ranks = [float(accessibility[point]["rank"]) for point in STRUCTURAL_WINDOW_ORDER if point in accessibility]
    x_acc = np.arange(len(acc_labels), dtype=float)
    ax_acc.bar(x_acc, acc_ranks, color="#76b7b2")
    ax_acc.set_title("Accessibility Across Operating Points")
    ax_acc.set_ylabel("accessibility rank")
    ax_acc.set_xticks(x_acc, acc_labels)
    ax_acc.set_ylim(0.0, 2.35)
    ax_acc.grid(True, axis="y", alpha=0.3)
    for idx, point in enumerate(point for point in STRUCTURAL_WINDOW_ORDER if point in accessibility):
        cond = _float_or_none(accessibility[point]["condition_number"])
        iso = _float_or_none(accessibility[point]["isotropy_index"])
        ax_acc.text(
            x_acc[idx],
            acc_ranks[idx] + 0.06,
            f"cond={cond:.2f}\niso={iso:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle("Trojnacki Structural Bridge Overview")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parent.parent))


def _plot_nominal_metric_bars(
    nominal_cases: list[dict[str, Any]],
    *,
    value_key: str,
    ylabel_fallback: str,
    title: str,
    out_path: Path,
) -> str | None:
    if not nominal_cases:
        return None

    fig, axes = _axes_grid(len(nominal_cases))
    flat_axes = list(axes.ravel())
    for ax, case in zip(flat_axes, nominal_cases):
        labels = [run["controller_label"] for run in case["runs"]]
        values: list[float] = []
        colors: list[str] = []
        for run in case["runs"]:
            if value_key == "primary_metric_value":
                values.append(float(run["primary_metric_value"]))
            else:
                values.append(float(run["summary"][value_key]))
            colors.append(CONTROLLER_COLOR_MAP.get(run["controller"], "#4e79a7"))
        x = np.arange(len(labels), dtype=float)
        ax.bar(x, values, color=colors)
        ax.set_title(case["title"])
        ylabel = case["primary_metric_label"] if value_key == "primary_metric_value" else ylabel_fallback
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
    for ax in flat_axes[len(nominal_cases) :]:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parent.parent))


def _plot_adaptive_identification_bridge(
    identification_cases: list[dict[str, Any]],
    adaptive_tracking_bridge: list[dict[str, Any]],
    *,
    out_path: Path,
) -> str | None:
    if not identification_cases and not adaptive_tracking_bridge:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), squeeze=False)
    ax_left, ax_right = axes[0]

    if identification_cases:
        labels = [_short_case_label(case["key"]) for case in identification_cases]
        values = [float(case["parameter_true_rel_error_final"]) for case in identification_cases]
        colors = ["#4e79a7" if case["structural_window"] == "current_rich" else "#e15759" for case in identification_cases]
        x = np.arange(len(labels), dtype=float)
        ax_left.bar(x, values, color=colors)
        ax_left.set_xticks(x, labels, rotation=20)
        ax_left.set_ylabel("final parameter rel. error")
        ax_left.set_title("Dedicated Adaptive Identification Cases")
        ax_left.grid(True, axis="y", alpha=0.3)
        for idx, case in enumerate(identification_cases):
            ratio = _float_or_none(case.get("electrical_regressor_current_to_omega_norm_ratio"))
            ratio_text = "-" if ratio is None else f"||i||/||omega||={ratio:.3f}"
            ax_left.text(
                x[idx],
                values[idx] + 0.01,
                f"{case['parameter_label']}\n{ratio_text}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    else:
        ax_left.axis("off")

    if adaptive_tracking_bridge:
        labels = [_short_case_label(case["key"]) for case in adaptive_tracking_bridge]
        ratios = [float(case["identified_parameter_true_relative_error_rms_ratio"]) for case in adaptive_tracking_bridge]
        x = np.arange(len(labels), dtype=float)
        bar_colors = ["#59a14f" if value < 1.0 else "#bab0ab" for value in ratios]
        ax_right.bar(x, ratios, color=bar_colors)
        ax_right.axhline(1.0, linestyle="--", color="black", linewidth=1.0, alpha=0.7)
        ax_right.set_xticks(x, labels, rotation=20)
        ax_right.set_ylabel("final / initial identified-param error")
        ax_right.set_title("Adaptive Tracking Cases On The Full Plant")
        ax_right.grid(True, axis="y", alpha=0.3)
    else:
        ax_right.axis("off")

    fig.suptitle("Trojnacki Adaptive Bridge: Dedicated Excitation And Rover Tasks")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path.relative_to(out_path.parent.parent))


def _best_controller_for_case(case_entry: dict[str, Any]) -> str:
    best = min(case_entry["runs"], key=lambda run: float(run["primary_metric_value"]))
    return str(best["controller_label"])


def _compute_key_takeaways(
    *,
    structural_summary: dict[str, Any],
    nominal_cases: list[dict[str, Any]],
    identification_cases: list[dict[str, Any]],
    adaptive_tracking_bridge: list[dict[str, Any]],
) -> list[str]:
    takeaways: list[str] = []

    winners = ", ".join(
        f"{_short_case_label(case['key'])} -> { _best_controller_for_case(case) }"
        for case in nominal_cases
    )
    takeaways.append(f"Nominal full-plant task winners by primary metric: {winners}.")

    slip_tradeoffs: list[str] = []
    for case in nominal_cases:
        primary_best = min(case["runs"], key=lambda run: float(run["primary_metric_value"]))
        slip_candidates = [
            run for run in case["runs"] if _float_or_none(run["summary"].get("slip_ratio_peak")) is not None
        ]
        if not slip_candidates:
            continue
        slip_best = min(slip_candidates, key=lambda run: float(run["summary"]["slip_ratio_peak"]))
        if str(primary_best["controller_label"]) != str(slip_best["controller_label"]):
            slip_tradeoffs.append(
                f"{_short_case_label(case['key'])}: primary metric -> {primary_best['controller_label']}, lowest slip -> {slip_best['controller_label']}"
            )
    if slip_tradeoffs:
        takeaways.append(
            "Primary-metric winners are not automatically the lowest-slip controllers: "
            + "; ".join(slip_tradeoffs)
            + "."
        )

    if nominal_cases:
        solver_all_good = all(
            _float_or_none(run["summary"].get("solver_converged_fraction")) == 1.0
            for case in nominal_cases
            for run in case["runs"]
            if "solver_converged_fraction" in run["summary"]
        )
        if solver_all_good:
            takeaways.append("All loaded nominal Trojnacki runs keep solver_converged_fraction = 1.0, so the comparison is about control quality rather than numerical breakdown.")

    ident = structural_summary["identifiability"]
    takeaways.append(
        "The reduced wheel-drive structural block is anisotropic mainly in identifiability: "
        f"best window = {ident['best_window']}, jointly identifiable windows = {', '.join(ident['identifiable_window_candidates']) or 'none'}."
    )

    if adaptive_tracking_bridge:
        improved = [case["key"] for case in adaptive_tracking_bridge if float(case["identified_parameter_true_relative_error_rms_ratio"]) < 1.0]
        worsened = [case["key"] for case in adaptive_tracking_bridge if float(case["identified_parameter_true_relative_error_rms_ratio"]) >= 1.0]
        if improved:
            takeaways.append(
                "On ordinary rover tasks, the adaptive controller improves its identified-parameter error on "
                + ", ".join(_short_case_label(key) for key in improved)
                + "."
            )
        if worsened:
            takeaways.append(
                "Poorer excitation remains visible on "
                + ", ".join(_short_case_label(key) for key in worsened)
                + ", where the final identified-parameter error does not improve."
            )

    if identification_cases:
        stage1 = [case for case in identification_cases if case["structural_window"] == "current_rich"]
        stage2 = [case for case in identification_cases if case["structural_window"] == "speed_rich"]
        if stage1:
            best_pc1 = min(stage1, key=lambda case: float(case["parameter_true_rel_error_final"]))
            takeaways.append(
                f"Stage-1 R_d-favored wheel-bench proxy closes the R_d story best in {_short_case_label(best_pc1['key'])} "
                f"(final rel. error {float(best_pc1['parameter_true_rel_error_final']):.4f})."
            )
        if stage2:
            best_pc2 = min(stage2, key=lambda case: float(case["parameter_true_rel_error_final"]))
            takeaways.append(
                f"Stage-2 k_e*n_d-favored wheel-bench proxy closes the k_e*n_d story best in {_short_case_label(best_pc2['key'])} "
                f"(final rel. error {float(best_pc2['parameter_true_rel_error_final']):.4f})."
            )

    takeaways.append(
        "This Trojnacki report is intentionally not a full-plant structural closure like Caracciolo: control is evaluated on the full rover, while structural interpretation is restricted to the wheel-drive subsystem where the adaptive electrical parameters are physically meaningful."
    )
    return takeaways


def _markdown_for_report(
    *,
    structural_summary: dict[str, Any],
    nominal_cases: list[dict[str, Any]],
    identification_cases: list[dict[str, Any]],
    adaptive_tracking_bridge: list[dict[str, Any]],
    summary_figures: list[str],
    key_takeaways: list[str],
) -> str:
    ident = structural_summary["identifiability"]
    accessibility_text = ", ".join(
        f"{point}={data['rank']}" for point, data in structural_summary["accessibility"].items()
    )
    observability_text = ", ".join(
        f"{output}@rest={structural_summary['observability'][output]['rest']['nonlinear_rank']}"
        for output in OBSERVABILITY_OUTPUT_ORDER
    )

    lines: list[str] = [
        "# Trojnacki Structural-Control Report",
        "",
        "This report connects the Trojnacki full-order controller comparison to the reduced wheel-drive structural analysis used to interpret the adaptive electrical parameter estimates.",
        "",
        "## Methodological Position",
        "",
        "- Control tasks are evaluated on the full-order Trojnacki rover plant.",
        "- Structural analysis is intentionally restricted to the wheel-drive subsystem where the adaptive electrical parameter group `[R_d, k_e*n_d]` is defined.",
        "- This is therefore a bridge report, not a full-plant structural closure like the Caracciolo branch.",
        "",
    ]

    if summary_figures:
        lines.extend(["## Summary Figures", ""])
        for figure in summary_figures:
            lines.append(f"- [{figure}]({figure})")
        lines.append("")

    lines.extend(
        [
            "## Structural Bridge",
            "",
            f"- Accessibility stays full rank across the reduced operating points: {accessibility_text}.",
            f"- Observability is sensor-set dependent at rest: {observability_text}.",
            f"- Structural parameter group: {', '.join(structural_summary['structural_parameter_group'])}.",
            f"- Best identifiability window: `{ident['best_window']}`.",
            f"- Jointly identifiable windows: {', '.join(ident['identifiable_window_candidates']) or 'none'}.",
            f"- Rank note: {ident['structural_parameter_rank_note']}",
            "- The main anisotropy is in identifiability, not in accessibility: current-rich and speed-rich windows isolate one electrical direction each, while mixed excitation closes the two-parameter group jointly.",
            "",
        ]
    )

    lines.extend(["## Nominal Full-Plant Controller Comparison", ""])
    for case in nominal_cases:
        lines.append(f"### {case['title']}")
        lines.append("")
        lines.append(f"- Primary metric: `{case['primary_metric_label']}`")
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.append("")
        lines.append("| Controller | Primary metric | Peak slip ratio | Torque effort | Solver converged fraction |")
        lines.append("| --- | --- | --- | --- | --- |")
        for run in case["runs"]:
            summary = run["summary"]
            slip = _float_or_none(summary.get("slip_ratio_peak"))
            effort = _float_or_none(summary.get("torque_effort"))
            solver = _float_or_none(summary.get("solver_converged_fraction"))
            slip_text = "-" if slip is None else f"{slip:.6f}"
            effort_text = "-" if effort is None else f"{effort:.6f}"
            solver_text = "-" if solver is None else f"{solver:.6f}"
            lines.append(
                f"| {run['controller_label']} | {float(run['primary_metric_value']):.6f} | {slip_text} | {effort_text} | {solver_text} |"
            )
        lines.append("")

    if identification_cases:
        lines.extend(["## Adaptive Identification Bridge", ""])
        lines.append(
            "The dedicated wheel-bench cases are the excitation bridge for the adaptive electrical update law. "
            "Read PC1 and PC2 as wheel-bench proxies of the structural current-rich and speed-rich directions, not as literal copies: "
            "PC1 is more R_d-favored and current-biased, while PC2 is more k_e*n_d-favored and speed-biased, with a staged `R_d` seed."
        )
        lines.append("")
        lines.append(
            "| Case | Structural reference | Bridge role | Target parameter | Final rel. error | current/omega norm ratio | Gate nonzero fraction | Regressor Gram condition |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for case in identification_cases:
            ratio = _float_or_none(case.get("electrical_regressor_current_to_omega_norm_ratio"))
            gate = _float_or_none(case.get("adaptation_gate_nonzero_fraction"))
            gram = _float_or_none(case.get("electrical_regressor_gram_condition_number"))
            ratio_text = "-" if ratio is None else f"{ratio:.6f}"
            gate_text = "-" if gate is None else f"{gate:.6f}"
            gram_text = "-" if gram is None else f"{gram:.6f}"
            lines.append(
                f"| {case['title']} | {case['structural_reference_window']} | {case['bridge_role']} | {case['parameter_label']} | {float(case['parameter_true_rel_error_final']):.6f} | {ratio_text} | {gate_text} | {gram_text} |"
            )
        lines.append("")
        lines.append(
            "The current/omega norm ratio makes the bias explicit: both columns stay active because the adaptive identification mask is weighted rather than binary."
        )
        lines.append("")

    if adaptive_tracking_bridge:
        lines.extend(["## Adaptive Tracking Readout", ""])
        lines.append(
            "These ratios come from the ordinary full-plant rover tasks. Values below 1 mean that the identified-parameter error improved over the run; values above 1 indicate that the task was not sufficiently informative for the electrical estimates."
        )
        lines.append("")
        lines.append("| Case | Final / initial identified-param error | Peak slip ratio |")
        lines.append("| --- | --- | --- |")
        for case in adaptive_tracking_bridge:
            lines.append(
                f"| {case['title']} | {float(case['identified_parameter_true_relative_error_rms_ratio']):.6f} | {float(case['slip_ratio_peak']):.6f} |"
            )
        lines.append("")

    lines.extend(["## Key Takeaways", ""])
    for takeaway in key_takeaways:
        lines.append(f"- {takeaway}")
    lines.append("")
    return "\n".join(lines)


def build_report(
    *,
    out_root: str,
    structural_root: str,
    controller_reports_root: str,
    dt: float,
    gains_file: str,
    controller_keys: set[str] | None = None,
    task_keys: set[str] | None = None,
    identification_case_keys: set[str] | None = None,
    duration_override: float | None = None,
) -> dict[str, Any]:
    out_path = Path(out_root)
    summary_dir = out_path / "summary"
    generated_dir = out_path / "generated_artifacts"
    out_path.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    structural_path = Path(structural_root)
    controller_reports_path = Path(controller_reports_root)
    structural_summary = load_trojnacki_structural_summary(structural_path)

    tasks = _select_by_keys(_default_nominal_tasks(), task_keys)
    task_key_set = {task.key for task in tasks}
    if not tasks:
        raise ValueError("No Trojnacki nominal tasks selected for the structural-control report")

    controllers = [
        name for name in CONTROLLER_LABELS_TROJNACKI if controller_keys is None or name in controller_keys
    ]
    if not controllers:
        raise ValueError("No Trojnacki controllers selected for the structural-control report")

    identification_defs = _select_by_keys(_default_identification_bridge_cases(), identification_case_keys)
    identification_key_set = {case.key for case in identification_defs}

    controller_payloads: dict[str, dict[str, Any]] = {}
    for controller_name in controllers:
        report, report_root, source_kind = _load_or_generate_tracking_report(
            controller_name,
            controller_reports_root=controller_reports_path,
            generated_reports_root=generated_dir,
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

    nominal_cases: list[dict[str, Any]] = []
    report_case_maps = {
        controller_name: _case_map(payload["report"])
        for controller_name, payload in controller_payloads.items()
    }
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

    identification_cases: list[dict[str, Any]] = []
    adaptive_tracking_bridge: list[dict[str, Any]] = []
    if "adaptive_backstepping_trojnacki" in controller_payloads:
        adaptive_tracking_cases = report_case_maps["adaptive_backstepping_trojnacki"]
        for task in tasks:
            case = adaptive_tracking_cases[task.key]
            summary = dict(case["summary"])
            if "identified_parameter_true_relative_error_rms_ratio" not in summary:
                continue
            adaptive_tracking_bridge.append(
                {
                    "key": task.key,
                    "title": task.title,
                    "identified_parameter_true_relative_error_rms_initial": float(
                        summary["identified_parameter_true_relative_error_rms_initial"]
                    ),
                    "identified_parameter_true_relative_error_rms_final": float(
                        summary["identified_parameter_true_relative_error_rms_final"]
                    ),
                    "identified_parameter_true_relative_error_rms_ratio": float(
                        summary["identified_parameter_true_relative_error_rms_ratio"]
                    ),
                    "slip_ratio_peak": float(summary["slip_ratio_peak"]),
                }
            )

    adaptive_identification_root = None
    if identification_defs:
        adaptive_ident_report, adaptive_identification_root_path = _load_or_generate_adaptive_identification_report(
            generated_reports_root=generated_dir,
            required_case_keys=identification_key_set,
            dt=dt,
            gains_file=gains_file,
            duration_override=duration_override,
        )
        adaptive_identification_root = str(adaptive_identification_root_path)
        adaptive_ident_case_map = _case_map(adaptive_ident_report)
        for bridge_case in identification_defs:
            case = adaptive_ident_case_map[bridge_case.key]
            summary = dict(case["summary"])
            ident_window = structural_summary["identifiability"]["windows"][bridge_case.structural_window]
            identification_cases.append(
                {
                    "key": bridge_case.key,
                    "title": bridge_case.title,
                    "parameter_key": bridge_case.parameter_key,
                    "parameter_label": bridge_case.parameter_label,
                    "parameter_true_rel_error_final": float(summary[bridge_case.parameter_error_key]),
                    "identified_parameter_true_relative_error_rms_final": float(
                        summary["identified_parameter_true_relative_error_rms_final"]
                    ),
                    "adaptation_gate_nonzero_fraction": _float_or_none(summary.get("adaptation_gate_nonzero_fraction")),
                    "electrical_regressor_current_to_omega_norm_ratio": _float_or_none(
                        summary.get("electrical_regressor_current_to_omega_norm_ratio")
                    ),
                    "electrical_regressor_gram_condition_number": _float_or_none(
                        summary.get("electrical_regressor_gram_condition_number")
                    ),
                    "bridge_role": bridge_case.bridge_role,
                    "structural_window": bridge_case.structural_window,
                    "structural_reference_window": bridge_case.structural_window,
                    "structural_window_rank": int(ident_window["rank"]),
                    "structural_window_dominant_parameter": str(ident_window["dominant_parameter"]),
                    "note": bridge_case.note,
                }
            )

    summary_figures: list[str] = []
    summary_figures.append(
        _plot_structural_bridge_overview(
            structural_summary,
            out_path=summary_dir / "00_structural_bridge_overview.png",
        )
    )
    primary_fig = _plot_nominal_metric_bars(
        nominal_cases,
        value_key="primary_metric_value",
        ylabel_fallback="primary metric",
        title="Trojnacki nominal controller comparison: task primary metrics",
        out_path=summary_dir / "01_nominal_primary_metrics.png",
    )
    if primary_fig is not None:
        summary_figures.append(primary_fig)
    slip_fig = _plot_nominal_metric_bars(
        nominal_cases,
        value_key="slip_ratio_peak",
        ylabel_fallback="peak slip ratio",
        title="Trojnacki nominal controller comparison: peak slip ratios",
        out_path=summary_dir / "02_nominal_peak_slip.png",
    )
    if slip_fig is not None:
        summary_figures.append(slip_fig)
    adaptive_fig = _plot_adaptive_identification_bridge(
        identification_cases,
        adaptive_tracking_bridge,
        out_path=summary_dir / "03_adaptive_identification_bridge.png",
    )
    if adaptive_fig is not None:
        summary_figures.append(adaptive_fig)

    key_takeaways = _compute_key_takeaways(
        structural_summary=structural_summary,
        nominal_cases=nominal_cases,
        identification_cases=identification_cases,
        adaptive_tracking_bridge=adaptive_tracking_bridge,
    )

    manifest = {
        "analysis_scope": "Trojnacki structural-control report",
        "out_root": str(out_path),
        "structural_root": str(structural_path),
        "controller_reports_root": str(controller_reports_path),
        "generated_artifacts_root": str(generated_dir),
        "adaptive_identification_root": adaptive_identification_root,
        "dt": float(dt),
        "gains_file": str(gains_file),
        "duration_override": duration_override,
        "controllers": list(controllers),
        "tasks": json_ready_trojnacki([asdict(task) for task in tasks]),
        "identification_bridge_cases": json_ready_trojnacki([asdict(case) for case in identification_defs]),
        "structural_summary": json_ready_trojnacki(structural_summary),
        "nominal_cases": json_ready_trojnacki(nominal_cases),
        "adaptive_identification_cases": json_ready_trojnacki(identification_cases),
        "adaptive_tracking_bridge": json_ready_trojnacki(adaptive_tracking_bridge),
        "summary_figures": summary_figures,
        "key_takeaways": key_takeaways,
    }

    report_json = out_path / "trojnacki_structural_control_report.json"
    report_md = out_path / "trojnacki_structural_control_report.md"
    report_json.write_text(
        json.dumps(json_ready_trojnacki(manifest), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_md.write_text(
        _markdown_for_report(
            structural_summary=structural_summary,
            nominal_cases=nominal_cases,
            identification_cases=identification_cases,
            adaptive_tracking_bridge=adaptive_tracking_bridge,
            summary_figures=summary_figures,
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
    parser = argparse.ArgumentParser(description="Generate the Trojnacki structural-control bridge report.")
    parser.add_argument(
        "--out-root",
        default="analysis_out/controllers/trojnacki/structural_control_report",
    )
    parser.add_argument(
        "--structural-root",
        default="ros2_ws/analysis_out/structural/trojnacki",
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
    parser.add_argument("--identification-case-keys", default="")
    args = parser.parse_args()

    manifest = build_report(
        out_root=args.out_root,
        structural_root=args.structural_root,
        controller_reports_root=args.controller_reports_root,
        dt=args.dt,
        gains_file=args.gains_file,
        controller_keys=_parse_csv_filter(args.controller_keys),
        task_keys=_parse_csv_filter(args.task_keys),
        identification_case_keys=_parse_csv_filter(args.identification_case_keys),
        duration_override=args.duration_override,
    )
    print(
        json.dumps(
            {
                "report": str(Path(manifest["out_root"]) / "trojnacki_structural_control_report.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
