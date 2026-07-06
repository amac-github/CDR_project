# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Controller-specific report for Caracciolo feedback-linearization experiments."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.gains import default_caracciolo_gains_file
from scout_experiments.caracciolo_report_common import json_ready, scenario_config_dir, write_simulation_result_artifact
from scout_experiments.closed_loop_simulation_caracciolo import (
    plot_result,
    pose_reference_for_report,
    run_closed_loop,
)

matplotlib.use("Agg", force=True)

@dataclass(frozen=True)
class ReportCase:
    """One scenario used in the feedback-linearization report."""

    key: str
    title: str
    scenario_file: Path
    objective: str
    gains_profile: str = ""
    note: str = ""


def _scenario_config_dir() -> Path:
    """Return the deterministic scenario directory used by the report."""
    return scenario_config_dir()


def _default_cases(
    controller_name: str = "feedback_linearization_caracciolo",
    plant_model: str = "caracciolo",
    include_stress: bool = False,
) -> list[ReportCase]:
    """Return the canonical scenario list for the FL controller study."""
    config_dir = _scenario_config_dir()
    return [
        ReportCase(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Pose regulation on the Caracciolo FL model with nominal output-space FL away from singular regions and explicit posture supervision for startup and terminal internal-dynamics closure.",
            note="Discuss posture as a hybrid FL task: good terminal performance matters most, while validity and supervision diagnostics explain where pure FL is structurally delicate.",
        ),
        ReportCase(
            key="20_straight",
            title="Trajectory control - straight accel/decel",
            scenario_file=config_dir / "straight_accel_decel.yaml",
            objective="Time-parameterized straight-motion tracking with acceleration and deceleration on the Caracciolo plant.",
        ),
        ReportCase(
            key="40_circle",
            title="Trajectory control - circle",
            scenario_file=config_dir / "circle.yaml",
            objective="Circular trajectory tracking on the Caracciolo plant.",
        ),
        ReportCase(
            key="50_figure8",
            title="Trajectory control - figure 8",
            scenario_file=config_dir / "figure8.yaml",
            objective="Curvature-changing trajectory tracking on the Caracciolo plant.",
        ),
        ReportCase(
            key="60_track_circle",
            title="Path tracking - circle",
            scenario_file=config_dir / "track_circle.yaml",
            objective="Geometric path-following on the Caracciolo plant through a path-governed FL output reference.",
        ),
        ReportCase(
            key="65_track_figure8",
            title="Path tracking - figure 8",
            scenario_file=config_dir / "track_figure8.yaml",
            objective="Noncircular path-following on the Caracciolo plant through the same FL output-reference governor.",
        ),
    ]


def _caracciolo_report_profile(plant_model: str, controller_name: str) -> bool:
    return True


def _key_figures(out_dir: Path, plant_model: str, controller_name: str) -> list[str]:
    return [
        str(out_dir / "01_planar_trajectory.png"),
        str(out_dir / "02_pose_errors.png"),
        str(out_dir / "03_body_tracking.png"),
        str(out_dir / "04_body_acceleration_requests.png"),
        str(out_dir / "05_lookahead_output_tracking.png"),
        str(out_dir / "06_lookahead_error_chain.png"),
        str(out_dir / "07_virtual_input_tracking.png"),
        str(out_dir / "12_feedback_linearization_diagnostics.png"),
    ]


def _rms(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(arr**2)))


def _peak_abs(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.max(np.abs(arr)))


def _summarize_case(
    result,
    case: ReportCase,
    out_dir: Path,
    report_root: Path,
    plant_model: str,
    controller_name: str,
) -> dict:
    ref_pose = pose_reference_for_report(result, controller_name, plant_model)
    state = np.asarray(result.signals["state_pose"], dtype=float)
    diagnostics = result.diagnostics
    t = np.asarray(result.time, dtype=float)

    final_dx = float(state[-1, 0] - ref_pose[-1, 0])
    final_dy = float(state[-1, 1] - ref_pose[-1, 1])
    final_dyaw = float(normalize_angle(state[-1, 2] - ref_pose[-1, 2]))

    summary = dict(result.summary)
    summary.update(
        {
            "final_dx": final_dx,
            "final_dy": final_dy,
            "final_dyaw": final_dyaw,
        }
    )
    if "e_omega" in diagnostics and "e_theta" in diagnostics:
        e_omega = np.asarray(diagnostics["e_omega"], dtype=float)
        e_theta = np.asarray(diagnostics["e_theta"], dtype=float)
        post_mask = t >= 1.0
        e_omega_post = e_omega[post_mask] if np.any(post_mask) else e_omega
        e_theta_post = e_theta[post_mask] if np.any(post_mask) else e_theta
        summary.update(
            {
                "e_omega_rms": _rms(e_omega),
                "e_omega_peak": _peak_abs(e_omega),
                "e_theta_rms": _rms(e_theta),
                "e_theta_peak": _peak_abs(e_theta),
                "e_omega_rms_post_1s": _rms(e_omega_post),
                "e_theta_rms_post_1s": _rms(e_theta_post),
            }
        )
    for key in (
        "tail_pose_rms",
        "tail_yaw_rms",
        "posture_final_position_error",
        "posture_final_yaw_error",
        "path_radial_rms",
        "path_radial_final",
        "lookahead_path_radial_rms",
        "lookahead_path_radial_final",
        "path_distance_rms",
        "path_distance_final",
        "lookahead_path_distance_rms",
        "lookahead_path_distance_final",
        "fl_valid_fraction",
        "fl_fallback_fraction",
        "task_supervision_fraction",
        "fl_rank_min",
        "fl_condition_max",
        "fl_governor_scale_min",
    ):
        if key in result.summary:
            summary[key] = float(result.summary[key])

    rel_out_dir = out_dir.relative_to(report_root)

    return {
        "key": case.key,
        "title": case.title,
        "objective": case.objective,
        "scenario_file": str(case.scenario_file),
        "gains_profile": case.gains_profile,
        "note": case.note,
        "output_dir": str(rel_out_dir),
        "key_figures": _key_figures(rel_out_dir, plant_model, controller_name),
        "summary": summary,
    }


def _markdown_for_report(report_path: Path, cases: list[dict], dt: float, plant_model: str, controller_name: str) -> str:
    caracciolo_profile = True
    plant_text = "Caracciolo plant"
    lines = [
        "# Feedback Linearization Report",
        "",
        f"Controller under test: `{controller_name}`.",
        "",
        "This report validates the current feedback-linearization controller on the selected plant and tasks.",
        "",
        f"Plant used in the simulations: `{plant_text}`.",
        "",
        f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
        "",
        "## How to read the figures",
        "",
    ]
    lines.extend(
        [
            "- `01-03`: global rover behavior (`x,y,yaw`, pose errors, body tracking).",
            "- `04`: body acceleration requests from the outer loop; useful to see when the FL layer is being aggressive.",
            "- `05`: look-ahead output tracking, which is the native controlled output of the nominal Caracciolo FL law.",
            "- `06`: output error chain (`e`, `e_dot`, `e_ddot`).",
            "- `07`: virtual inputs and jerk commands of the Caracciolo model.",
            "- `12`: FL-specific diagnostics such as validity, fallback activity, and decoupling rank/conditioning.",
            "- This branch is the nominal input-output feedback linearization built on the Caracciolo model; it is not the disturbance-rejecting controller from the paper.",
            "- `trajectory` remains the native FL case; `path` is realized by a true output-space governor, while `posture` uses a hybrid FL/supervisory task branch to handle startup and terminal yaw regulation.",
            "- For `track_circle` and `track_figure8`, read `path_radial_*` or `path_distance_*` as the primary metrics: `pose_rms` and `yaw_rms` remain secondary because the task is geometric path following.",
            "- The decisive cases for the Caracciolo branch are `straight`, `circle`, `figure8`, `track_circle`, and `track_figure8`, with `posture` discussed through terminal error together with FL validity and supervision diagnostics.",
            "",
            "## Runs",
            "",
        ]
    )

    for case in cases:
        summary = case["summary"]
        rel_dir = Path(case["output_dir"])
        lines.extend(
            [
                f"### {case['title']}",
                "",
                f"- Objective: {case['objective']}",
                f"- Scenario: `{case['scenario_file']}`",
                f"- Output directory: `{rel_dir}`",
                f"- Gains profile: `{case['gains_profile'] or controller_name}`",
                f"- `pose_rms = {summary['pose_rms']:.4f}`",
                f"- `yaw_rms = {summary['yaw_rms']:.4f}`",
                f"- `tail_pose_rms = {summary['tail_pose_rms']:.4f}`",
                f"- `tail_yaw_rms = {summary['tail_yaw_rms']:.4f}`",
                f"- `final_dx = {summary['final_dx']:.4f} m`, `final_dy = {summary['final_dy']:.4f} m`, `final_dyaw = {summary['final_dyaw']:.4f} rad`",
            ]
        )
        energy_joule = float(summary["energy_joule"]) if "energy_joule" in summary else float("nan")
        if np.isfinite(energy_joule):
            lines.append(f"- `energy_joule = {energy_joule:.3f}`")
        if "e_omega_rms" in summary and "e_theta_rms" in summary:
            lines.append(f"- `e_omega_rms = {summary['e_omega_rms']:.4f}`, `e_theta_rms = {summary['e_theta_rms']:.4f}`")
        if "e_omega_rms_post_1s" in summary and "e_theta_rms_post_1s" in summary:
            lines.append(
                f"- `e_omega_rms_post_1s = {summary['e_omega_rms_post_1s']:.4f}`, `e_theta_rms_post_1s = {summary['e_theta_rms_post_1s']:.4f}`"
            )
        if "posture_final_position_error" in summary:
            lines.append(
                f"- `posture_final_position_error = {summary['posture_final_position_error']:.4f} m`, "
                f"`posture_final_yaw_error = {summary['posture_final_yaw_error']:.4f} rad`"
            )
        if "path_radial_rms" in summary:
            lines.append(
                f"- `path_radial_rms = {summary['path_radial_rms']:.4f} m`, "
                f"`path_radial_final = {summary['path_radial_final']:.4f} m`"
            )
        if "lookahead_path_radial_rms" in summary:
            lines.append(
                f"- `lookahead_path_radial_rms = {summary['lookahead_path_radial_rms']:.4f} m`, "
                f"`lookahead_path_radial_final = {summary['lookahead_path_radial_final']:.4f} m`"
            )
        if "path_distance_rms" in summary:
            lines.append(
                f"- `path_distance_rms = {summary['path_distance_rms']:.4f} m`, "
                f"`path_distance_final = {summary['path_distance_final']:.4f} m`"
            )
        if "lookahead_path_distance_rms" in summary:
            lines.append(
                f"- `lookahead_path_distance_rms = {summary['lookahead_path_distance_rms']:.4f} m`, "
                f"`lookahead_path_distance_final = {summary['lookahead_path_distance_final']:.4f} m`"
            )
        if "fl_valid_fraction" in summary:
            lines.append(
                f"- `fl_valid_fraction = {summary['fl_valid_fraction']:.4f}`, "
                f"`fl_fallback_fraction = {summary['fl_fallback_fraction']:.4f}`"
            )
        if "fl_rank_min" in summary:
            lines.append(
                f"- `fl_rank_min = {summary['fl_rank_min']:.4f}`, "
                f"`fl_condition_max = {summary['fl_condition_max']:.4f}`"
            )
            if "fl_governor_scale_min" in summary:
                lines.append(f"- `fl_governor_scale_min = {summary['fl_governor_scale_min']:.4f}`")
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.extend(
            [
                "- Key figures:",
                f"  - `{rel_dir / '01_planar_trajectory.png'}`",
                f"  - `{rel_dir / '02_pose_errors.png'}`",
                f"  - `{rel_dir / '03_body_tracking.png'}`",
                f"  - `{rel_dir / '04_body_acceleration_requests.png'}`",
            ]
        )
        lines.extend(
            [
                f"  - `{rel_dir / '05_lookahead_output_tracking.png'}`",
                f"  - `{rel_dir / '06_lookahead_error_chain.png'}`",
                f"  - `{rel_dir / '07_virtual_input_tracking.png'}`",
                f"  - `{rel_dir / '12_feedback_linearization_diagnostics.png'}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Recommended discussion with the professor",
            "",
                "- Present this as the nominal input-output feedback linearization built on the Caracciolo model when `plant_model = caracciolo`.",
                "- Use `straight`, `circle`, and `figure8` as the native trajectory-tracking proof cases of the FL law.",
                "- Use `track_circle` and `track_figure8` to show how rigorous output-space task generators can be wrapped around the same FL core without changing the dynamic extension.",
                "- Use `posture` to discuss the hybrid nature of FL on this model: the output-space law handles the native tracking part, while a dedicated posture supervision branch closes the full pose near startup and at the goal.",
                "- In curved and terminal cases, read `12_feedback_linearization_diagnostics.png` together with `01-03` to separate tracking quality from conditioning issues, supervision activity, and true emergency fallback.",
                "- Be explicit that the robust disturbance-rejection extension of the original paper is not part of this nominal branch.",
                "",
            ]
        )
    return "\n".join(lines)


def build_report(
    out_root: str,
    dt: float,
    gains_file: str,
    include_stress: bool = False,
    plant_model: str = "caracciolo",
    controller_name: str = "feedback_linearization_caracciolo",
) -> dict:
    """Generate JSON, Markdown, figures, and artifacts for the FL report."""
    if str(gains_file).strip() == "":
        gains_file = default_caracciolo_gains_file()

    out_path = Path(out_root)
    out_path.mkdir(parents=True, exist_ok=True)

    case_summaries: list[dict] = []
    for case in _default_cases(controller_name, plant_model, include_stress):
        case_dir = out_path / case.key
        result = run_closed_loop(
            controller_name,
            str(case.scenario_file),
            dt=dt,
            gains_file=gains_file,
            gains_profile=case.gains_profile,
            plant_model=plant_model,
        )
        plot_result(result, controller_name, str(case_dir), plant_model)
        write_simulation_result_artifact(result, case_dir)
        case_summaries.append(_summarize_case(result, case, case_dir, out_path, plant_model, controller_name))

    manifest = {
        "controller": controller_name,
        "plant_model": plant_model,
        "dt": dt,
        "gains_file": gains_file,
        "cases": case_summaries,
    }
    report_json = out_path / "feedback_linearization_report.json"
    report_md = out_path / "feedback_linearization_report.md"
    report_json.write_text(json.dumps(json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(_markdown_for_report(report_md, case_summaries, dt, plant_model, controller_name), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point for the Caracciolo feedback-linearization report generator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="analysis_out/feedback_linearization_report_caracciolo")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    args = parser.parse_args()

    manifest = build_report(
        args.out_root,
        args.dt,
        args.gains_file,
        False,
        "caracciolo",
        "feedback_linearization_caracciolo",
    )
    print(
        json.dumps(
            {
                "out_root": args.out_root,
                "plant_model": "caracciolo",
                "controller": "feedback_linearization_caracciolo",
                "num_cases": len(manifest["cases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
