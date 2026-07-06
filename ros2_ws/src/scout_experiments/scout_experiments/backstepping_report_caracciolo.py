# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Controller-specific report for backstepping Caracciolo closed-loop experiments."""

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
    """One scenario used in the backstepping-controller report."""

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
    controller_name: str = "backstepping_caracciolo",
    plant_model: str = "caracciolo",
    include_stress: bool = False,
) -> list[ReportCase]:
    """Return the canonical scenario list for the backstepping study."""
    config_dir = _scenario_config_dir()
    if True:
        return [
            ReportCase(
                key="10_posture",
                title="Posture control",
                scenario_file=config_dir / "posture.yaml",
                objective="Pose regulation with backstepping on the reduced constrained Caracciolo model.",
                note="Discuss posture as a genuine regulation task, but not as the main ideal proof case.",
            ),
            ReportCase(
                key="20_straight",
                title="Trajectory control - straight accel/decel",
                scenario_file=config_dir / "straight_accel_decel.yaml",
                objective="Time-parameterized straight-motion tracking with acceleration and deceleration on the reduced constrained Caracciolo model.",
            ),
            ReportCase(
                key="40_circle",
                title="Trajectory control - circle",
                scenario_file=config_dir / "circle.yaml",
                objective="Circular trajectory tracking on the reduced constrained Caracciolo model.",
            ),
            ReportCase(
                key="50_figure8",
                title="Trajectory control - figure 8",
                scenario_file=config_dir / "figure8.yaml",
                objective="Curvature-changing trajectory tracking on the reduced constrained Caracciolo model.",
            ),
            ReportCase(
                key="60_track_circle",
                title="Path tracking - circle",
                scenario_file=config_dir / "track_circle.yaml",
                objective="Geometric path-following on the reduced constrained Caracciolo model.",
            ),
            ReportCase(
                key="65_track_figure8",
                title="Path tracking - figure 8",
                scenario_file=config_dir / "track_figure8.yaml",
                objective="Noncircular geometric path-following on the reduced constrained Caracciolo model.",
            ),
        ]
    cases = [
        ReportCase(
            key="00_wheel_bench_nominal",
            title="Wheel-level backstepping proof",
            scenario_file=config_dir / "wheel_bench_nominal.yaml",
            objective="Proof that the inner wheel-level backstepping loop tracks wheel references with near-ideal behavior in nominal conditions.",
            gains_profile="backstepping_wheel_bench",
            note="Primary proof of the wheel-level backstepping loop. Use 05-08 as the decisive figures.",
        ),
        ReportCase(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Position/posture regulation of the rover toward a fixed final pose.",
            note="Use 01-03 for global posture performance. Read 05-08 as confirmation that the wheel-level loop remains healthy.",
        ),
        ReportCase(
            key="20_straight",
            title="Trajectory control - straight line",
            scenario_file=config_dir / "scenario_1.yaml",
            objective="Time-parameterized trajectory tracking on a straight motion.",
        ),
        ReportCase(
            key="30_turn",
            title="Trajectory control - in-place turn",
            scenario_file=config_dir / "scenario_turn.yaml",
            objective="Time-parameterized trajectory tracking for pure rotation.",
        ),
        ReportCase(
            key="40_circle",
            title="Trajectory control - circle",
            scenario_file=config_dir / "circle.yaml",
            objective="Time-parameterized curved trajectory tracking.",
        ),
        ReportCase(
            key="50_figure8",
            title="Trajectory control - figure 8",
            scenario_file=config_dir / "figure8.yaml",
            objective="Time-parameterized aggressive trajectory with curvature sign changes.",
            note="This is the most demanding rover-level trajectory case for the outer loop.",
        ),
        ReportCase(
            key="60_track_circle",
            title="Path tracking - circle",
            scenario_file=config_dir / "track_circle.yaml",
            objective="Path-following task: remain close to the geometric circle while the timing law is secondary.",
        ),
    ]
    if include_stress:
        cases.insert(
            1,
            ReportCase(
                key="05_wheel_bench_reversal",
                title="Wheel-level stress test",
                scenario_file=config_dir / "wheel_bench_reversal.yaml",
                objective="Stress test of the wheel-level backstepping loop across repeated wheel direction reversals.",
                gains_profile="backstepping_wheel_bench",
                note="Show as a stress test, not as the main near-ideal proof.",
            ),
        )
    return cases


def _rms(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(arr**2)))


def _peak_abs(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.max(np.abs(arr)))


def _caracciolo_report_profile(plant_model: str, controller_name: str) -> bool:
    return True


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

    e_omega = np.asarray(diagnostics["e_omega"], dtype=float)
    e_theta = np.asarray(diagnostics["e_theta"], dtype=float)
    post_mask = t >= 1.0
    if np.any(post_mask):
        e_omega_post = e_omega[post_mask]
        e_theta_post = e_theta[post_mask]
    else:
        e_omega_post = e_omega
        e_theta_post = e_theta

    summary = dict(result.summary)
    summary.update(
        {
            "final_dx": final_dx,
            "final_dy": final_dy,
            "final_dyaw": final_dyaw,
            "e_omega_rms": _rms(e_omega),
            "e_omega_peak": _peak_abs(e_omega),
            "e_theta_rms": _rms(e_theta),
            "e_theta_peak": _peak_abs(e_theta),
            "e_omega_rms_post_1s": _rms(e_omega_post),
            "e_theta_rms_post_1s": _rms(e_theta_post),
        }
    )

    rel_out_dir = out_dir.relative_to(report_root)

    if _caracciolo_report_profile(plant_model, controller_name):
        key_figures = [
            str(rel_out_dir / "01_planar_trajectory.png"),
            str(rel_out_dir / "02_pose_errors.png"),
            str(rel_out_dir / "03_body_tracking.png"),
            str(rel_out_dir / "04_body_acceleration_requests.png"),
            str(rel_out_dir / "05_lookahead_output_tracking.png"),
            str(rel_out_dir / "06_lookahead_error_chain.png"),
            str(rel_out_dir / "07_torque_tracking.png"),
        ]
    else:
        key_figures = [
            str(rel_out_dir / "01_planar_trajectory.png"),
            str(rel_out_dir / "02_pose_errors.png"),
            str(rel_out_dir / "03_body_tracking.png"),
            str(rel_out_dir / "05_wheel_speed_tracking.png"),
            str(rel_out_dir / "06_wheel_angle_tracking.png"),
            str(rel_out_dir / "07_wheel_tracking_errors.png"),
            str(rel_out_dir / "08_actuation_tracking.png"),
        ]

    return {
        "key": case.key,
        "title": case.title,
        "objective": case.objective,
        "scenario_file": str(case.scenario_file),
        "gains_profile": case.gains_profile,
        "note": case.note,
        "output_dir": str(rel_out_dir),
        "key_figures": key_figures,
        "summary": summary,
    }


def _markdown_for_report(
    report_path: Path,
    cases: list[dict],
    dt: float,
    controller_name: str,
    plant_model: str,
) -> str:
    if _caracciolo_report_profile(plant_model, controller_name):
        lines = [
            "# Backstepping Report",
            "",
            "This report validates a project backstepping branch designed on the reduced constrained Caracciolo model.",
            "",
            f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
            "",
            "## How to read the figures",
            "",
            "- `01-03`: global rover performance (`x,y,yaw`, body tracking).",
            "- `04`: commanded body accelerations.",
            "- `05-07`: look-ahead output tracking, error chain, and torque-level backstepping actuation.",
            "- `straight`, `circle`, and `figure8` are the theorem-tight trajectory cases built from the reduced constrained dynamics.",
            "- `posture` uses a dedicated transformed backstepping law on `(rho, phi, beta, vbar, omega)` and should be discussed as a separate nonholonomic regulation proof case.",
            "- Generic path-following remains a project extension and should be discussed separately from the main theorem-tight cases.",
            "- This is a project backstepping controller built on the reduced constrained dynamics, not on the FL dynamic extension.",
            "- Use `straight`, `circle`, `figure8`, and `track_circle` as the main proof cases, and `track_figure8` as the noncircular path-following extension check.",
            "- Discuss `posture` as a genuine regulation task, but not as the main ideal proof case.",
            "",
            "## Runs",
            "",
        ]
    else:
        lines = [
            "# Backstepping Report",
            "",
            "This report validates the backstepping controller in two layers:",
            "1. wheel-level proof of the inner backstepping loop;",
            "2. rover-level applications for posture, trajectory, and path tracking.",
            "",
            f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
            "",
            "## How to read the figures",
            "",
            "- `01-03`: global rover performance (`x,y,yaw`, body tracking).",
            "- `05-08`: inner wheel-level behavior (`omega_i`, reconstructed `theta_i`, wheel errors, actuation tracking).",
            "- The near-ideal proof of the wheel-level backstepping loop must be taken from `wheel_bench_nominal`.",
            "- In rover scenarios, figures `05-08` are supporting evidence that the inner loop remains well-behaved while the outer loop solves posture/trajectory/path tasks.",
            "- `06` and the angle part of `07` are reconstructed from wheel-speed integration; they are diagnostics, not direct plant states.",
            "",
            "## Runs",
            "",
        ]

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
                f"- Gains profile: `{case['gains_profile'] or 'backstepping'}`",
                f"- `pose_rms = {summary['pose_rms']:.4f}`",
                f"- `yaw_rms = {summary['yaw_rms']:.4f}`",
                f"- `tail_pose_rms = {summary['tail_pose_rms']:.4f}`",
                f"- `tail_yaw_rms = {summary['tail_yaw_rms']:.4f}`",
                f"- `final_dx = {summary['final_dx']:.4f} m`, `final_dy = {summary['final_dy']:.4f} m`, `final_dyaw = {summary['final_dyaw']:.4f} rad`",
                f"- `e_omega_rms = {summary['e_omega_rms']:.4f}`, `e_theta_rms = {summary['e_theta_rms']:.4f}`",
                f"- `e_omega_rms_post_1s = {summary['e_omega_rms_post_1s']:.4f}`, `e_theta_rms_post_1s = {summary['e_theta_rms_post_1s']:.4f}`",
            ]
        )
        energy_joule = float(summary["energy_joule"]) if "energy_joule" in summary else float("nan")
        if np.isfinite(energy_joule):
            lines.append(f"- `energy_joule = {energy_joule:.3f}`")
        if "posture_final_position_error" in summary:
            lines.append(
                f"- `posture_final_position_error = {summary['posture_final_position_error']:.4f} m`, `posture_final_yaw_error = {summary['posture_final_yaw_error']:.4f} rad`"
            )
        if "path_radial_rms" in summary:
            lines.append(
                f"- `path_radial_rms = {summary['path_radial_rms']:.4f} m`, `path_radial_final = {summary['path_radial_final']:.4f} m`"
            )
        if "path_distance_rms" in summary:
            lines.append(
                f"- `path_distance_rms = {summary['path_distance_rms']:.4f} m`, `path_distance_final = {summary['path_distance_final']:.4f} m`"
            )
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.append("- Key figures:")
        for figure in case["key_figures"]:
            lines.append(f"  - `{Path(figure)}`")
        lines.append("")

    if _caracciolo_report_profile(plant_model, controller_name):
        lines.extend(
            [
                "## Recommended discussion with the professor",
                "",
                "- Present this as a backstepping controller synthesized on the reduced constrained Caracciolo dynamics, in the spirit of rob2.",
                "- Use `straight`, `circle`, and `figure8` to show the theorem-tight trajectory branch on the reduced constrained model.",
                "- Use `posture` to show the dedicated transformed backstepping regulation law on `(rho, phi, beta, vbar, omega)`, while remaining honest that it is the most delicate nonholonomic task numerically.",
                "- Keep `track_circle` and `track_figure8` as project path-following extensions rather than the main proof backbone.",
                "- Contrast this branch with feedback linearization: here the actuation is torque-level and there is no dynamic extension `v1,v2` in the control loop.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Recommended discussion with the professor",
                "",
                "- Use `wheel_bench_nominal` to state that the wheel-level backstepping loop is the part that behaves near-ideally.",
                "- Use `posture`, `straight`, `turn`, `circle`, `figure8`, and `track_circle` to discuss the rover-level tasks.",
                "- In rover scenarios, use `05-08` to show that the inner loop remains healthy while the residual global error comes from the outer rover-level layer, not from a collapse of wheel-drive actuation tracking.",
                "",
            ]
        )
    return "\n".join(lines)


def build_report(
    out_root: str,
    dt: float,
    gains_file: str,
    controller_name: str = "backstepping_caracciolo",
    plant_model: str = "caracciolo",
    include_stress: bool = False,
) -> dict:
    """Generate JSON, Markdown, figures, and artifacts for the backstepping report."""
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
        plot_result(result, controller_name, str(case_dir), plant_model=plant_model)
        write_simulation_result_artifact(result, case_dir)
        case_summaries.append(_summarize_case(result, case, case_dir, out_path, plant_model, controller_name))

    manifest = {
        "controller": controller_name,
        "plant_model": plant_model,
        "dt": dt,
        "gains_file": gains_file,
        "cases": case_summaries,
    }
    report_json = out_path / "backstepping_report.json"
    report_md = out_path / "backstepping_report.md"
    report_json.write_text(json.dumps(json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(
        _markdown_for_report(report_md, case_summaries, dt, controller_name, plant_model),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """CLI entry point for the backstepping Caracciolo report generator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="analysis_out/backstepping_report_caracciolo")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--include-stress", action="store_true")
    args = parser.parse_args()

    manifest = build_report(
        args.out_root,
        args.dt,
        args.gains_file,
        controller_name="backstepping_caracciolo",
        plant_model="caracciolo",
        include_stress=args.include_stress,
    )
    print(
        json.dumps(
            {
                "out_root": args.out_root,
                "plant_model": "caracciolo",
                "controller": "backstepping_caracciolo",
                "num_cases": len(manifest["cases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
