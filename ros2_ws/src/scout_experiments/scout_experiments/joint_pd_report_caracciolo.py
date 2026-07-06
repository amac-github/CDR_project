# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Controller-specific report for joint-PD Caracciolo closed-loop experiments."""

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
    """One scenario used in the joint-PD controller report."""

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
    controller_name: str = "joint_pd_caracciolo",
    plant_model: str = "caracciolo",
    include_stress: bool = False,
) -> list[ReportCase]:
    """Return the canonical scenario list for the joint-PD study."""
    config_dir = _scenario_config_dir()
    if True:
        return [
            ReportCase(
                key="10_posture",
                title="Posture control",
                scenario_file=config_dir / "posture.yaml",
                objective="Pose regulation on the reduced torque-level Caracciolo plant with geometric outer loop and torque-level PD actuation.",
                note="Discuss posture as a terminal look-ahead task with explicit tracking and hold phases.",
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
                objective="Geometric path-following in the local path frame on the Caracciolo plant.",
            ),
            ReportCase(
                key="65_track_figure8",
                title="Path tracking - figure 8",
                scenario_file=config_dir / "track_figure8.yaml",
                objective="Generic geometric path-following on a noncircular figure-8 path using the local path frame.",
                note="Use this as the main validation case for the generic path-following law because it starts from an off-path initial condition.",
            ),
        ]
    cases = [
        ReportCase(
            key="00_wheel_bench_nominal",
            title="Wheel-level independent joint proof",
            scenario_file=config_dir / "wheel_bench_nominal.yaml",
            objective="Proof that the independent joint PD loop tracks wheel references well in nominal conditions.",
            gains_profile="joint_pd_wheel_bench",
            note="Primary proof of the wheel-level independent joint controller. Use 05-08 as the decisive figures.",
        ),
        ReportCase(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Position/posture regulation of the rover toward a fixed final pose.",
            note="Use 01-03 for the global rover task. Read 05-08 as supporting evidence that the inner wheel-level loop remains well behaved.",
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
            note="This is the most demanding rover-level case for the outer loop.",
        ),
        ReportCase(
            key="60_track_circle",
            title="Path tracking - circle",
            scenario_file=config_dir / "track_circle.yaml",
            objective="Path-following task: remain close to the geometric circle while timing is secondary.",
        ),
    ]
    if include_stress:
        cases.insert(
            1,
            ReportCase(
                key="05_wheel_bench_reversal",
                title="Wheel-level stress test",
                scenario_file=config_dir / "wheel_bench_reversal.yaml",
                objective="Stress test of the independent joint wheel-level loop across repeated wheel direction reversals.",
                gains_profile="joint_pd_wheel_bench",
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

    summary = dict(result.summary)
    if "energy_joule" in summary and not np.isfinite(float(summary["energy_joule"])):
        summary.pop("energy_joule", None)
    summary.update(
        {
            "final_dx": final_dx,
            "final_dy": final_dy,
            "final_dyaw": final_dyaw,
        }
    )
    if _caracciolo_report_profile(plant_model, controller_name):
        initial_dyaw = float(normalize_angle(state[0, 2] - ref_pose[0, 2]))
        initial_error = float(
            np.sqrt((state[0, 0] - ref_pose[0, 0]) ** 2 + (state[0, 1] - ref_pose[0, 1]) ** 2 + initial_dyaw**2)
        )
        summary["initial_pose_error_norm"] = initial_error
        summary["reference_initialized"] = initial_error <= 1.0e-9
    else:
        e_omega = np.asarray(diagnostics["e_omega"], dtype=float)
        e_theta = np.asarray(diagnostics["e_theta"], dtype=float)
        post_mask = t >= 1.0
        if np.any(post_mask):
            e_omega_post = e_omega[post_mask]
            e_theta_post = e_theta[post_mask]
        else:
            e_omega_post = e_omega
            e_theta_post = e_theta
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

    rel_out_dir = out_dir.relative_to(report_root)

    if _caracciolo_report_profile(plant_model, controller_name):
        figure_07 = "07_torque_tracking.png" if controller_name == "joint_pd_caracciolo" else "07_virtual_input_tracking.png"
        key_figures = [
            str(rel_out_dir / "01_planar_trajectory.png"),
            str(rel_out_dir / "02_pose_errors.png"),
            str(rel_out_dir / "03_body_tracking.png"),
            str(rel_out_dir / "04_body_acceleration_requests.png"),
            str(rel_out_dir / "05_lookahead_output_tracking.png"),
            str(rel_out_dir / "06_lookahead_error_chain.png"),
            str(rel_out_dir / figure_07),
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


def _markdown_for_report(report_path: Path, cases: list[dict], dt: float, plant_model: str, controller_name: str) -> str:
    if _caracciolo_report_profile(plant_model, controller_name):
        lines = [
            "# Joint PD Caracciolo Report",
            "",
            "This report validates a project joint-PD baseline designed on the reduced torque-level Caracciolo rover model.",
            "",
            f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
            "",
            "## How to read the figures",
            "",
            "- `01-03`: global rover performance (`x,y,yaw`, body tracking).",
            "- `04`: body-level commands produced by the joint-PD cascade.",
            "- `05-06`: look-ahead output tracking and its error chain.",
            "- `07`: torque commands and reduced acceleration proxies used by the torque-level joint-PD law.",
            "- This is a project controller built with course methods on the Caracciolo model, not a controller copied from the paper.",
            "- The controller is a cascaded PD on the reduced Caracciolo model: geometric outer loop on the look-ahead output, torque-level inner loop on the pseudovelocity channels.",
            "- Path mode is handled by a generic local path-frame law; `track_circle` is only the circular consistency check, while `track_figure8` is the noncircular validation case.",
            "- For `track_circle` and `track_figure8`, read `path_radial_*` or `path_distance_*` as the primary metrics: `pose_rms` and `yaw_rms` remain timing-dependent and are only secondary diagnostics.",
            "- Wheel/actuation/slip plots are intentionally omitted because they are not physical states of the Caracciolo model.",
            "- In nominal runs that start from the reference-consistent state, read the result primarily as an ideal consistency check.",
            "- Use `figure8` as the strongest trajectory-tracking evidence and `track_figure8` as the main noncircular path-following evidence.",
            "- Treat `posture` as the weakest terminal regulation case of this baseline joint-PD design, not as its strongest proof.",
            "",
            "## Runs",
            "",
        ]
    else:
        lines = [
        "# Independent Joint Control Report",
        "",
        "This report validates the independent joint controller in two layers:",
        "1. wheel-level proof of the inner joint-space loop;",
        "2. rover-level applications for posture, trajectory, and path tracking.",
        "",
        f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
        "",
        "## How to read the figures",
        "",
        "- `01-03`: global rover performance (`x,y,yaw`, body tracking).",
        "- `05-08`: inner wheel-level behavior (`omega_i`, reconstructed `theta_i`, wheel errors, actuation tracking).",
        "- The main proof of the wheel-level joint controller must be taken from `wheel_bench_nominal`.",
        "- In rover scenarios, figures `05-08` show that the inner wheel-level loop remains healthy while the outer loop solves posture, trajectory, and path tasks.",
        "- `06` and the angle part of `07` are reconstructed from wheel-speed integration; they are diagnostics, not direct plant states.",
        "",
        "## Runs",
        "",
        ]

    for case in cases:
        summary = case["summary"]
        lines.extend(
            [
                f"### {case['title']}",
                "",
                f"- Objective: {case['objective']}",
                f"- Scenario: `{case['scenario_file']}`",
                f"- Output directory: `{case['output_dir']}`",
                f"- Gains profile: `{case['gains_profile'] or controller_name}`",
                f"- `pose_rms = {summary['pose_rms']:.4f}`",
                f"- `yaw_rms = {summary['yaw_rms']:.4f}`",
                f"- `tail_pose_rms = {summary['tail_pose_rms']:.4f}`",
                f"- `tail_yaw_rms = {summary['tail_yaw_rms']:.4f}`",
                f"- `final_dx = {summary['final_dx']:.4f} m`, `final_dy = {summary['final_dy']:.4f} m`, `final_dyaw = {summary['final_dyaw']:.4f} rad`",
            ]
        )
        if not _caracciolo_report_profile(plant_model, controller_name):
            lines.extend(
                [
                    f"- `e_omega_rms = {summary['e_omega_rms']:.4f}`, `e_theta_rms = {summary['e_theta_rms']:.4f}`",
                    f"- `e_omega_rms_post_1s = {summary['e_omega_rms_post_1s']:.4f}`, `e_theta_rms_post_1s = {summary['e_theta_rms_post_1s']:.4f}`",
                ]
            )
        if "energy_joule" in summary and np.isfinite(float(summary["energy_joule"])):
            lines.append(f"- `energy_joule = {summary['energy_joule']:.3f}`")
        if "posture_final_position_error" in summary:
            lines.append(
                f"- `posture_final_position_error = {summary['posture_final_position_error']:.4f} m`, `posture_final_yaw_error = {summary['posture_final_yaw_error']:.4f} rad`"
            )
        if "path_radial_rms" in summary:
            lines.append(
                f"- `path_radial_rms = {summary['path_radial_rms']:.4f} m`, `path_radial_final = {summary['path_radial_final']:.4f} m`"
            )
            lines.append("- For this path-following case, radial path error is the main geometric metric; pose/yaw RMS are secondary because they include timing mismatch.")
        if "path_distance_rms" in summary:
            lines.append(
                f"- `path_distance_rms = {summary['path_distance_rms']:.4f} m`, `path_distance_final = {summary['path_distance_final']:.4f} m`"
            )
            lines.append("- For this path-following case, path distance is the main geometric metric; pose/yaw RMS are secondary because they include timing mismatch.")
        if "reference_initialized" in summary and bool(summary["reference_initialized"]):
            lines.append("- Note: this nominal run starts from the reference-consistent state, so it should be read mainly as an ideal consistency check.")
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.append("- Key figures:")
        for figure in case["key_figures"]:
            lines.append(f"  - `{figure}`")
        lines.append("")

    if _caracciolo_report_profile(plant_model, controller_name):
        lines.extend(
            [
                "## Recommended discussion with the professor",
                "",
                "- Present this as a project joint-PD controller designed on the Caracciolo model, not as a controller from the paper.",
                "- Use `straight`, `circle`, and `track_circle` as ideal consistency checks on the control-oriented Caracciolo plant.",
                "- Use `figure8` as the strongest trajectory case and discuss `track_figure8` primarily through path-distance metrics rather than pose-timing metrics.",
                "- Discuss `posture` separately as the weakest terminal regulation case of the baseline joint-PD controller on the nonholonomic reduced model.",
                "- Focus the discussion on pose tracking, look-ahead output tracking, and bounded torque-level actuation.",
                "",
            ]
        )
    else:
        lines.extend(
            [
            "## Recommended discussion with the professor",
            "",
            "- Use `wheel_bench_nominal` to state that the independent joint wheel-level loop is the part that is validated in isolation.",
            "- Use `posture`, `straight`, `turn`, `circle`, `figure8`, and `track_circle` to discuss the rover-level tasks.",
            "- In rover scenarios, use `05-08` to show that the inner wheel-level loop remains healthy while the residual global error comes from the rover-level outer loop and the vehicle nonholonomic nature.",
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
    controller_name: str = "joint_pd_caracciolo",
) -> dict:
    """Generate JSON, Markdown, figures, and artifacts for the joint-PD report."""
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
    report_json = out_path / "joint_pd_report.json"
    report_md = out_path / "joint_pd_report.md"
    report_json.write_text(json.dumps(json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(_markdown_for_report(report_md, case_summaries, dt, plant_model, controller_name), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point for the joint-PD Caracciolo report generator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="analysis_out/joint_pd_report_caracciolo")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--include-stress", action="store_true")
    args = parser.parse_args()

    manifest = build_report(
        args.out_root,
        args.dt,
        args.gains_file,
        args.include_stress,
        "caracciolo",
        "joint_pd_caracciolo",
    )
    print(
        json.dumps(
            {
                "out_root": args.out_root,
                "plant_model": "caracciolo",
                "controller": "joint_pd_caracciolo",
                "num_cases": len(manifest["cases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
