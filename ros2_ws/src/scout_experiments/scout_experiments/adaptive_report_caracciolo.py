# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Controller-specific report for adaptive Caracciolo closed-loop experiments."""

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

CARACCIOLO_ADAPTIVE_CONTROLLER_NAMES = {
    "adaptive_backstepping_caracciolo",
    "adaptive_backstepping_caracciolo_tracking",
    "adaptive_backstepping_caracciolo_identification",
}

@dataclass(frozen=True)
class ReportCase:
    """One scenario used in the adaptive-controller report."""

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
    controller_name: str = "adaptive_backstepping_caracciolo",
    plant_model: str = "caracciolo",
    include_stress: bool = False,
) -> list[ReportCase]:
    """Return the canonical scenario list for the adaptive-controller study."""
    config_dir = _scenario_config_dir()
    if True:
        return [
            ReportCase(
                key="10_posture",
                title="Posture control",
                scenario_file=config_dir / "posture.yaml",
                objective="Adaptive-backstepping posture regulation on the reduced constrained Caracciolo model with online estimation of rover and terrain parameters.",
                note="Use posture to discuss both regulation performance and the transient of the rover/terrain parameter estimates.",
            ),
            ReportCase(
                key="20_straight",
                title="Trajectory control - straight accel/decel",
                scenario_file=config_dir / "straight_accel_decel.yaml",
                objective="Straight-motion tracking with longitudinal acceleration and deceleration phases on the reduced constrained Caracciolo model.",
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
                note="This is the best scenario to discuss excitation of the reduced-parameter estimates.",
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
            title="Wheel-level adaptive proof",
            scenario_file=config_dir / "wheel_bench_nominal.yaml",
            objective="Proof that the adaptive wheel-level loop tracks wheel references well in nominal conditions.",
            gains_profile="adaptive_wheel_bench",
            note="Primary proof of the adaptive wheel-level controller. Use 05-08 as the decisive figures.",
        ),
        ReportCase(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Position/posture regulation of the rover toward a fixed final pose.",
            note="Use 01-03 for the global rover task. Read 05-08 as supporting evidence that the adaptive wheel-level loop remains well behaved.",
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
                objective="Stress test of the adaptive wheel-level loop across repeated wheel direction reversals.",
                gains_profile="adaptive_wheel_bench",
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


def _excitation_metrics(regressor: np.ndarray, dt: float) -> dict[str, float]:
    reg = np.asarray(regressor, dtype=float)
    if reg.size == 0:
        return {
            "excitation_sigma_min": float("nan"),
            "excitation_sigma_max": float("nan"),
            "excitation_condition_number": float("nan"),
            "excitation_trace": float("nan"),
        }
    if reg.ndim == 2 and reg.shape[-1] >= 1:
        gramian = reg.T @ reg * float(dt)
    elif reg.ndim == 3 and reg.shape[-1] >= 1:
        gramian = np.einsum("twi,twj->ij", reg, reg) * float(dt)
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
    if sigma_max <= 1.0e-12:
        cond = float("nan")
    elif sigma_min <= 1.0e-12:
        cond = float("inf")
    else:
        cond = float(sigma_max / sigma_min)
    return {
        "excitation_sigma_min": sigma_min,
        "excitation_sigma_max": sigma_max,
        "excitation_condition_number": cond,
        "excitation_trace": float(np.trace(gramian)),
    }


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

    if _caracciolo_report_profile(plant_model, controller_name):
        param_1 = np.asarray(diagnostics["mass_hat"], dtype=float).reshape(-1)
        param_2 = np.asarray(diagnostics["jc_hat"], dtype=float).reshape(-1)
        param_3 = np.asarray(diagnostics["terrain_mu_hat"], dtype=float).reshape(-1)
        param_4 = np.asarray(diagnostics["terrain_f_r_hat"], dtype=float).reshape(-1)
        excitation = _excitation_metrics(
            diagnostics["adaptation_regressor"],
            dt=float(t[1] - t[0]) if len(t) > 1 else 0.0,
        )
        param_1_label = "mass_hat"
        param_2_label = "jc_hat"
        param_3_label = "terrain_mu_hat"
        param_4_label = "terrain_f_r_hat"
    else:
        param_1 = np.asarray(diagnostics["k_m_hat"], dtype=float).reshape(-1)
        param_2 = np.asarray(diagnostics["f_r_hat"], dtype=float).reshape(-1)
        excitation = _excitation_metrics(
            diagnostics["adaptation_regressor"],
            dt=float(t[1] - t[0]) if len(t) > 1 else 0.0,
        )
        param_1_label = "k_m_hat"
        param_2_label = "f_r_hat"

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
            f"{param_1_label}_final": float(param_1[-1]) if param_1.size else float("nan"),
            f"{param_2_label}_final": float(param_2[-1]) if param_2.size else float("nan"),
            f"{param_1_label}_span": float(np.max(param_1) - np.min(param_1)) if param_1.size else float("nan"),
            f"{param_2_label}_span": float(np.max(param_2) - np.min(param_2)) if param_2.size else float("nan"),
            **excitation,
        }
    )
    if _caracciolo_report_profile(plant_model, controller_name):
        summary.update(
            {
                f"{param_3_label}_final": float(param_3[-1]) if param_3.size else float("nan"),
                f"{param_4_label}_final": float(param_4[-1]) if param_4.size else float("nan"),
                f"{param_3_label}_span": float(np.max(param_3) - np.min(param_3)) if param_3.size else float("nan"),
                f"{param_4_label}_span": float(np.max(param_4) - np.min(param_4)) if param_4.size else float("nan"),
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
            str(rel_out_dir / "08_parameter_estimates.png"),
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
            "# Adaptive Control Report",
            "",
            "This report validates the adaptive-backstepping controller on the reduced constrained Caracciolo model.",
            "",
            f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
            "",
            "## How to read the figures",
            "",
            "- `01-03`: global rover performance (`x,y,yaw`, body tracking).",
            "- `04`: commanded body accelerations.",
            "- `05-07`: look-ahead output tracking, error chain, and torque-level adaptive backstepping actuation.",
            "- `08`: rover and terrain parameter estimates (`mass`, `J_c`, `terrain_mu`, `terrain_f_r`) with true/nominal references.",
            "- The adaptive law is built on the reduced constrained Caracciolo dynamics, not on the FL dynamic extension.",
            "- The online adaptive state is the internal vector `[m, J_c, k_mu, k_fr]`; `terrain_mu_hat` and `terrain_f_r_hat` are derived diagnostics, not directly adapted coordinates.",
            "- Low tracking error proves robust tracking only. Estimate movement and excitation metrics do not, by themselves, prove convergence to the true physical parameters.",
            "- The official structural identifiability block is based on dedicated multisine/chirp excitation with direct reduced-state measurement. `figure8` and `track_figure8` here are rover-level proxy tasks only.",
            "- `figure8` is usually the best rover-level proxy for PC1 estimate movement, while `track_figure8` is the best rover-level proxy for PC2 terrain-channel movement.",
            "",
            "## Runs",
            "",
        ]
    else:
        lines = [
            "# Adaptive Control Report",
            "",
            "This report validates the adaptive controller in two layers:",
            "1. wheel-level proof of the adaptive inner loop;",
            "2. rover-level applications for posture, trajectory, and path tracking.",
            "",
            f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
            "",
            "## How to read the figures",
            "",
            "- `01-03`: global rover performance (`x,y,yaw`, body tracking).",
            "- `05-08`: inner wheel-level behavior (`omega_i`, reconstructed `theta_i`, wheel errors, actuation tracking).",
            "- The main proof of the adaptive wheel-level loop must be taken from `wheel_bench_nominal`.",
            "- In rover scenarios, figures `05-08` show that the adaptive wheel-level loop remains healthy while the outer loop solves posture, trajectory, and path tasks.",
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
                f"- Gains profile: `{case['gains_profile'] or controller_name}`",
                f"- `pose_rms = {summary['pose_rms']:.4f}`",
                f"- `yaw_rms = {summary['yaw_rms']:.4f}`",
                f"- `tail_pose_rms = {summary['tail_pose_rms']:.4f}`",
                f"- `tail_yaw_rms = {summary['tail_yaw_rms']:.4f}`",
                f"- `final_dx = {summary['final_dx']:.4f} m`, `final_dy = {summary['final_dy']:.4f} m`, `final_dyaw = {summary['final_dyaw']:.4f} rad`",
                f"- `e_omega_rms = {summary['e_omega_rms']:.4f}`, `e_theta_rms = {summary['e_theta_rms']:.4f}`",
                f"- `e_omega_rms_post_1s = {summary['e_omega_rms_post_1s']:.4f}`, `e_theta_rms_post_1s = {summary['e_theta_rms_post_1s']:.4f}`",
                f"- `excitation_sigma_min = {summary['excitation_sigma_min']:.5f}`, `excitation_condition_number = {summary['excitation_condition_number']:.5f}`",
            ]
        )
        energy_joule = float(summary["energy_joule"]) if "energy_joule" in summary else float("nan")
        if np.isfinite(energy_joule):
            lines.append(f"- `energy_joule = {energy_joule:.3f}`")
        if "mass_hat_final" in summary:
            lines.append(
                f"- `mass_hat_final = {summary['mass_hat_final']:.5f}`, `jc_hat_final = {summary['jc_hat_final']:.5f}`"
            )
            lines.append(
                f"- `mass_hat_span = {summary['mass_hat_span']:.5f}`, `jc_hat_span = {summary['jc_hat_span']:.5f}`"
            )
            lines.append(
                f"- `terrain_mu_hat_final = {summary['terrain_mu_hat_final']:.5f}`, `terrain_f_r_hat_final = {summary['terrain_f_r_hat_final']:.5f}`"
            )
            lines.append(
                f"- `terrain_mu_hat_span = {summary['terrain_mu_hat_span']:.5f}`, `terrain_f_r_hat_span = {summary['terrain_f_r_hat_span']:.5f}`"
            )
            if "parameter_physical_all_valid_fraction" in summary:
                lines.append(
                    f"- `parameter_physical_all_valid_fraction = {summary['parameter_physical_all_valid_fraction']:.5f}`, `terrain_mu_hat_valid_fraction = {summary['terrain_mu_hat_valid_fraction']:.5f}`"
                )
            if "mass_hat_true_abs_error_final" in summary and "jc_hat_true_abs_error_final" in summary:
                lines.append(
                    f"- `mass_hat_true_abs_error_final = {summary['mass_hat_true_abs_error_final']:.5f}`, `jc_hat_true_abs_error_final = {summary['jc_hat_true_abs_error_final']:.5f}`"
                )
            if "terrain_mu_hat_true_abs_error_final" in summary and "terrain_f_r_hat_true_abs_error_final" in summary:
                lines.append(
                    f"- `terrain_mu_hat_true_abs_error_final = {summary['terrain_mu_hat_true_abs_error_final']:.5f}`, `terrain_f_r_hat_true_abs_error_final = {summary['terrain_f_r_hat_true_abs_error_final']:.5f}`"
                )
        else:
            lines.append(
                f"- `k_m_hat_final = {summary['k_m_hat_final']:.5f}`, `f_r_hat_final = {summary['f_r_hat_final']:.5f}`"
            )
            lines.append(
                f"- `k_m_hat_span = {summary['k_m_hat_span']:.5f}`, `f_r_hat_span = {summary['f_r_hat_span']:.5f}`"
            )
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
                "- Present this as an adaptive backstepping controller synthesized on the reduced constrained Caracciolo dynamics, with internal estimation of `[m, J_c, k_mu, k_fr]` and reporting in terms of `[mass, J_c, terrain_mu, terrain_f_r]`.",
                "- Distinguish three claims explicitly: robust tracking, estimate movement under excitation, and true-parameter identification. Only the first is directly certified by these controller runs.",
                "- Use `figure8` to discuss rover-parameter excitation under PC1 and `track_figure8` to discuss terrain-channel excitation under PC2, but do not present those rover tasks as equivalent to the dedicated structural identifiability scenarios.",
                "- Use `mass_hat`, `jc_hat`, `terrain_mu_hat`, `terrain_f_r_hat`, their true-error finals, and the validity fractions to discuss whether the estimates remain physically plausible and whether the scenario excites rover and terrain channels separately.",
                "- Compare this branch with the fixed-parameter backstepping controller to discuss whether adaptation mainly improves transient quality, steady-state tracking, or both.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Recommended discussion with the professor",
                "",
                "- Use `wheel_bench_nominal` to state that the adaptive wheel-level loop is the part that is validated in isolation.",
                "- Use `posture`, `straight`, `turn`, `circle`, `figure8`, and `track_circle` to discuss the rover-level tasks.",
                "- In rover scenarios, use `05-08` to show that the inner adaptive loop remains healthy while the residual global error comes from the rover-level outer loop and the vehicle nonholonomic nature.",
                "- Use `k_m_hat_final`, `f_r_hat_final`, the estimate spans, and the excitation metrics to discuss whether the adaptation remains physically plausible and whether the scenario excites the parameter estimates enough.",
                "",
            ]
        )
    return "\n".join(lines)


def build_report(
    out_root: str,
    dt: float,
    gains_file: str,
    controller_name: str = "adaptive_backstepping_caracciolo",
    plant_model: str = "caracciolo",
    include_stress: bool = False,
) -> dict:
    """Generate JSON, Markdown, figures, and artifacts for the adaptive report."""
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
    report_json = out_path / "adaptive_report.json"
    report_md = out_path / "adaptive_report.md"
    report_json.write_text(json.dumps(json_ready(manifest), indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(
        _markdown_for_report(report_md, case_summaries, dt, controller_name, plant_model),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """CLI entry point for the adaptive Caracciolo report generator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="analysis_out/adaptive_report_caracciolo")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    parser.add_argument(
        "--controller",
        choices=[
            "adaptive",
            "adaptive_backstepping_caracciolo",
            "adaptive_backstepping_caracciolo_tracking",
            "adaptive_backstepping_caracciolo_identification",
        ],
        default="adaptive",
    )
    parser.add_argument("--include-stress", action="store_true")
    args = parser.parse_args()

    manifest = build_report(
        args.out_root,
        args.dt,
        args.gains_file,
        controller_name=args.controller,
        plant_model="caracciolo",
        include_stress=args.include_stress,
    )
    print(
        json.dumps(
            {
                "out_root": args.out_root,
                "plant_model": "caracciolo",
                "controller": args.controller,
                "num_cases": len(manifest["cases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
