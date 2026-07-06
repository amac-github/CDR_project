# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Closed-loop experiment report for Trojnacki controllers.

The report covers both rover-level tracking/path-following tasks and the
wheel-bench identification scenarios used to interpret the adaptive electrical
branch through the reduced structural model.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import numpy as np

from scout_controllers.common_math import normalize_angle
from scout_controllers.controllers_trojnacki import CONTROLLERS_TROJNACKI
from scout_controllers.gains_trojnacki import (
    default_trojnacki_gains_file,
    load_trojnacki_gains_profile,
)
from scout_experiments.closed_loop_simulation_trojnacki import (
    plot_result_trojnacki,
    pose_reference_for_report_trojnacki,
    run_closed_loop_trojnacki,
)
from scout_experiments.report_common_trojnacki import (
    controller_display_name_trojnacki,
    json_ready_trojnacki,
    scenario_config_dir_trojnacki,
    write_simulation_result_artifact_trojnacki,
)
from scout_experiments.wheel_drive_identifiability_trojnacki import (
    electrical_regressor_identifiability_metrics_trojnacki,
)


@dataclass(frozen=True)
class ReportCaseTrojnacki:
    """One tracking or identification scenario used in the Trojnacki report."""

    key: str
    title: str
    scenario_file: Path
    objective: str
    gains_profile: str = ""
    note: str = ""


def _tracking_cases_trojnacki() -> list[ReportCaseTrojnacki]:
    config_dir = scenario_config_dir_trojnacki()
    return [
        ReportCaseTrojnacki(
            key="10_posture",
            title="Posture control",
            scenario_file=config_dir / "posture.yaml",
            objective="Terminal pose regulation of the full-order Trojnacki rover model.",
            note="Read this as the regulation case, especially useful to see terminal slip and low-speed behavior.",
        ),
        ReportCaseTrojnacki(
            key="20_straight",
            title="Trajectory control - straight accel/decel",
            scenario_file=config_dir / "straight_accel_decel.yaml",
            objective="Longitudinal trajectory tracking with acceleration and deceleration on the Trojnacki model.",
        ),
        ReportCaseTrojnacki(
            key="40_circle",
            title="Trajectory control - circle",
            scenario_file=config_dir / "circle.yaml",
            objective="Curved trajectory tracking on the full-order Trojnacki model.",
        ),
        ReportCaseTrojnacki(
            key="50_figure8",
            title="Trajectory control - figure 8",
            scenario_file=config_dir / "figure8.yaml",
            objective="Curvature-changing trajectory tracking on the full-order Trojnacki model.",
            note="This is the strongest trajectory stress case because curvature changes sign.",
        ),
        ReportCaseTrojnacki(
            key="60_track_circle",
            title="Path following - circle",
            scenario_file=config_dir / "track_circle.yaml",
            objective="Geometric path following on a circular path with the Trojnacki plant.",
        ),
        ReportCaseTrojnacki(
            key="65_track_figure8",
            title="Path following - figure 8",
            scenario_file=config_dir / "track_figure8.yaml",
            objective="Geometric path following on an off-path figure-8 with the Trojnacki plant.",
            note="This is the main path-following stress case because the rover starts off the path and curvature varies strongly.",
        ),
    ]


def _identification_cases_trojnacki() -> list[ReportCaseTrojnacki]:
    config_dir = scenario_config_dir_trojnacki()
    return [
        ReportCaseTrojnacki(
            key="10_pc1_common_reversal",
            title="PC1 wheel-bench common reversal",
            scenario_file=config_dir / "id_troj_wd_pc1_common_reversal.yaml",
            objective="Wheel-bench low-speed common-mode speed reversal selected from the PC1 Pareto sweep to improve drive-resistance identifiability while keeping wheel-speed tracking credible.",
            note="This is the main PC1 case because it improves the separation of the resistive term from the back-EMF term without pushing the wheel-speed tracking error as hard as the more aggressive dense-reversal variants.",
        ),
        ReportCaseTrojnacki(
            key="20_pc1_differential_reversal",
            title="PC1 wheel-bench differential reversal",
            scenario_file=config_dir / "id_troj_wd_pc1_differential_reversal.yaml",
            objective="Wheel-bench low-speed differential speed reversal selected from the PC1 Pareto sweep to cross-check the drive-resistance estimate under left/right antisymmetric wheel-speed excitation.",
            note="Useful to test whether the resistance estimate remains coherent when the low-speed reversal changes sign across the left and right wheel pairs, while keeping the wheel-speed tracking burden moderate.",
        ),
        ReportCaseTrojnacki(
            key="30_pc2_highspeed_multisine",
            title="PC2 wheel-bench high-speed multisine",
            scenario_file=config_dir / "id_troj_wd_pc2_highspeed_multisine.yaml",
            objective="Wheel-bench high-speed multisine designed to excite the back-EMF term through sustained wheel-speed variation.",
            note="This is the main PC2 case because the speed-dependent electrical term is dominant at high wheel speed.",
        ),
        ReportCaseTrojnacki(
            key="40_pc2_highspeed_broadband",
            title="PC2 wheel-bench high-speed broadband",
            scenario_file=config_dir / "id_troj_wd_pc2_highspeed_broadband.yaml",
            objective="Wheel-bench high-speed broadband excitation used to cross-check the back-EMF estimate over a wider speed band.",
            note="Useful to contrast the baseline high-speed multisine against a wider-band speed-biased electrical excitation.",
        ),
    ]


def _default_cases_trojnacki(controller_name: str) -> list[ReportCaseTrojnacki]:
    del controller_name
    return _tracking_cases_trojnacki()


def _controller_supports_identification_cases_trojnacki(controller_name: str) -> bool:
    return controller_name == "adaptive_backstepping_trojnacki"


def _available_cases_trojnacki(controller_name: str) -> list[ReportCaseTrojnacki]:
    if _controller_supports_identification_cases_trojnacki(controller_name):
        return _tracking_cases_trojnacki() + _identification_cases_trojnacki()
    return _default_cases_trojnacki(controller_name)


def _select_cases_trojnacki(controller_name: str, case_keys: set[str] | None) -> list[ReportCaseTrojnacki]:
    cases = _default_cases_trojnacki(controller_name) if not case_keys else _available_cases_trojnacki(controller_name)
    if not case_keys:
        return cases
    return [case for case in cases if case.key in case_keys]


def _is_identification_pc1_case(case: ReportCaseTrojnacki) -> bool:
    return "pc1" in case.key


def _is_identification_pc2_case(case: ReportCaseTrojnacki) -> bool:
    return "pc2" in case.key


def _is_identification_case_key_trojnacki(case_key: str) -> bool:
    key = str(case_key).lower()
    return "pc1" in key or "pc2" in key


def _final_drive_resistance_hat_from_result(result) -> float | None:
    diagnostics = result.diagnostics
    if "parameter_hat_internal" not in diagnostics:
        return None
    parameter_hat = np.asarray(diagnostics["parameter_hat_internal"], dtype=float)
    if parameter_hat.ndim == 1:
        parameter_hat = parameter_hat[:, None]
    if parameter_hat.shape[1] < 1 or parameter_hat.shape[0] < 1:
        return None
    return float(parameter_hat[-1, 0])


def _drive_resistance_nominal_from_result(result) -> float | None:
    diagnostics = result.diagnostics
    if "drive_resistance_nominal" not in diagnostics:
        return None
    nominal = np.asarray(diagnostics["drive_resistance_nominal"], dtype=float).reshape(-1)
    if nominal.size == 0:
        return None
    return float(nominal[-1])


def _rms(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(arr**2)))


def _peak_abs(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.max(np.abs(arr)))


def _has_parameter_estimation_figure_trojnacki(result) -> bool:
    diagnostics = result.diagnostics
    return (
        "parameter_hat_internal" in diagnostics
        and "parameter_true_internal" in diagnostics
    )


def _is_identification_wheel_bench_result(result) -> bool:
    diagnostics = result.diagnostics
    if "wheel_bench_mode_active" not in diagnostics:
        return False
    bench_flag = np.asarray(diagnostics["wheel_bench_mode_active"], dtype=float).reshape(-1)
    if bench_flag.size == 0:
        return False
    return bool(np.mean(bench_flag > 0.5) > 0.5)


def _figure_list_trojnacki(rel_out_dir: Path, *, has_parameter_estimation: bool) -> list[str]:
    figures = [
        str(rel_out_dir / "01_pose_path_trojnacki.png"),
        str(rel_out_dir / "02_pose_body_tracking_trojnacki.png"),
        str(rel_out_dir / "03_wheel_tracking_trojnacki.png"),
        str(rel_out_dir / "04_actuation_trojnacki.png"),
        str(rel_out_dir / "05_slip_solver_trojnacki.png"),
    ]
    if has_parameter_estimation:
        figures.append(str(rel_out_dir / "06_parameter_estimation_trojnacki.png"))
    return figures


def _summarize_case_trojnacki(
    result,
    case: ReportCaseTrojnacki,
    out_dir: Path,
    report_root: Path,
) -> dict[str, object]:
    ref_pose = pose_reference_for_report_trojnacki(result)
    state = np.asarray(result.signals["state_pose"], dtype=float)
    diagnostics = result.diagnostics
    t = np.asarray(result.time, dtype=float)

    final_dx = float(state[-1, 0] - ref_pose[-1, 0])
    final_dy = float(state[-1, 1] - ref_pose[-1, 1])
    final_dyaw = float(normalize_angle(state[-1, 2] - ref_pose[-1, 2]))
    initial_dyaw = float(normalize_angle(state[0, 2] - ref_pose[0, 2]))
    initial_error = float(
        np.sqrt((state[0, 0] - ref_pose[0, 0]) ** 2 + (state[0, 1] - ref_pose[0, 1]) ** 2 + initial_dyaw**2)
    )

    summary = dict(result.summary)
    if "energy_joule" in summary and not np.isfinite(float(summary["energy_joule"])):
        summary.pop("energy_joule", None)
    summary.update(
        {
            "final_dx": final_dx,
            "final_dy": final_dy,
            "final_dyaw": final_dyaw,
            "initial_pose_error_norm": initial_error,
            "reference_initialized": bool(initial_error <= 1.0e-9),
        }
    )

    if "e_omega" in diagnostics:
        e_omega = np.asarray(diagnostics["e_omega"], dtype=float)
        post_mask = t >= 1.0
        e_omega_post = e_omega[post_mask] if np.any(post_mask) else e_omega
        summary["e_omega_rms"] = _rms(e_omega)
        summary["e_omega_peak"] = _peak_abs(e_omega)
        summary["e_omega_rms_post_1s"] = _rms(e_omega_post)
    if "e_theta" in diagnostics:
        e_theta = np.asarray(diagnostics["e_theta"], dtype=float)
        post_mask = t >= 1.0
        e_theta_post = e_theta[post_mask] if np.any(post_mask) else e_theta
        summary["e_theta_rms"] = _rms(e_theta)
        summary["e_theta_peak"] = _peak_abs(e_theta)
        summary["e_theta_rms_post_1s"] = _rms(e_theta_post)
    if "adaptation_gate_scale" in diagnostics:
        adaptation_gate_scale = np.asarray(diagnostics["adaptation_gate_scale"], dtype=float)
        if adaptation_gate_scale.ndim == 1:
            adaptation_gate_scale = adaptation_gate_scale[:, None]
        summary["adaptation_gate_nonzero_fraction"] = float(
            np.mean(np.linalg.norm(adaptation_gate_scale, axis=1) > 1.0e-12)
        )
    if "parameter_dot_internal" in diagnostics:
        parameter_dot = np.asarray(diagnostics["parameter_dot_internal"], dtype=float)
        if parameter_dot.ndim == 1:
            parameter_dot = parameter_dot[:, None]
        summary["parameter_dot_norm_peak"] = float(np.max(np.linalg.norm(parameter_dot, axis=1)))
    if "parameter_true_internal" in diagnostics and "parameter_hat_internal" in diagnostics:
        parameter_labels = diagnostics.get("adaptive_parameter_labels")
        if isinstance(parameter_labels, np.ndarray) and parameter_labels.ndim >= 2:
            parameter_labels = parameter_labels[0].tolist()
        if isinstance(parameter_labels, list) and parameter_labels and isinstance(parameter_labels[0], list):
            parameter_labels = parameter_labels[0]
        parameter_true = np.asarray(diagnostics["parameter_true_internal"], dtype=float)
        parameter_hat = np.asarray(diagnostics["parameter_hat_internal"], dtype=float)
        if parameter_true.ndim == 1:
            parameter_true = np.broadcast_to(parameter_true.reshape(1, -1), parameter_hat.shape)
        if parameter_hat.ndim == 1:
            parameter_hat = parameter_hat[:, None]
        parameter_true = parameter_true[: parameter_hat.shape[0]]
        normalization_scale = np.maximum(np.abs(parameter_true), 1.0e-12)
        parameter_relative_error = np.abs(parameter_hat - parameter_true) / normalization_scale
        parameter_relative_error_rms = np.sqrt(np.mean(parameter_relative_error**2, axis=1))
        summary["parameter_true_relative_error_rms_initial"] = float(parameter_relative_error_rms[0])
        summary["parameter_true_relative_error_rms_final"] = float(parameter_relative_error_rms[-1])
        summary["parameter_true_relative_error_rms_ratio"] = float(
            parameter_relative_error_rms[-1] / max(parameter_relative_error_rms[0], 1.0e-12)
        )
        parameter_count = int(parameter_hat.shape[1])
        if not isinstance(parameter_labels, list) or len(parameter_labels) != parameter_count:
            parameter_labels = [f"param_{idx+1}" for idx in range(parameter_count)]
        for idx, label in enumerate(parameter_labels):
            safe_label = str(label).strip().lower().replace(" ", "_")
            hat_series = np.asarray(parameter_hat[:, idx], dtype=float)
            summary[f"{safe_label}_hat_initial"] = float(hat_series[0])
            summary[f"{safe_label}_hat_final"] = float(hat_series[-1])
            summary[f"{safe_label}_hat_delta_max"] = float(np.max(np.abs(hat_series - hat_series[0])))
            summary[f"{safe_label}_hat_true_rel_error_final"] = float(parameter_relative_error[-1, idx])

        identified_mask = np.ones(parameter_count, dtype=bool)
        if "adaptation_channel_mask" in diagnostics:
            adaptation_channel_mask = np.asarray(diagnostics["adaptation_channel_mask"], dtype=float)
            if adaptation_channel_mask.ndim == 1:
                adaptation_channel_mask = adaptation_channel_mask[None, :]
            identified_mask = np.max(adaptation_channel_mask, axis=0) > 0.5
        for idx, label in enumerate(parameter_labels):
            safe_label = str(label).strip().lower().replace(" ", "_")
            summary[f"{safe_label}_identified"] = bool(identified_mask[idx])
        if np.any(identified_mask):
            identified_parameter_relative_error = parameter_relative_error[:, identified_mask]
            identified_parameter_relative_error_rms = np.sqrt(
                np.mean(identified_parameter_relative_error**2, axis=1)
            )
            summary["identified_parameter_true_relative_error_rms_initial"] = float(
                identified_parameter_relative_error_rms[0]
            )
            summary["identified_parameter_true_relative_error_rms_final"] = float(
                identified_parameter_relative_error_rms[-1]
            )
            summary["identified_parameter_true_relative_error_rms_ratio"] = float(
                identified_parameter_relative_error_rms[-1]
                / max(identified_parameter_relative_error_rms[0], 1.0e-12)
            )
    if _is_identification_wheel_bench_result(result):
        summary.update(electrical_regressor_identifiability_metrics_trojnacki(result, time_from=1.0))

    rel_out_dir = out_dir.relative_to(report_root)
    return {
        "key": case.key,
        "title": case.title,
        "objective": case.objective,
        "scenario_file": str(case.scenario_file),
        "gains_profile": case.gains_profile,
        "note": case.note,
        "output_dir": str(rel_out_dir),
        "key_figures": _figure_list_trojnacki(
            rel_out_dir,
            has_parameter_estimation=_has_parameter_estimation_figure_trojnacki(result),
        ),
        "summary": summary,
    }


def _case_metric_lines_trojnacki(case_summary: dict[str, object]) -> list[str]:
    summary = case_summary["summary"]
    lines: list[str] = []
    for key, label in (
        ("pose_rms", "Pose RMS"),
        ("yaw_rms", "Yaw RMS"),
        ("posture_final_position_error", "Posture final position error"),
        ("posture_final_yaw_error", "Posture final yaw error"),
        ("path_radial_rms", "Path radial RMS"),
        ("path_distance_rms", "Path distance RMS"),
        ("wheel_speed_error_rms", "Wheel-speed error RMS"),
        ("slip_ratio_peak", "Peak slip ratio"),
        ("solver_converged_fraction", "Solver converged fraction"),
        ("adaptation_gate_nonzero_fraction", "Adaptation gate nonzero fraction"),
        ("parameter_dot_norm_peak", "Peak ||parameter dot||"),
        ("identified_parameter_true_relative_error_rms_initial", "Identified-parameter true relative error RMS initial"),
        ("identified_parameter_true_relative_error_rms_final", "Identified-parameter true relative error RMS final"),
        ("identified_parameter_true_relative_error_rms_ratio", "Identified-parameter true relative error RMS ratio"),
        ("electrical_regressor_current_column_norm", "Electrical regressor current-column norm"),
        ("electrical_regressor_omega_column_norm", "Electrical regressor omega-column norm"),
        ("electrical_regressor_current_to_omega_norm_ratio", "Electrical regressor current/omega norm ratio"),
        ("electrical_regressor_current_omega_correlation", "Electrical regressor corr(i, omega)"),
        ("electrical_regressor_gram_condition_number", "Electrical regressor cond(int Y^T Y dt)"),
        ("electrical_regressor_gram_sigma_min", "Electrical regressor sigma_min(int Y^T Y dt)"),
    ):
        if key in summary:
            lines.append(f"- {label}: `{float(summary[key]):.6f}`")
    for key in sorted(summary):
        if not key.endswith("_identified") or not bool(summary[key]):
            continue
        base = key[: -len("_identified")]
        pretty = base.replace("_", " ")
        delta_key = f"{base}_hat_delta_max"
        rel_key = f"{base}_hat_true_rel_error_final"
        if delta_key in summary:
            lines.append(f"- {pretty.title()} hat delta max: `{float(summary[delta_key]):.6f}`")
        if rel_key in summary:
            lines.append(f"- {pretty.title()} true rel. error final: `{float(summary[rel_key]):.6f}`")
    if "staged_seed_drive_resistance_absolute" in summary:
        lines.append(
            f"- Staged seed drive resistance used in this case: `{float(summary['staged_seed_drive_resistance_absolute']):.6f}`"
        )
    if "staged_seed_source_keys" in summary:
        lines.append(
            "- Staged seed source cases: "
            + ", ".join(f"`{str(key)}`" for key in summary["staged_seed_source_keys"])
        )
    return lines


def _markdown_for_report_trojnacki(
    *,
    controller_name: str,
    dt: float,
    duration_override: float | None,
    cases: list[dict[str, object]],
) -> str:
    controller_label = controller_display_name_trojnacki(controller_name)
    is_identification_report = bool(cases) and all(
        _is_identification_case_key_trojnacki(str(case["key"])) for case in cases
    )
    lines = [
        f"# {controller_label} Trojnacki Closed-Loop Report",
        "",
        f"Controller analyzed: `{controller_name}`.",
        "",
        (
            "This report validates the Trojnacki identification-oriented adaptive branch on dedicated excitation scenarios using the full-order ScoutMini plant implementation. "
            "The electrical identification is staged: PC1 primarily drives `R_d` while keeping a weak secondary coupling into `k_e n_d`; PC2 then uses the resulting `R_d` seed while primarily driving `k_e n_d`."
            if is_identification_report
            else "This report validates the Trojnacki closed-loop branch on posture, trajectory tracking, and path-following tasks using the full-order ScoutMini plant implementation."
        ),
        "",
        f"Sampling step used in all runs: `dt = {dt:.6f} s`.",
    ]
    if duration_override is not None:
        lines.append(f"Duration override applied to every case: `T = {duration_override:.6f} s`.")
    has_parameter_estimation_figures = any(
        any("06_parameter_estimation_trojnacki.png" in figure for figure in case["key_figures"])
        for case in cases
    )
    lines.extend(
        [
            "",
            "## How to read the figures",
            "",
            (
                "- `01`: bench excitation overview: current tracking, wheel-speed response, and voltage activity."
                if is_identification_report
                else "- `01`: planar path in the world frame."
            ),
            (
                "- `02`: electrical tracking errors and current-rate dynamics on the wheel-drive bench."
                if is_identification_report
                else "- `02`: pose/body tracking errors and commanded body motion."
            ),
            "- `03`: wheel-speed tracking and wheel-speed errors.",
            "- `04`: voltage, torque, and current activity.",
            (
                "- `05`: identification residuals, regressor strength, and gate/projection health."
                if is_identification_report
                else "- `05`: slip and solver health indicators."
            ),
        ]
    )
    if has_parameter_estimation_figures:
        lines.append(
            "- `06`: adaptive parameter estimates, with initial/true values, `||parameter_dot||`, and gate/projection activity."
        )
    lines.extend(
        [
            "",
            "## Cases",
            "",
        ]
    )

    for case in cases:
        lines.append(f"### {case['title']}")
        lines.append("")
        lines.append(f"- Scenario file: `{case['scenario_file']}`")
        lines.append(f"- Objective: {case['objective']}")
        lines.extend(_case_metric_lines_trojnacki(case))
        if case["note"]:
            lines.append(f"- Note: {case['note']}")
        lines.append("- Key figures:")
        for figure in case["key_figures"]:
            lines.append(f"  - `{figure}`")
        lines.append("")

    lines.extend(
        [
            "## Recommended reading",
            "",
            (
                "- Read the PC1 cases as the main R_d-oriented excitation family, and the PC2 cases as the main back-EMF-oriented excitation family."
                if is_identification_report
                else "- Use `posture` to discuss terminal regulation and low-speed behavior."
            ),
            (
                "- On identification reports, prioritize the relative parameter-error metrics and `||parameter_dot||` over pure pose RMS."
                if is_identification_report
                else "- Use `straight`, `circle`, and `figure8` to discuss trajectory tracking quality and wheel-level effort."
            ),
            (
                "- Use the low-speed reversal vs high-speed multisine pairing to contrast more current-biased and more speed-biased electrical excitation."
                if is_identification_report
                else "- Use `track_circle` and `track_figure8` to discuss geometric path behavior separately from pure timing-dependent pose metrics."
            ),
            "- When comparing controllers, read `slip_ratio_peak`, `solver_converged_fraction`, and wheel tracking together with global pose/path metrics.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report_trojnacki(
    out_root: str,
    *,
    controller_name: str = "joint_pd_trojnacki",
    dt: float = 0.005,
    gains_file: str = "",
    case_keys: set[str] | None = None,
    duration_override: float | None = None,
) -> dict[str, object]:
    if controller_name not in CONTROLLERS_TROJNACKI:
        raise ValueError(f"Unknown Trojnacki controller: {controller_name}")
    if str(gains_file).strip() == "":
        gains_file = default_trojnacki_gains_file()
    controller_gains = load_trojnacki_gains_profile(gains_file, controller_name, strict=True)

    out_path = Path(out_root)
    out_path.mkdir(parents=True, exist_ok=True)

    selected_cases = _select_cases_trojnacki(controller_name, case_keys)
    if not selected_cases:
        raise ValueError("No Trojnacki report cases selected")

    case_summaries: list[dict[str, object]] = []
    staged_seed_drive_resistance: float | None = None
    staged_seed_drive_resistance_raw: float | None = None
    staged_seed_source_keys: list[str] = []

    identification_stage_active = _controller_supports_identification_cases_trojnacki(controller_name) and any(
        _is_identification_pc1_case(case) or _is_identification_pc2_case(case) for case in selected_cases
    )

    if identification_stage_active:
        selected_pc1_cases = [case for case in selected_cases if _is_identification_pc1_case(case)]
        selected_pc2_cases = [case for case in selected_cases if _is_identification_pc2_case(case)]
        selected_standard_cases = [
            case for case in selected_cases if not (_is_identification_pc1_case(case) or _is_identification_pc2_case(case))
        ]
        seed_pc1_cases = selected_pc1_cases if selected_pc1_cases else [
            case for case in _identification_cases_trojnacki() if _is_identification_pc1_case(case)
        ]

        summary_by_key: dict[str, dict[str, object]] = {}
        stage1_estimates: list[float] = []
        stage1_nominals: list[float] = []

        for case in seed_pc1_cases:
            case_dir = out_path / case.key
            result = run_closed_loop_trojnacki(
                controller_name=controller_name,
                scenario_file=str(case.scenario_file),
                duration=duration_override,
                dt=dt,
                gains_file=gains_file,
                gains_profile=case.gains_profile,
            )
            estimate = _final_drive_resistance_hat_from_result(result)
            if estimate is not None and np.isfinite(estimate):
                stage1_estimates.append(float(estimate))
                staged_seed_source_keys.append(case.key)
            nominal = _drive_resistance_nominal_from_result(result)
            if nominal is not None and np.isfinite(nominal):
                stage1_nominals.append(float(nominal))
            if case.key in {selected_case.key for selected_case in selected_cases}:
                plot_result_trojnacki(result, controller_name, str(case_dir))
                write_simulation_result_artifact_trojnacki(result, case_dir)
                summary = _summarize_case_trojnacki(result, case, case_dir, out_path)
                summary_by_key[case.key] = summary

        if stage1_estimates:
            staged_seed_drive_resistance_raw = float(np.median(np.asarray(stage1_estimates, dtype=float)))
            staged_seed_drive_resistance = staged_seed_drive_resistance_raw
            if stage1_nominals:
                nominal_drive_resistance = float(np.median(np.asarray(stage1_nominals, dtype=float)))
                stage2_seed_min_scale = float(controller_gains.get("identification_stage2_drive_seed_min_scale", 0.75))
                stage2_seed_max_scale = float(controller_gains.get("identification_stage2_drive_seed_max_scale", 0.95))
                lower = max(stage2_seed_min_scale * nominal_drive_resistance, 1.0e-9)
                upper = max(stage2_seed_max_scale * nominal_drive_resistance, lower)
                staged_seed_drive_resistance = float(
                    np.clip(staged_seed_drive_resistance_raw, lower, upper)
                )

        for case in selected_pc2_cases:
            case_dir = out_path / case.key
            gains_override: dict[str, object] | None = None
            if staged_seed_drive_resistance is not None:
                gains_override = {
                    "staged_seed_drive_resistance_absolute": staged_seed_drive_resistance,
                }
            result = run_closed_loop_trojnacki(
                controller_name=controller_name,
                scenario_file=str(case.scenario_file),
                duration=duration_override,
                dt=dt,
                gains_file=gains_file,
                gains_profile=case.gains_profile,
                gains_override=gains_override,
            )
            plot_result_trojnacki(result, controller_name, str(case_dir))
            write_simulation_result_artifact_trojnacki(result, case_dir)
            summary = _summarize_case_trojnacki(result, case, case_dir, out_path)
            if staged_seed_drive_resistance is not None:
                summary["summary"]["staged_seed_drive_resistance_absolute"] = float(staged_seed_drive_resistance)
                if staged_seed_drive_resistance_raw is not None:
                    summary["summary"]["staged_seed_drive_resistance_raw_absolute"] = float(
                        staged_seed_drive_resistance_raw
                    )
                summary["summary"]["staged_seed_source_keys"] = list(staged_seed_source_keys)
            summary_by_key[case.key] = summary

        for case in selected_standard_cases:
            case_dir = out_path / case.key
            result = run_closed_loop_trojnacki(
                controller_name=controller_name,
                scenario_file=str(case.scenario_file),
                duration=duration_override,
                dt=dt,
                gains_file=gains_file,
                gains_profile=case.gains_profile,
            )
            plot_result_trojnacki(result, controller_name, str(case_dir))
            write_simulation_result_artifact_trojnacki(result, case_dir)
            summary_by_key[case.key] = _summarize_case_trojnacki(result, case, case_dir, out_path)

        case_summaries = [summary_by_key[case.key] for case in selected_cases]
    else:
        for case in selected_cases:
            case_dir = out_path / case.key
            result = run_closed_loop_trojnacki(
                controller_name=controller_name,
                scenario_file=str(case.scenario_file),
                duration=duration_override,
                dt=dt,
                gains_file=gains_file,
                gains_profile=case.gains_profile,
            )
            plot_result_trojnacki(result, controller_name, str(case_dir))
            write_simulation_result_artifact_trojnacki(result, case_dir)
            case_summaries.append(_summarize_case_trojnacki(result, case, case_dir, out_path))

    manifest: dict[str, object] = {
        "controller": controller_name,
        "controller_label": controller_display_name_trojnacki(controller_name),
        "dt": float(dt),
        "gains_file": gains_file,
        "duration_override": duration_override,
        "cases": case_summaries,
    }
    if identification_stage_active and staged_seed_drive_resistance is not None:
        manifest["staged_seed_drive_resistance_absolute"] = float(staged_seed_drive_resistance)
        if staged_seed_drive_resistance_raw is not None:
            manifest["staged_seed_drive_resistance_raw_absolute"] = float(staged_seed_drive_resistance_raw)
        manifest["staged_seed_source_keys"] = list(staged_seed_source_keys)
    report_json = out_path / "closed_loop_report_trojnacki.json"
    report_md = out_path / "closed_loop_report_trojnacki.md"
    report_json.write_text(json.dumps(json_ready_trojnacki(manifest), indent=2, allow_nan=False), encoding="utf-8")
    report_md.write_text(
        _markdown_for_report_trojnacki(
            controller_name=controller_name,
            dt=dt,
            duration_override=duration_override,
            cases=case_summaries,
        ),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", choices=sorted(CONTROLLERS_TROJNACKI), default="joint_pd_trojnacki")
    parser.add_argument("--out-root", default="analysis_out/closed_loop_report_trojnacki")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--gains-file", default="")
    parser.add_argument("--duration-override", type=float, default=None)
    parser.add_argument("--case-key", action="append", default=[])
    args = parser.parse_args()

    manifest = build_report_trojnacki(
        args.out_root,
        controller_name=args.controller,
        dt=args.dt,
        gains_file=args.gains_file,
        case_keys=set(args.case_key) if args.case_key else None,
        duration_override=args.duration_override,
    )
    print(
        json.dumps(
            {
                "out_root": args.out_root,
                "controller": args.controller,
                "num_cases": len(manifest["cases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
