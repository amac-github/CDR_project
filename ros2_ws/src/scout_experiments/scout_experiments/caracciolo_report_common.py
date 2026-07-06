# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Shared definitions for Caracciolo experiment reports.

This module collects the canonical controller labels, case definitions,
serialization helpers, and model-scaling utilities reused by the large family
of Caracciolo report scripts.  It is the place where experiment taxonomy and
filesystem conventions are kept consistent across nominal, structural,
identification, and real-rover studies.
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from scout_experiments.simulation_engine_caracciolo import SimulationResult
from scout_model_caracciolo.config import CaraccioloConfig, load_config

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:  # pragma: no cover
    get_package_share_directory = None


CONTROLLER_LABELS = {
    "joint_pd_caracciolo": "Joint PD",
    "computed_torque_caracciolo": "Computed torque",
    "backstepping_caracciolo": "Backstepping",
    "adaptive_backstepping_caracciolo": "Adaptive backstepping",
    "adaptive_backstepping_caracciolo_tracking": "Adaptive backstepping (tracking)",
    "adaptive_backstepping_caracciolo_identification": "Adaptive backstepping (identification)",
    "feedback_linearization_caracciolo": "Feedback linearization",
}

CONTROLLER_REPORT_DIRS = {
    "joint_pd_caracciolo": "joint_pd_report",
    "computed_torque_caracciolo": "computed_torque_report",
    "backstepping_caracciolo": "backstepping_report",
    "adaptive_backstepping_caracciolo": "adaptive_report",
    "adaptive_backstepping_caracciolo_tracking": "adaptive_report",
    "adaptive_backstepping_caracciolo_identification": "adaptive_report",
    "feedback_linearization_caracciolo": "feedback_linearization_report",
}

ALL_CONTROLLERS = (
    "joint_pd_caracciolo",
    "computed_torque_caracciolo",
    "backstepping_caracciolo",
    "adaptive_backstepping_caracciolo",
    "feedback_linearization_caracciolo",
)

REDUCED_CONTROLLERS = tuple(name for name in ALL_CONTROLLERS if "feedback_linearization" not in name)


@dataclass(frozen=True)
class ParameterProfile:
    """Compact description of the physical mismatch injected into a run."""

    mass_scale: float = 1.0
    inertia_scale: float = 1.0
    terrain_mu: float = 0.0
    terrain_f_r: float = 0.0

    @property
    def is_nominal(self) -> bool:
        """Return ``True`` when the profile matches the unperturbed plant."""
        return (
            np.isclose(self.mass_scale, 1.0)
            and np.isclose(self.inertia_scale, 1.0)
            and np.isclose(self.terrain_mu, 0.0)
            and np.isclose(self.terrain_f_r, 0.0)
        )


@dataclass(frozen=True)
class ReportCase:
    """Metadata bundle for one report scenario/controller comparison case."""

    key: str
    family: str
    title: str
    scenario_file: Path
    controllers: tuple[str, ...]
    objective: str
    structural_channel: str
    excitation_class: str
    primary_metric_key: str
    primary_metric_label: str
    parameter_profile: ParameterProfile = ParameterProfile()
    note: str = ""


def scenario_config_dir() -> Path:
    """Locate the deterministic scenario directory used by Caracciolo reports."""
    if get_package_share_directory is not None:
        try:
            share_path = Path(get_package_share_directory("scout_scenarios")) / "config"
            if (share_path / "posture.yaml").exists():
                return share_path
        except Exception:  # pragma: no cover
            pass

    source_path = Path(__file__).resolve().parents[2] / "scout_scenarios" / "config"
    if (source_path / "posture.yaml").exists():
        return source_path
    raise FileNotFoundError("unable to locate deterministic scout_scenarios/config directory")


def default_structural_report_cases() -> list[ReportCase]:
    """Return the canonical set of Caracciolo structural-control cases."""
    config_dir = scenario_config_dir()
    return [
        ReportCase(
            key="A10_nominal_posture",
            family="A_nominal",
            title="Nominal posture baseline",
            scenario_file=config_dir / "posture.yaml",
            controllers=ALL_CONTROLLERS,
            objective="Nominal setpoint posture regulation baseline for all Caracciolo controllers.",
            structural_channel="Y3/Z baseline",
            excitation_class="nominal",
            primary_metric_key="posture_final_position_error",
            primary_metric_label="final position error [m]",
            note="Use together with posture yaw error; this is the clean baseline proving that every controller closes the task nominally.",
        ),
        ReportCase(
            key="A20_nominal_figure8",
            family="A_nominal",
            title="Nominal trajectory baseline",
            scenario_file=config_dir / "figure8.yaml",
            controllers=ALL_CONTROLLERS,
            objective="Nominal figure-8 trajectory tracking baseline for all Caracciolo controllers.",
            structural_channel="Y3/Z baseline",
            excitation_class="nominal",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="This is the nominal moving-task baseline before adding any model mismatch.",
        ),
        ReportCase(
            key="A30_nominal_track_figure8",
            family="A_nominal",
            title="Nominal path-following baseline",
            scenario_file=config_dir / "track_figure8.yaml",
            controllers=ALL_CONTROLLERS,
            objective="Nominal figure-8 path-following baseline for all Caracciolo controllers.",
            structural_channel="Y3/Z baseline",
            excitation_class="nominal",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
            note="This is the nominal off-path path-following baseline.",
        ),
        ReportCase(
            key="B10_pc1_poor_straight",
            family="B_pc1_poor",
            title="PC1 poor excitation under inertial mismatch",
            scenario_file=config_dir / "straight_accel_decel.yaml",
            controllers=REDUCED_CONTROLLERS,
            objective="Reduced-model controllers under wrong inertial parameters and common-mode dominant excitation.",
            structural_channel="PC1",
            excitation_class="poor",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            parameter_profile=ParameterProfile(mass_scale=1.30, inertia_scale=1.60),
            note="Structural negative control: PC1 common-mode excitation does not close the two-parameter inertial regression.",
        ),
        ReportCase(
            key="C10_pc1_rich_figure8",
            family="C_pc1_rich",
            title="PC1 rich excitation under inertial mismatch",
            scenario_file=config_dir / "figure8.yaml",
            controllers=REDUCED_CONTROLLERS,
            objective="Reduced-model controllers under the same inertial mismatch but with a richer rover-level motion proxy inspired by the structural excitation study.",
            structural_channel="PC1",
            excitation_class="rich",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            parameter_profile=ParameterProfile(mass_scale=1.30, inertia_scale=1.60),
            note="Rover-level proxy only: the official PC1 identification-success cases are the dedicated differential/combined/chirp excitation scenarios from the structural block, not this figure-8 controller task.",
        ),
        ReportCase(
            key="D10_pc2_poor_straight",
            family="D_pc2_poor",
            title="PC2 poor excitation under terrain mismatch",
            scenario_file=config_dir / "straight_accel_decel.yaml",
            controllers=REDUCED_CONTROLLERS,
            objective="Reduced-model controllers under longitudinal/lateral terrain mismatch with weak joint terrain excitation.",
            structural_channel="PC2",
            excitation_class="poor",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            parameter_profile=ParameterProfile(terrain_mu=0.15, terrain_f_r=0.03),
            note="Structural negative control: common-mode terrain excitation is poor for joint PC2 closure.",
        ),
        ReportCase(
            key="E10_pc2_rich_track_figure8",
            family="E_pc2_rich",
            title="PC2 rich excitation under terrain mismatch",
            scenario_file=config_dir / "track_figure8.yaml",
            controllers=REDUCED_CONTROLLERS,
            objective="Reduced-model controllers under the same terrain mismatch but with a richer rover-level path proxy inspired by the structural excitation study.",
            structural_channel="PC2",
            excitation_class="rich",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
            parameter_profile=ParameterProfile(terrain_mu=0.15, terrain_f_r=0.03),
            note="Rover-level proxy only: the official PC2 identification-success cases are the dedicated combined/chirp/turning-combined excitation scenarios from the structural block, not this closed-loop track-figure8 task.",
        ),
        ReportCase(
            key="F10_fl_posture_low_speed",
            family="F_fl_structural",
            title="FL posture near low-speed structural delicacy",
            scenario_file=config_dir / "posture.yaml",
            controllers=("feedback_linearization_caracciolo",),
            objective="Read the feedback-linearization branch at low speed and near the terminal goal, where validity and supervision are structurally delicate.",
            structural_channel="Z / validity / low-speed",
            excitation_class="structural_low_speed",
            primary_metric_key="posture_final_position_error",
            primary_metric_label="final position error [m]",
            note="This is the key posture case for explaining why the FL branch needs explicit supervision near low-speed terminal configurations.",
        ),
        ReportCase(
            key="F20_fl_circle_nominal",
            family="F_fl_structural",
            title="FL circle in a well-conditioned region",
            scenario_file=config_dir / "circle.yaml",
            controllers=("feedback_linearization_caracciolo",),
            objective="Positive-control FL case in a smooth, well-conditioned moving regime.",
            structural_channel="Z / validity / conditioned region",
            excitation_class="structural_positive_control",
            primary_metric_key="pose_rms",
            primary_metric_label="pose RMS [m]",
            note="This is the clean contrast case: when the decoupling stays well-conditioned, the FL branch should look almost ideal.",
        ),
        ReportCase(
            key="F30_fl_track_figure8_governed",
            family="F_fl_structural",
            title="FL figure-8 path with governor and validity diagnostics",
            scenario_file=config_dir / "track_figure8.yaml",
            controllers=("feedback_linearization_caracciolo",),
            objective="Read the FL branch on a richer geometric path where governor scaling and conditioning become part of the story.",
            structural_channel="Z / validity / governed path",
            excitation_class="structural_governed_dynamic",
            primary_metric_key="path_distance_rms",
            primary_metric_label="path distance RMS [m]",
            note="This is the main dynamic FL structural case: the task is still tracked well, but the diagnostics show where geometry becomes delicate.",
        ),
    ]


def json_ready(value: Any) -> Any:
    """Recursively convert numpy-rich payloads into strict JSON primitives."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON artifact generated by an experiment script."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_simulation_result_artifact(result: SimulationResult, out_dir: Path) -> Path:
    """Persist a Caracciolo closed-loop result using the canonical artifact name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "simulation_result.json"
    artifact_path.write_text(
        json.dumps(json_ready(result.to_serializable()), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return artifact_path


def load_simulation_result_artifact(path: Path) -> SimulationResult:
    """Reconstruct a ``SimulationResult`` instance from a saved JSON artifact."""
    payload = load_json(path)
    return SimulationResult(
        time=np.asarray(payload["time"], dtype=float),
        state=np.asarray(payload["state"], dtype=float),
        reference={key: np.asarray(value, dtype=float) for key, value in payload["reference"].items()},
        control={key: np.asarray(value, dtype=float) for key, value in payload["control"].items()},
        signals={key: np.asarray(value, dtype=float) for key, value in payload["signals"].items()},
        diagnostics={key: np.asarray(value, dtype=float) for key, value in payload["diagnostics"].items()},
        summary={str(key): float(value) if value is not None else float("nan") for key, value in payload["summary"].items()},
    )


def nominal_controller_run_dir(controller_name: str, *, reports_root: Path, case_key: str) -> Path:
    """Return the canonical directory for one controller/case report artifact."""
    if controller_name not in CONTROLLER_REPORT_DIRS:
        raise KeyError(f"unsupported Caracciolo controller report root for {controller_name!r}")
    return reports_root / CONTROLLER_REPORT_DIRS[controller_name] / case_key


def load_caracciolo_structural_summary(structural_root: Path) -> dict[str, Any]:
    """Reduce detailed structural-analysis outputs to report-ready highlights.

    The structural-analysis package emits multiple JSON reports for
    accessibility, observability, identifiability, zero dynamics, Gramian
    metrics, and controllability.  This helper extracts only the quantities
    reused repeatedly in experiment reports, so controller-focused scripts can
    reason about structural facts without each one reimplementing the same
    parsing logic.
    """
    obs_z = load_json(structural_root / "caracciolo_observability_Z.json")
    obs_y3 = load_json(structural_root / "caracciolo_observability_Y3.json")
    access = load_json(structural_root / "caracciolo_accessibility_depth_sweep.json")
    pc1_exc = load_json(structural_root / "caracciolo_identifiability_PC1_excitation.json")
    pc1_val = load_json(structural_root / "caracciolo_identifiability_PC1_estimator_validation.json")
    pc2_exc = load_json(structural_root / "caracciolo_identifiability_PC2_excitation.json")
    pc2_val = load_json(structural_root / "caracciolo_identifiability_PC2_estimator_validation.json")
    zero_dynamics_path = structural_root / "caracciolo_zero_dynamics_report.json"
    gramian_path = structural_root / "caracciolo_observability_gramian_report.json"
    controllability_path = structural_root / "caracciolo_controllability_report.json"

    def _obs_entry(report: dict[str, Any], point_name: str, output_key: str) -> dict[str, Any]:
        point = report[point_name][output_key]
        validity = report[point_name]["validity"]
        return {
            "nonlinear_rank": int(point["nonlinear_rank"]),
            "linearized_rank": int(point["linearized_rank"]),
            "nonlinear_condition": float(point["nonlinear_metrics"]["condition_number"]),
            "linearized_condition": float(point["linearized_metrics"]["condition_number"]),
            "eta1_abs": float(validity["eta1_abs"]),
            "decoupling_condition": float(validity["decoupling_condition_number"]),
        }

    accessibility_points = {
        point_name: {
            "closure_reached": bool(access[point_name]["closure_reached"]),
            "final_rank": int(access[point_name]["depth_4"]["accessibility_rank"]),
        }
        for point_name in ("rest", "straight_cruise", "turn_cruise", "near_singularity")
    }

    summary: dict[str, Any] = {
        "accessibility": accessibility_points,
        "observability_y3": {
            point_name: _obs_entry(obs_y3, point_name, "Y3")
            for point_name in ("rest", "straight_cruise", "turn_cruise", "near_singularity")
        },
        "observability_z": {
            point_name: _obs_entry(obs_z, point_name, "Z")
            for point_name in ("rest", "straight_cruise", "turn_cruise", "near_singularity")
        },
        "pc1": {
            "excitation_candidates": list(pc1_exc["excitation_candidates"]),
            "identification_success_candidates": list(pc1_val["identification_success_candidates"]),
            "best_final_error_scenario": pc1_val["best_final_error_scenario"],
            "negative_control_final_error": float(
                pc1_val["scenarios"]["common_mode_multisine"]["final_error_norm"]
            ),
        },
        "pc2": {
            "excitation_candidates": list(pc2_exc["excitation_candidates"]),
            "identification_success_candidates": list(pc2_val["identification_success_candidates"]),
            "best_final_error_scenario": pc2_val["best_final_error_scenario"],
            "negative_control_final_error": float(
                pc2_val["scenarios"]["common_mode_multisine"]["final_error_norm"]
            ),
        },
    }
    if zero_dynamics_path.exists():
        zero_payload = load_json(zero_dynamics_path)
        zero_report = zero_payload.get("report", zero_payload)
        summary["zero_dynamics"] = {
            point_name: {
                "relative_degree_defined": bool(zero_report[point_name]["relative_degree"]["relative_degree_defined"]),
                "relative_degree_vector": list(zero_report[point_name]["relative_degree"]["relative_degree_vector"]),
                "zero_dynamics_dimension": (
                    None
                    if zero_report[point_name]["zero_dynamics_dimension"] is None
                    else int(zero_report[point_name]["zero_dynamics_dimension"])
                ),
                "formal_zero_manifold_valid": bool(zero_report[point_name]["formal_zero_manifold_validity"]["valid"]),
                "verdict": str(zero_report[point_name]["verdict"]),
            }
            for point_name in ("rest", "straight_cruise", "turn_cruise", "near_singularity")
        }
    if gramian_path.exists():
        gramian_payload = load_json(gramian_path)
        gramian_cases = list(gramian_payload.get("cases", []))
        best_case_by_output: dict[str, Any] = {}
        for output_key in ("Y1", "Y2", "Y3", "Z"):
            candidates = [
                (
                    case["key"],
                    case["title"],
                    float(case["outputs"][output_key]["gramian_lambda_min"]),
                    int(case["outputs"][output_key]["gramian_rank"]),
                )
                for case in gramian_cases
                if output_key in case.get("outputs", {})
            ]
            if candidates:
                best = max(candidates, key=lambda item: item[2])
                best_case_by_output[output_key] = {
                    "case_key": best[0],
                    "case_title": best[1],
                    "lambda_min": best[2],
                    "rank": best[3],
                }
        summary["observability_gramian"] = {
            "cases": gramian_cases,
            "best_case_by_output": best_case_by_output,
        }
    if controllability_path.exists():
        controllability_payload = load_json(controllability_path)
        controllability_report = controllability_payload.get("report", controllability_payload)
        summary["controllability"] = {
            point_name: {
                "strong_accessibility_rank": int(controllability_report[point_name]["strong_accessibility_rank"]),
                "accessibility_rank": int(controllability_report[point_name]["accessibility_rank"]),
                "linearized_reachability_rank": int(controllability_report[point_name]["linearized_reachability_rank"]),
                "is_zero_input_equilibrium": bool(controllability_report[point_name]["is_zero_input_equilibrium"]),
                "local_weak_controllability_verdict": str(controllability_report[point_name]["local_weak_controllability_verdict"]),
            }
            for point_name in ("rest", "straight_cruise", "turn_cruise", "near_singularity")
        }
    return summary


def scaled_caracciolo_config(
    base: CaraccioloConfig,
    *,
    mass_scale: float = 1.0,
    inertia_scale: float = 1.0,
) -> CaraccioloConfig:
    vehicle = replace(
        base.vehicle,
        mass=float(base.vehicle.mass) * float(mass_scale),
        inertia_z=float(base.vehicle.inertia_z) * float(inertia_scale),
    )
    return replace(
        base,
        vehicle=vehicle,
        physical=replace(
            base.physical,
            mass=float(vehicle.mass),
            inertia_z=float(vehicle.inertia_z),
        ),
    )


def controller_display_name(controller_name: str) -> str:
    if controller_name in CONTROLLER_LABELS:
        return CONTROLLER_LABELS[controller_name]
    return controller_name


def family_heading(family: str) -> str:
    headings = {
        "A_nominal": "Family A: nominal baseline",
        "B_pc1_poor": "Family B: PC1 poor excitation",
        "C_pc1_rich": "Family C: PC1 rich excitation",
        "D_pc2_poor": "Family D: PC2 poor excitation",
        "E_pc2_rich": "Family E: PC2 rich excitation",
        "F_fl_structural": "Family F: feedback-linearization structural reading",
    }
    if family in headings:
        return headings[family]
    return family


def model_kwargs_from_parameter_profile(
    parameter_profile: ParameterProfile,
    nominal_config: CaraccioloConfig,
) -> dict[str, Any]:
    plant_config = scaled_caracciolo_config(
        nominal_config,
        mass_scale=parameter_profile.mass_scale,
        inertia_scale=parameter_profile.inertia_scale,
    )
    return {
        "config": nominal_config,
        "plant_config": plant_config,
        "terrain_mu": parameter_profile.terrain_mu,
        "terrain_f_r": parameter_profile.terrain_f_r,
    }


def case_model_kwargs(
    case: ReportCase,
    controller_name: str,
    nominal_config: CaraccioloConfig,
) -> dict[str, Any]:
    del controller_name
    return model_kwargs_from_parameter_profile(case.parameter_profile, nominal_config)


def metric_value(summary: dict[str, Any], metric_key: str) -> float:
    if metric_key not in summary:
        raise KeyError(f"missing required metric '{metric_key}' in summary")
    value = summary[metric_key]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def report_case_dict(case: ReportCase) -> dict[str, Any]:
    return {
        "key": case.key,
        "family": case.family,
        "title": case.title,
        "scenario_name": case.scenario_file.stem,
        "scenario_file": str(case.scenario_file),
        "objective": case.objective,
        "structural_channel": case.structural_channel,
        "excitation_class": case.excitation_class,
        "primary_metric_key": case.primary_metric_key,
        "primary_metric_label": case.primary_metric_label,
        "parameter_profile": json_ready(asdict(case.parameter_profile)),
        "note": case.note,
        "runs": [],
    }
