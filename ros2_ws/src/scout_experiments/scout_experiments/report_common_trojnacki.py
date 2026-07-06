# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Shared helpers for Trojnacki experiment reports.

This module centralizes labels, report-directory conventions, JSON
serialization helpers, and the structural-summary reduction used by the
Trojnacki reporting scripts.  Keeping these conventions in one place avoids
repeating the same filesystem and formatting logic across multiple reports.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from scout_experiments.simulation_engine_trojnacki import SimulationResultTrojnacki

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:  # pragma: no cover
    get_package_share_directory = None


CONTROLLER_LABELS_TROJNACKI = {
    "joint_pd_trojnacki": "Joint PD",
    "computed_torque_trojnacki": "Computed torque",
    "backstepping_trojnacki": "Backstepping",
    "adaptive_backstepping_trojnacki": "Adaptive backstepping",
}

CONTROLLER_REPORT_DIRS_TROJNACKI = {
    "joint_pd_trojnacki": "joint_pd",
    "computed_torque_trojnacki": "computed_torque",
    "backstepping_trojnacki": "backstepping",
    "adaptive_backstepping_trojnacki": "adaptive_backstepping",
}

TRACKING_CASE_ORDER_TROJNACKI = (
    "10_posture",
    "20_straight",
    "40_circle",
    "50_figure8",
    "60_track_circle",
    "65_track_figure8",
)

IDENTIFICATION_CASE_ORDER_TROJNACKI = (
    "10_pc1_common_reversal",
    "20_pc1_differential_reversal",
    "30_pc2_highspeed_multisine",
    "40_pc2_highspeed_broadband",
)


def scenario_config_dir_trojnacki() -> Path:
    """Locate the deterministic scenario directory used by Trojnacki reports."""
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
    raise FileNotFoundError("unable to locate deterministic scout_scenarios/config directory for Trojnacki reports")


def controller_display_name_trojnacki(controller_name: str) -> str:
    """Map internal controller ids to report-friendly display names."""
    return CONTROLLER_LABELS_TROJNACKI.get(controller_name, controller_name)


def load_json_trojnacki(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON artifact produced by an experiment or report script."""
    return json.loads(path.read_text(encoding="utf-8"))


def json_ready_trojnacki(value: Any) -> Any:
    """Recursively convert numpy-heavy payloads into strict JSON primitives."""
    if isinstance(value, dict):
        return {str(key): json_ready_trojnacki(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready_trojnacki(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_ready_trojnacki(value.tolist())
    if isinstance(value, np.generic):
        return json_ready_trojnacki(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def write_simulation_result_artifact_trojnacki(result: SimulationResultTrojnacki, out_dir: Path) -> Path:
    """Persist a Trojnacki simulation result in the canonical JSON format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "simulation_result_trojnacki.json"
    artifact_path.write_text(
        json.dumps(json_ready_trojnacki(result.to_serializable()), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return artifact_path


def nominal_controller_report_dir_trojnacki(controller_name: str, *, reports_root: Path) -> Path:
    """Return the standard output directory for a Trojnacki controller family."""
    if controller_name not in CONTROLLER_REPORT_DIRS_TROJNACKI:
        raise KeyError(f"unsupported Trojnacki controller report root for {controller_name!r}")
    return reports_root / CONTROLLER_REPORT_DIRS_TROJNACKI[controller_name]


def load_trojnacki_structural_summary(structural_root: Path) -> dict[str, Any]:
    """Compress detailed structural-analysis artifacts into report-ready data.

    The full structural-analysis package emits several JSON reports for
    identifiability, accessibility, and observability.  Trojnacki experiment
    reports only need a compact bridge summary, so this helper extracts the
    ranks, conditioning indicators, and interpretation notes that are directly
    useful when comparing controller behavior against structural properties.
    """
    ident = load_json_trojnacki(structural_root / "trojnacki_identifiability_local_precheck.json")
    access = load_json_trojnacki(structural_root / "trojnacki_accessibility.json")
    obs_i = load_json_trojnacki(structural_root / "trojnacki_observability_I.json")
    obs_w = load_json_trojnacki(structural_root / "trojnacki_observability_W.json")
    obs_z = load_json_trojnacki(structural_root / "trojnacki_observability_Z.json")

    ident_windows: dict[str, Any] = {}
    for window_key, payload in ident["windows"].items():
        metrics = payload["metrics"]
        ident_windows[window_key] = {
            "rank": int(payload["rank"]),
            "dominant_parameter": str(payload["dominant_parameter"]),
            "condition_number": float(metrics["condition_number"]),
            "sigma_min": float(metrics["sigma_min"]),
            "lambda_min": float(metrics["lambda_min"]),
            "column_norms": [float(value) for value in metrics["column_norms"]],
        }

    observability_reports = {
        "I": obs_i,
        "W": obs_w,
        "Z": obs_z,
    }
    observability_summary: dict[str, Any] = {}
    for output_key, report in observability_reports.items():
        output_summary: dict[str, Any] = {}
        for point_name, payload in report.items():
            if point_name == "__meta__":
                continue
            output_payload = payload[output_key]
            output_summary[point_name] = {
                "nonlinear_rank": int(output_payload["nonlinear_rank"]),
                "linearized_rank": int(output_payload["linearized_rank"]),
                "nonlinear_condition_number": float(output_payload["nonlinear_metrics"]["condition_number"]),
                "linearized_condition_number": float(output_payload["linearized_metrics"]["condition_number"]),
            }
        observability_summary[output_key] = output_summary

    accessibility_summary: dict[str, Any] = {}
    for point_name, payload in access.items():
        if point_name == "__meta__":
            continue
        accessibility_summary[point_name] = {
            "rank": int(payload["accessibility_rank"]),
            "linearized_rank": int(payload["linearized_rank"]),
            "condition_number": float(payload["accessibility_metrics"]["condition_number"]),
            "isotropy_index": float(payload["accessibility_metrics"]["isotropy_index"]),
            "linearized_condition_number": float(payload["linearized_metrics"]["condition_number"]),
        }

    return {
        "analysis_scope": "Trojnacki structural-control bridge summary",
        "model_name": "trojnacki",
        "control_scope": "full_order_rover_closed_loop",
        "structural_scope": "reduced_wheel_drive_subsystem",
        "structural_parameter_group": list(ident["parameter_group"]),
        "true_theta": [float(value) for value in ident["true_theta"]],
        "known_parameter_assumptions": list(ident["known_parameter_assumptions"]),
        "identifiability": {
            "best_window": str(ident["best_window"]),
            "identifiable_window_candidates": list(ident["identifiable_window_candidates"]),
            "window_role_map": dict(ident["window_role_map"]),
            "windows": ident_windows,
            "structural_parameter_rank_note": str(ident["structural_parameter_rank_note"]),
        },
        "observability": observability_summary,
        "accessibility": accessibility_summary,
        "interpretation_notes": [
            "Trojnacki control results refer to the full-order plant, while structural results refer only to the wheel-drive subsystem used by the adaptive electrical update law.",
            "Accessibility and observability are almost invariant in the reduced subsystem; the main anisotropy lives in parameter identifiability across current-rich, speed-rich, and mixed-excitation windows.",
            "The reduced structural model is not a replacement for the full plant: it is the physically coherent subsystem where the adaptive electrical parameters [R_d, k_e*n_d] are defined and can be excited.",
        ],
    }


__all__ = [
    "CONTROLLER_LABELS_TROJNACKI",
    "CONTROLLER_REPORT_DIRS_TROJNACKI",
    "IDENTIFICATION_CASE_ORDER_TROJNACKI",
    "TRACKING_CASE_ORDER_TROJNACKI",
    "controller_display_name_trojnacki",
    "json_ready_trojnacki",
    "load_json_trojnacki",
    "load_trojnacki_structural_summary",
    "nominal_controller_report_dir_trojnacki",
    "scenario_config_dir_trojnacki",
    "write_simulation_result_artifact_trojnacki",
]
