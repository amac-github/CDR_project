# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Local identifiability prechecks for the reduced Trojnacki wheel-drive model.

This file studies the simplest electrical parameter-identification problem
associated with the structural Trojnacki wheel-drive subsystem. The reduced
parameter vector is:

    theta = [R_d, k_e * n_d]

and the question is whether a given local excitation window provides enough
independent regressor directions to identify those two parameters.

The focus here is intentionally narrow and didactic: the module builds a few
canonical regressor windows, evaluates their rank/conditioning, and compares
which regimes are blind, single-parameter-dominant or jointly informative.
"""

from dataclasses import asdict, dataclass

import numpy as np

from scout_structural_analysis.identification_window_metrics import excitation_metrics
from scout_structural_analysis.numerical_tools import RankToleranceConfig
from scout_structural_analysis.trojnacki_wheel_drive_model import (
    TrojnackiWheelDriveNominalParameters,
    trojnacki_wheel_drive_nominal_parameters,
    trojnacki_wheel_drive_parameter_names,
    trojnacki_wheel_drive_true_theta,
)


KNOWN_PARAMETER_ASSUMPTIONS = [
    # These assumptions define the reduced identification problem studied by
    # this file. Everything outside them is treated as known or intentionally
    # excluded from the parameter group.
    "L_d known from the nominal drive-unit model",
    "current and wheel speed are directly measured in the wheel-drive subsystem",
    "the reduced structural analysis is intentionally limited to [R_d, k_e*n_d]",
]


@dataclass(frozen=True)
class TrojnackiWheelDriveLocalWindow:
    """One canonical local regression window for the electrical parameter study.

    `phi` is the local regressor matrix whose rows represent different local
    samples/excitation directions. Its two columns correspond to the two
    unknown parameters `[R_d, k_e*n_d]`.
    """

    key: str
    description: str
    phi: np.ndarray


def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize rank-tolerance configuration for reports."""
    return asdict(rank_cfg or RankToleranceConfig())


def trojnacki_wheel_drive_local_windows(
    parameters: TrojnackiWheelDriveNominalParameters | None = None,
) -> dict[str, TrojnackiWheelDriveLocalWindow]:
    """Return canonical local excitation windows for the reduced regressor.

    The windows are not produced by time simulation. They are hand-crafted
    local regressor patterns representing four qualitative regimes:

    - no excitation at all;
    - current-rich excitation;
    - speed-rich excitation;
    - mixed excitation of both columns.
    """

    params = trojnacki_wheel_drive_nominal_parameters() if parameters is None else parameters
    current_level = 0.30 * params.stall_current
    speed_level = 0.40 * params.wheel_omega_no_load
    medium_current = 0.20 * params.stall_current
    medium_speed = 0.25 * params.wheel_omega_no_load

    return {
        "rest": TrojnackiWheelDriveLocalWindow(
            key="rest",
            description="Blind electrical regime: both current and wheel speed remain at zero, so neither column of the electrical regressor is excited.",
            phi=np.array(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                ],
                dtype=float,
            ),
        ),
        "current_rich": TrojnackiWheelDriveLocalWindow(
            key="current_rich",
            description="Current-dominant regime: resistive losses are visible while back-EMF remains negligible.",
            phi=np.array(
                [
                    [current_level, 0.0],
                    [-current_level, 0.0],
                    [0.6 * current_level, 0.0],
                ],
                dtype=float,
            ),
        ),
        "speed_rich": TrojnackiWheelDriveLocalWindow(
            key="speed_rich",
            description="Speed-dominant regime: back-EMF is visible while current remains near zero.",
            phi=np.array(
                [
                    [0.0, speed_level],
                    [0.0, -0.8 * speed_level],
                    [0.0, 0.5 * speed_level],
                ],
                dtype=float,
            ),
        ),
        "mixed_excitation": TrojnackiWheelDriveLocalWindow(
            key="mixed_excitation",
            description="Joint electrical regime: current and wheel speed vary independently, so both parameter directions are excited together.",
            phi=np.array(
                [
                    [current_level, 0.0],
                    [0.0, speed_level],
                    [medium_current, medium_speed],
                    [-0.5 * medium_current, 0.7 * medium_speed],
                ],
                dtype=float,
            ),
        ),
    }


def _least_squares_identification(phi: np.ndarray, y: np.ndarray) -> dict[str, object]:
    """Solve the local least-squares identification problem `phi * theta = y`."""
    arr_phi = np.asarray(phi, dtype=float)
    arr_y = np.asarray(y, dtype=float).reshape(-1)
    theta_hat, residuals, rank, singular_values = np.linalg.lstsq(arr_phi, arr_y, rcond=None)
    residual_norm = float(np.sqrt(residuals[0])) if residuals.size else float(np.linalg.norm(arr_phi @ theta_hat - arr_y))
    return {
        "theta_hat": np.asarray(theta_hat, dtype=float),
        "residual_norm": residual_norm,
        "rank": int(rank),
        "singular_values": np.asarray(singular_values, dtype=float),
    }


def _dominant_parameter(phi: np.ndarray) -> str:
    """Heuristically classify which parameter direction is most excited.

    This is a human-readable diagnostic, not a formal identifiability test.
    It compares the norms of the two regressor columns and labels the window
    as blind, `R_d`-dominant, `k_e*n_d`-dominant or jointly excited.
    """
    column_norms = np.linalg.norm(np.asarray(phi, dtype=float), axis=0)
    if column_norms.size != 2 or float(np.max(column_norms)) <= 0.0:
        return "blind"
    if column_norms[0] > 0.0 and column_norms[1] == 0.0:
        return "R_d"
    if column_norms[1] > 0.0 and column_norms[0] == 0.0:
        return "k_e*n_d"
    ratio = float(max(column_norms) / max(min(column_norms), 1.0e-12))
    if ratio <= 1.5:
        return "joint"
    return "R_d" if column_norms[0] > column_norms[1] else "k_e*n_d"


def trojnacki_wheel_drive_local_identifiability(
    phi: np.ndarray,
    *,
    rank_cfg: RankToleranceConfig | None = None,
    parameter_path: str | None = None,
) -> dict[str, object]:
    """Evaluate local identifiability properties of one electrical regressor.

    The function forms the synthetic measurement vector

        y = phi * theta_true

    and then checks whether `phi` has enough rank to recover the true
    parameter vector uniquely.
    """
    arr_phi = np.asarray(phi, dtype=float)
    theta_true = trojnacki_wheel_drive_true_theta(parameter_path)
    y = arr_phi @ theta_true
    # `excitation_metrics` provides the structural/numerical summary of the
    # regressor itself, while least squares shows what recovery would look like
    # under noise-free consistency.
    metrics = excitation_metrics(arr_phi, rank_cfg=rank_cfg)
    estimate = _least_squares_identification(arr_phi, y)
    return {
        "phi": arr_phi,
        "y": y,
        "rank": int(metrics["rank"]),
        "metrics": metrics,
        "estimate": estimate,
        "estimate_is_unique": bool(metrics["theta_ls_is_unique"]),
        "dominant_parameter": _dominant_parameter(arr_phi),
    }


def trojnacki_wheel_drive_local_precheck_report(
    *,
    rank_cfg: RankToleranceConfig | None = None,
    parameter_path: str | None = None,
) -> dict[str, object]:
    """Build a comparative report over all canonical Trojnacki local windows.

    The report answers questions such as:

    - which windows are completely blind?
    - which windows excite only one parameter direction?
    - which windows make the 2-parameter electrical regression locally unique?
    """
    parameters = trojnacki_wheel_drive_nominal_parameters(parameter_path)
    theta_true = trojnacki_wheel_drive_true_theta(parameter_path)
    windows = trojnacki_wheel_drive_local_windows(parameters)

    report: dict[str, object] = {
        "analysis_scope": "Trojnacki wheel-drive electrical local identifiability precheck",
        "model_name": "trojnacki",
        "model_variant": "wheel_drive_reduced_electrical_regression",
        "parameter_group": trojnacki_wheel_drive_parameter_names(),
        "true_theta": theta_true,
        "known_parameter_assumptions": list(KNOWN_PARAMETER_ASSUMPTIONS),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "window_role_map": {
            "rest": "parameter_blind_baseline",
            "current_rich": "R_d_dominant",
            "speed_rich": "k_e_n_d_dominant",
            "mixed_excitation": "joint_parameter_excitation",
        },
        "windows": {},
    }

    identifiable_window_candidates: list[str] = []
    best_window = "rest"
    best_rank = -1
    best_lambda_min = -1.0

    for key, window in windows.items():
        # Evaluate each canonical window as if it were a local batch of
        # regression rows collected around one operating regime.
        result = trojnacki_wheel_drive_local_identifiability(
            window.phi,
            rank_cfg=rank_cfg,
            parameter_path=parameter_path,
        )
        lambda_min = float(result["metrics"]["lambda_min"])
        if result["rank"] >= 2:
            identifiable_window_candidates.append(key)
        if result["rank"] > best_rank or (result["rank"] == best_rank and lambda_min > best_lambda_min):
            best_window = key
            best_rank = int(result["rank"])
            best_lambda_min = lambda_min
        report["windows"][key] = {
            "description": window.description,
            "phi": result["phi"],
            "y": result["y"],
            "rank": result["rank"],
            "metrics": result["metrics"],
            "estimate": result["estimate"],
            "estimate_is_unique": result["estimate_is_unique"],
            "dominant_parameter": result["dominant_parameter"],
        }

    # The best window is chosen first by structural rank, then by the smallest
    # singular/eigenvalue proxy (`lambda_min`) as a crude conditioning score.
    report["best_window"] = best_window
    report["identifiable_window_candidates"] = identifiable_window_candidates
    report["structural_parameter_rank_note"] = (
        "In the wheel-drive electrical regression, the parameter rank is zero at rest, one when only current or wheel speed is excited, and two only when both regressor directions are excited together."
    )
    return report
