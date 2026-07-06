# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Augmented-state structural identifiability for the Trojnacki wheel drive.

This file upgrades the reduced 2-state electrical wheel-drive model into an
augmented 4-state model by treating the unknown parameters as constant states:

    x_aug = [i, omega, R_d, k_e*n_d]

The theoretical idea is classical:

- if constant parameters are appended as states with zero dynamics;
- and if the augmented state becomes locally observable from the chosen
  outputs and inputs;
- then the parameters are locally weakly structurally identifiable.

So this module reuses the observability machinery on an augmented model and
then separates "state rank" from "additional parameter rank".
"""

from dataclasses import asdict, dataclass

import numpy as np

from scout_structural_analysis.numerical_tools import (
    FiniteDifferenceConfig,
    RankToleranceConfig,
    svd_rank,
)
from scout_structural_analysis.observability_trojnacki import (
    linearized_observability_from_output_trojnacki,
    local_observability_codistribution_from_output_trojnacki,
)
from scout_structural_analysis.trojnacki_operating_points import trojnacki_wheel_drive_operating_points
from scout_structural_analysis.trojnacki_outputs import (
    trojnacki_wheel_drive_output_map,
    trojnacki_wheel_drive_output_names,
    trojnacki_wheel_drive_supported_output_sets,
)
from scout_structural_analysis.trojnacki_wheel_drive_identifiability import (
    KNOWN_PARAMETER_ASSUMPTIONS as REGRESSION_PARAMETER_ASSUMPTIONS,
)
from scout_structural_analysis.trojnacki_wheel_drive_model import (
    TrojnackiWheelDriveNominalParameters,
    trojnacki_wheel_drive_nominal_parameters,
    trojnacki_wheel_drive_parameter_names,
    trojnacki_wheel_drive_true_theta,
)


TROJNACKI_AUGMENTED_PARAMETER_GROUP = ["R_d", "k_e*n_d"]
TROJNACKI_AUGMENTED_KNOWN_PARAMETER_ASSUMPTIONS = [
    # Start from the reduced electrical-regression assumptions and add the
    # augmented-state interpretation used in this file.
    *REGRESSION_PARAMETER_ASSUMPTIONS,
    "R_d and k_e*n_d are modeled as constant augmented states with dot(theta)=0",
    "wheel_speed_excitation is treated as a known exogenous input channel in the reduced wheel-drive subsystem",
]


@dataclass(frozen=True)
class _ArrayState:
    """Minimal state wrapper matching the `.as_vector()` convention elsewhere."""

    vector: np.ndarray

    def as_vector(self) -> np.ndarray:
        """Return a defensive copy of the stored augmented state."""
        return np.asarray(self.vector, dtype=float).copy()


def _step_cfg_dict(step_cfg: FiniteDifferenceConfig | None) -> dict[str, float]:
    """Serialize finite-difference configuration for report metadata."""
    return asdict(step_cfg or FiniteDifferenceConfig())


def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize rank-tolerance configuration for report metadata."""
    return asdict(rank_cfg or RankToleranceConfig())


def _reduced_state(state: np.ndarray) -> np.ndarray:
    """Validate and normalize the reduced electrical state `[i, omega]`."""
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError("Trojnacki reduced wheel-drive state must have 2 elements")
    return arr.copy()


def _split_augmented_state(x_aug: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Split `x_aug = [i, omega, R_d, kappa]` into state and parameter blocks."""
    arr = np.asarray(x_aug, dtype=float).reshape(-1)
    if arr.shape[0] != 4:
        raise ValueError("Expected augmented Trojnacki state with 4 elements")
    return arr[:2].copy(), float(arr[2]), float(arr[3])


class TrojnackiAugmentedWheelDriveModel:
    """
    Augmented reduced model used for structural identifiability analysis.

    State:
        x_aug = [i, omega, R_d, k_e*n_d]

    Input:
        u = [voltage, omega_dot_cmd]

    Dynamics:
        i_dot     = (voltage - R_d*i - (k_e*n_d)*omega) / L_d
        omega_dot = omega_dot_cmd
        R_d_dot   = 0
        kappa_dot = 0
    """

    def __init__(self, parameter_path: str | None = None) -> None:
        """Load nominal electrical parameters and the nominal augmented state."""
        self.parameters = trojnacki_wheel_drive_nominal_parameters(parameter_path)
        self.nominal_theta = trojnacki_wheel_drive_true_theta(parameter_path)

    def state_dimension(self) -> int:
        """Return the augmented state dimension: 2 physical + 2 parameter states."""
        return 4

    def input_dimension(self) -> int:
        """Return the input dimension: voltage and exogenous wheel excitation."""
        return 2

    def default_state(self) -> _ArrayState:
        """Return the nominal augmented equilibrium used by structural helpers."""
        return _ArrayState(np.array([0.0, 0.0, self.nominal_theta[0], self.nominal_theta[1]], dtype=float))

    def derivative(self, x_aug: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Evaluate the augmented dynamics with constant parameter states.

        The first two equations match the reduced electrical wheel-drive model.
        The last two equations are identically zero, encoding the assumption
        that `R_d` and `k_e*n_d` are unknown constants rather than dynamic
        variables.
        """
        reduced, resistance, kappa = _split_augmented_state(x_aug)
        command = np.asarray(u, dtype=float).reshape(-1)
        if command.shape[0] != 2:
            raise ValueError("Trojnacki augmented model expects a 2-element input")
        current = float(reduced[0])
        omega = float(reduced[1])
        voltage = float(command[0])
        omega_dot_cmd = float(command[1])
        inductance = float(max(self.parameters.L_d, 1.0e-12))
        return np.array(
            [
                # Electrical current dynamics with the augmented parameters
                # appearing explicitly as state coordinates.
                (voltage - resistance * current - kappa * omega) / inductance,
                # Exogenous excitation channel preserved from the reduced model.
                omega_dot_cmd,
                # Constant-parameter assumption.
                0.0,
                0.0,
            ],
            dtype=float,
        )


def _augmented_output_eval(output_set: str):
    """Lift a reduced output map so it acts on the augmented 4-state vector.

    The chosen Trojnacki outputs depend only on the physical subsystem
    `[current, wheel_omega]`, not directly on the parameter states.
    """
    key = str(output_set).strip().upper()
    base_output = trojnacki_wheel_drive_output_map(key)
    return lambda x_aug: base_output(np.asarray(x_aug, dtype=float).reshape(-1)[:2])


def _parameter_rank_from_matrix(
    matrix: np.ndarray,
    *,
    state_dim: int = 2,
    normalization: str = "rows",
    rank_cfg: RankToleranceConfig | None = None,
) -> int:
    """Estimate how much rank comes from parameter directions only.

    The observability/codistribution matrix of the augmented model mixes:

    - columns associated with the physical state `[i, omega]`;
    - columns associated with the parameter states `[R_d, k_e*n_d]`.

    This helper defines the *parameter rank* as:

        rank(full augmented matrix) - rank(physical-state columns only)

    clipped below by zero.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.size == 0:
        return 0
    full_rank = int(svd_rank(arr, normalization=normalization, rank_cfg=rank_cfg)["rank"])
    state_rank = int(svd_rank(arr[:, :state_dim], normalization=normalization, rank_cfg=rank_cfg)["rank"])
    return max(0, full_rank - state_rank)


def trojnacki_augmented_structural_identifiability(
    state: np.ndarray,
    *,
    output_set: str = "Z",
    max_depth: int = 2,
    include_input_lie: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    parameter_path: str | None = None,
) -> dict[str, object]:
    """Evaluate augmented-state structural identifiability at one local state.

    The routine runs both:

    - nonlinear codistribution-based observability on the augmented model;
    - linearized observability on the same augmented model;

    and then decomposes each total rank into:

    - state rank contributed by `[i, omega]`;
    - additional parameter rank contributed by `[R_d, k_e*n_d]`.
    """
    key = str(output_set).strip().upper()
    if key not in trojnacki_wheel_drive_supported_output_sets():
        raise ValueError(f"Unsupported Trojnacki wheel-drive output set: {output_set}")

    model = TrojnackiAugmentedWheelDriveModel(parameter_path=parameter_path)
    # The local test point augments the reduced physical state with the true
    # nominal parameter values, treated as constant states.
    x_aug = np.concatenate([_reduced_state(state), trojnacki_wheel_drive_true_theta(parameter_path)], dtype=float)
    output_eval = _augmented_output_eval(key)
    output_names = trojnacki_wheel_drive_output_names(key)

    nonlinear = local_observability_codistribution_from_output_trojnacki(
        model,
        x_aug,
        output_eval,
        output_names=output_names,
        label_prefix=f"{key.lower()}_aug",
        max_depth=max_depth,
        include_input_lie=include_input_lie,
        step_cfg=step_cfg,
        rank_cfg=rank_cfg,
    )
    linearized = linearized_observability_from_output_trojnacki(
        model,
        x_aug,
        output_eval,
        step_cfg=step_cfg,
        rank_cfg=rank_cfg,
    )

    # Split total rank into "observable physical-state directions" and
    # "extra observable parameter directions".
    nonlinear_parameter_rank = _parameter_rank_from_matrix(
        nonlinear["matrix"],
        state_dim=2,
        normalization="rows",
        rank_cfg=rank_cfg,
    )
    linearized_parameter_rank = _parameter_rank_from_matrix(
        linearized["matrix"],
        state_dim=2,
        normalization="rows",
        rank_cfg=rank_cfg,
    )
    nonlinear_state_rank = (
        int(svd_rank(nonlinear["matrix"][:, :2], normalization="rows", rank_cfg=rank_cfg)["rank"])
        if nonlinear["matrix"].size
        else 0
    )
    linearized_state_rank = (
        int(svd_rank(linearized["matrix"][:, :2], normalization="rows", rank_cfg=rank_cfg)["rank"])
        if linearized["matrix"].size
        else 0
    )

    return {
        "output_set": key,
        "augmented_state": x_aug,
        "nonlinear_rank": int(nonlinear["rank"]),
        "nonlinear_state_rank": nonlinear_state_rank,
        "nonlinear_parameter_rank": nonlinear_parameter_rank,
        "nonlinear_metrics": nonlinear["metrics"],
        "nonlinear_basis_labels": nonlinear["basis_labels"],
        "nonlinear_rank_is_lower_bound": bool(nonlinear["rank_is_lower_bound"]),
        "nonlinear_terminated_by": nonlinear["terminated_by"],
        "linearized_rank": int(linearized["rank"]),
        "linearized_state_rank": linearized_state_rank,
        "linearized_parameter_rank": linearized_parameter_rank,
        "linearized_metrics": linearized["metrics"],
        "linearized_raw_metrics": linearized["raw_metrics"],
        "linearized_rank_method": linearized["rank_method"],
        "linearized_krylov_steps": linearized["krylov_steps"],
    }


def trojnacki_augmented_identifiability_report(
    *,
    output_sets: tuple[str, ...] = ("I", "W", "Z"),
    max_depth: int = 2,
    include_input_lie: bool = True,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    parameter_path: str | None = None,
) -> dict[str, object]:
    """Run augmented-state identifiability checks over all operating points.

    This report is the codistribution-style companion of the local regression
    precheck:

    - the regression precheck asks whether one local electrical window excites
      the parameter columns of `Phi`;
    - this augmented report asks whether output derivatives of the augmented
      system can, in principle, reveal the constant parameter states.
    """
    requested = tuple(str(output).strip().upper() for output in output_sets)
    supported = set(trojnacki_wheel_drive_supported_output_sets())
    unsupported = [output for output in requested if output not in supported]
    if unsupported:
        raise ValueError(f"Unsupported Trojnacki wheel-drive output sets: {unsupported}")

    parameters = trojnacki_wheel_drive_nominal_parameters(parameter_path)
    theta_true = trojnacki_wheel_drive_true_theta(parameter_path)
    report: dict[str, object] = {
        "__meta__": {
            "analysis_scope": "Trojnacki wheel-drive augmented-state structural identifiability via invariant codistribution",
            "model_name": "trojnacki",
            "model_variant": "wheel_drive_reduced_augmented_4state",
            "parameter_group": list(TROJNACKI_AUGMENTED_PARAMETER_GROUP),
            "output_sets": list(requested),
            "max_depth": int(max_depth),
            "include_input_lie": bool(include_input_lie),
            "finite_difference": _step_cfg_dict(step_cfg),
            "rank_tolerance": _rank_cfg_dict(rank_cfg),
            "true_theta": theta_true,
            "known_parameter_assumptions": list(TROJNACKI_AUGMENTED_KNOWN_PARAMETER_ASSUMPTIONS),
            "methodological_position": "reduced_wheel_drive_augmented_state_identifiability",
            "structural_parameter_rank_note": "The parameter rank is computed as the additional rank carried by the augmented parameter columns beyond the measured wheel-drive state columns.",
            "interpretation_note": "This augmented-state report captures local weak structural identifiability through output derivatives. Its verdict can be stronger than the instantaneous regression precheck, which only inspects one electrical window without higher-order dynamics.",
            "input_lie_note": "When include_input_lie is true, admissible derivatives along voltage and wheel-speed excitation can reveal parameter directions even at rest. Disable input Lie derivatives if you want the stricter zero-input drift-chain picture.",
            "local_vs_regression_note": "Use the regression precheck for finite-window excitation conditioning, and use this augmented report for the rob2-style codistribution argument.",
        }
    }

    for point_name, x in trojnacki_wheel_drive_operating_points(parameters).items():
        # Evaluate each operating point under each output hypothesis so the
        # report can compare parameter recoverability across sensing regimes.
        point_report: dict[str, object] = {
            "state": np.asarray(x, dtype=float),
        }
        for output_set in requested:
            structural = trojnacki_augmented_structural_identifiability(
                x,
                output_set=output_set,
                max_depth=max_depth,
                include_input_lie=include_input_lie,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
                parameter_path=parameter_path,
            )
            point_report[output_set] = {
                "output_names": list(trojnacki_wheel_drive_output_names(output_set)),
                "nonlinear_rank": structural["nonlinear_rank"],
                "nonlinear_state_rank": structural["nonlinear_state_rank"],
                "nonlinear_parameter_rank": structural["nonlinear_parameter_rank"],
                "nonlinear_metrics": structural["nonlinear_metrics"],
                "nonlinear_basis_labels": structural["nonlinear_basis_labels"],
                "nonlinear_rank_is_lower_bound": structural["nonlinear_rank_is_lower_bound"],
                "nonlinear_terminated_by": structural["nonlinear_terminated_by"],
                "linearized_rank": structural["linearized_rank"],
                "linearized_state_rank": structural["linearized_state_rank"],
                "linearized_parameter_rank": structural["linearized_parameter_rank"],
                "linearized_metrics": structural["linearized_metrics"],
                "linearized_raw_metrics": structural["linearized_raw_metrics"],
                "linearized_rank_method": structural["linearized_rank_method"],
                "linearized_krylov_steps": structural["linearized_krylov_steps"],
            }
        report[point_name] = point_report
    return report


# Public surface of the augmented Trojnacki identifiability helpers.
__all__ = [
    "TrojnackiAugmentedWheelDriveModel",
    "trojnacki_augmented_identifiability_report",
    "trojnacki_augmented_structural_identifiability",
]
