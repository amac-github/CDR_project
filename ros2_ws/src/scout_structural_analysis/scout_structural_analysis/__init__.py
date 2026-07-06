# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Public package surface for ``scout_structural_analysis``.

This module exposes a unified import API while keeping most heavy submodules on
lazy import. The main idea is:

- lightweight numerical helpers are imported eagerly;
- Caracciolo-specific structural tools are loaded on first access;
- Trojnacki-specific structural tools are loaded on first access.

That design keeps ``import scout_structural_analysis`` cheap while still
presenting one coherent namespace to scripts, reports and tests.
"""

from importlib import import_module

# Small shared utilities that are inexpensive and broadly useful across both
# model families are imported eagerly.
from scout_structural_analysis.identification_window_metrics import (
    excitation_metrics,
    sliding_window_slices,
    stack_window_rows,
)
from scout_structural_analysis.numerical_tools import (
    FiniteDifferenceConfig,
    RankToleranceConfig,
    check_jacobian_finite,
    column_basis_indices,
    finite_difference_jacobian_u,
    finite_difference_jacobian_x,
    row_basis_indices,
    scaled_step,
)

# Symbols re-exported from the Caracciolo public API facade.
_CARACCIOLO_EXPORTS = {
    "DEFAULT_PC1_SCENARIO_SET",
    "DEFAULT_PC2_SCENARIO_SETS",
    "PC1AugmentedReducedModel",
    "PC1ExcitationScenario",
    "PC1RolloutResult",
    "PC1ScenarioSample",
    "PC2AugmentedReducedModel",
    "PC2ExcitationScenario",
    "PC2ModeThresholds",
    "PC2RolloutResult",
    "PC2ScenarioSample",
    "accumulate_pc1_regressor",
    "accumulate_pc1_regressor_windowed",
    "accumulate_pc2_regressor",
    "accumulate_pc2_regressor_windowed",
    "available_pc1_excitation_scenarios",
    "available_pc2_excitation_scenarios",
    "build_caracciolo_pc1_measurement_history",
    "build_caracciolo_pc2_measurement_history",
    "build_pc1_excitation_scenario",
    "build_pc2_excitation_scenario",
    "caracciolo_accessibility_depth_sweep_report",
    "caracciolo_operating_point_accessibility_report",
    "caracciolo_operating_point_controllability_report",
    "caracciolo_operating_point_observability_gramian_report",
    "caracciolo_operating_point_observability_report",
    "caracciolo_operating_points",
    "caracciolo_output_map",
    "caracciolo_output_names",
    "caracciolo_pc2_output_names",
    "caracciolo_rest_state",
    "caracciolo_straight_cruise_state",
    "caracciolo_supported_output_sets",
    "caracciolo_turn_cruise_state",
    "caracciolo_zero_input",
    "default_pc1_initial_state",
    "default_pc2_initial_state",
    "extract_reduced_output_history",
    "generate_caracciolo_pc1_plots",
    "generate_caracciolo_pc2_plots",
    "generate_caracciolo_structural_plots",
    "frozen_time_observability_gramian_caracciolo",
    "linearized_controllable_decomposition_caracciolo",
    "linearized_observability_caracciolo",
    "linearized_reachability_caracciolo",
    "local_accessibility_distribution_caracciolo",
    "local_observability_codistribution_caracciolo",
    "near_singularity_state",
    "output_y1_full_state",
    "output_y2_pose_pseudovelocity",
    "output_y3_pose",
    "output_z_lookahead",
    "pc1_augmented_structural_identifiability",
    "pc1_estimator_validation_report",
    "pc1_excitation_report",
    "pc1_excitation_report_from_samples",
    "pc1_least_squares_identification",
    "pc1_local_identifiability",
    "pc1_local_precheck_report",
    "pc1_local_regression_sample",
    "pc1_regressor_metrics",
    "pc1_true_theta",
    "pc1_window_regression_rows",
    "pc2_augmented_structural_identifiability",
    "pc2_estimator_validation_report",
    "pc2_excitation_report",
    "pc2_excitation_report_from_samples",
    "pc2_joint_valid_window",
    "pc2_least_squares_identification",
    "pc2_local_identifiability",
    "pc2_local_precheck_report",
    "pc2_local_regression_sample",
    "pc2_parameter_names",
    "pc2_regressor_metrics",
    "pc2_true_terrain_parameters",
    "pc2_true_theta",
    "pc2_valid_window",
    "pc2_window_features",
    "pc2_window_regression_rows",
    "pc2_window_validity_summary",
    "rollout_pc1_excitation_scenario",
    "rollout_pc2_excitation_scenario",
    "sample_pc1_scenario_history",
    "sample_pc2_scenario_history",
    "trajectory_observability_gramian_caracciolo",
}

# Symbols re-exported from the Trojnacki public API facade.
_TROJNACKI_EXPORTS = {
    "TrojnackiAugmentedWheelDriveModel",
    "TrojnackiWheelDriveModel",
    "TrojnackiWheelDriveNominalParameters",
    "expand_accessibility_fields_trojnacki",
    "generate_trojnacki_structural_plots",
    "linearized_observability_from_output_trojnacki",
    "linearized_observability_trojnacki",
    "linearized_reachability_trojnacki",
    "local_accessibility_distribution_trojnacki",
    "local_observability_codistribution_from_output_trojnacki",
    "local_observability_codistribution_trojnacki",
    "numerical_lie_derivative_trojnacki",
    "trojnacki_accessibility_depth_sweep_report",
    "trojnacki_augmented_identifiability_report",
    "trojnacki_augmented_structural_identifiability",
    "trojnacki_drift_field",
    "trojnacki_input_fields",
    "trojnacki_operating_point_accessibility_report",
    "trojnacki_operating_point_observability_report",
    "trojnacki_wheel_drive_current_rich_state",
    "trojnacki_wheel_drive_local_identifiability",
    "trojnacki_wheel_drive_local_precheck_report",
    "trojnacki_wheel_drive_local_windows",
    "trojnacki_wheel_drive_mixed_excitation_state",
    "trojnacki_wheel_drive_nominal_parameters",
    "trojnacki_wheel_drive_operating_points",
    "trojnacki_wheel_drive_output_map",
    "trojnacki_wheel_drive_output_matrix",
    "trojnacki_wheel_drive_output_names",
    "trojnacki_wheel_drive_parameter_names",
    "trojnacki_wheel_drive_rest_state",
    "trojnacki_wheel_drive_speed_rich_state",
    "trojnacki_wheel_drive_supported_output_sets",
    "trojnacki_wheel_drive_true_theta",
    "trojnacki_zero_input",
}

# Symbols available immediately from this module because they are inexpensive
# helpers shared by both structural-analysis branches.
_COMMON_EXPORTS = {
    "FiniteDifferenceConfig",
    "RankToleranceConfig",
    "check_jacobian_finite",
    "column_basis_indices",
    "excitation_metrics",
    "finite_difference_jacobian_u",
    "finite_difference_jacobian_x",
    "row_basis_indices",
    "scaled_step",
    "sliding_window_slices",
    "stack_window_rows",
}


def __getattr__(name: str):
    """Lazily resolve public symbols from the appropriate API submodule."""
    if name in _COMMON_EXPORTS:
        return globals()[name]
    if name in _CARACCIOLO_EXPORTS:
        # Import the Caracciolo facade only when one of its symbols is actually
        # requested, then memoize the resolved object in this module's globals.
        module = import_module("scout_structural_analysis.api_caracciolo")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _TROJNACKI_EXPORTS:
        # Same lazy-resolution strategy for the Trojnacki structural API.
        module = import_module("scout_structural_analysis.api_trojnacki")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    """Expose lazy exports to tab completion and interactive inspection."""
    return sorted(set(globals()) | set(__all__))


# Keep the public surface explicit and deterministic for users, tools and docs.
__all__ = sorted(_COMMON_EXPORTS | _CARACCIOLO_EXPORTS | _TROJNACKI_EXPORTS)
