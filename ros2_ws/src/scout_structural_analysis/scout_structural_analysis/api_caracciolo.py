# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Public API for the Caracciolo structural-analysis branch.

This module gathers the main Caracciolo-oriented entry points and re-exports
them from one stable namespace. The actual implementations remain distributed
across specialized files, but callers can treat this module as the
high-level front door of the Caracciolo structural-analysis toolkit.

The exported symbols cover:

- accessibility / reachability / controllability analyses;
- local observability and observability-gramian tools;
- operating points and admissible output sets;
- PC1 inertial-identifiability workflows;
- PC2 terrain-identifiability workflows;
- scenario generation, rollout and measurement-history helpers;
- optional plotting/report generators.
"""

# Accessibility and reachability tools for the reduced Caracciolo model.
from scout_structural_analysis.accessibility_caracciolo import (
    caracciolo_accessibility_depth_sweep_report,
    caracciolo_operating_point_accessibility_report,
    linearized_reachability_caracciolo,
    local_accessibility_distribution_caracciolo,
)

# PC1 branch: augmented structural identifiability for the inertial-style
# parameter block and its local validation/report helpers.
from scout_structural_analysis.caracciolo_identifiability import (
    PC1AugmentedReducedModel,
    pc1_augmented_structural_identifiability,
    pc1_estimator_validation_report,
    pc1_excitation_report,
    pc1_excitation_report_from_samples,
    pc1_local_identifiability,
    pc1_local_precheck_report,
)

# Simulation/rollout helpers used to generate excitation histories for both PC1
# and PC2 identification studies.
from scout_structural_analysis.caracciolo_identification_rollout import (
    PC1RolloutResult,
    PC2RolloutResult,
    default_pc1_initial_state,
    default_pc2_initial_state,
    rollout_pc1_excitation_scenario,
    rollout_pc2_excitation_scenario,
)

# PC1 excitation-scenario catalog and sampling helpers.
from scout_structural_analysis.caracciolo_identification_scenarios import (
    DEFAULT_PC1_SCENARIO_SET,
    PC1ExcitationScenario,
    PC1ScenarioSample,
    available_pc1_excitation_scenarios,
    build_pc1_excitation_scenario,
    sample_pc1_scenario_history,
)

# Measurement/output-history builders shared by the Caracciolo identification
# pipelines.
from scout_structural_analysis.caracciolo_measurement_models import (
    build_caracciolo_pc1_measurement_history,
    build_caracciolo_pc2_measurement_history,
    caracciolo_pc2_output_names,
    extract_reduced_output_history,
)

# Canonical operating points used in accessibility, observability and
# controllability studies, including singularity-adjacent cases.
from scout_structural_analysis.caracciolo_operating_points import (
    caracciolo_operating_points,
    near_singularity_state,
    rest_state as caracciolo_rest_state,
    straight_cruise_state as caracciolo_straight_cruise_state,
    turn_cruise_state as caracciolo_turn_cruise_state,
    zero_input as caracciolo_zero_input,
)

# Output-set definitions for the reduced and look-ahead Caracciolo views.
from scout_structural_analysis.caracciolo_outputs import (
    caracciolo_output_map,
    caracciolo_output_names,
    caracciolo_supported_output_sets,
    output_y1_full_state,
    output_y2_pose_pseudovelocity,
    output_y3_pose,
    output_z_lookahead,
)

# PC1 regression helpers: row generation, window accumulation and least-squares
# identification metrics for the inertial parameter channel.
from scout_structural_analysis.caracciolo_pc1_regression import (
    accumulate_pc1_regressor,
    accumulate_pc1_regressor_windowed,
    pc1_least_squares_identification,
    pc1_local_regression_sample,
    pc1_regressor_metrics,
    pc1_true_theta,
    pc1_window_regression_rows,
)

# PC2 branch: augmented structural identifiability for terrain-related
# parameters and its local validation/report helpers.
from scout_structural_analysis.caracciolo_pc2_identifiability import (
    PC2AugmentedReducedModel,
    pc2_augmented_structural_identifiability,
    pc2_estimator_validation_report,
    pc2_excitation_report,
    pc2_excitation_report_from_samples,
    pc2_local_identifiability,
    pc2_local_precheck_report,
)

# Validity filters for PC2 windows, used to exclude mode switches or
# low-information intervals before terrain regression.
from scout_structural_analysis.caracciolo_pc2_mode_filters import (
    PC2ModeThresholds,
    pc2_joint_valid_window,
    pc2_valid_window,
    pc2_window_features,
    pc2_window_validity_summary,
)

# PC2 regression helpers: row generation, window accumulation and least-squares
# identification metrics for terrain parameters.
from scout_structural_analysis.caracciolo_pc2_regression import (
    accumulate_pc2_regressor,
    accumulate_pc2_regressor_windowed,
    pc2_least_squares_identification,
    pc2_local_regression_sample,
    pc2_parameter_names,
    pc2_regressor_metrics,
    pc2_true_terrain_parameters,
    pc2_true_theta,
    pc2_window_regression_rows,
)

# PC2 excitation-scenario catalog and sampling helpers.
from scout_structural_analysis.caracciolo_pc2_scenarios import (
    DEFAULT_PC2_SCENARIO_SETS,
    PC2ExcitationScenario,
    PC2ScenarioSample,
    available_pc2_excitation_scenarios,
    build_pc2_excitation_scenario,
    sample_pc2_scenario_history,
)

# Local and linearized observability analyses for the Caracciolo model.
from scout_structural_analysis.observability_caracciolo import (
    caracciolo_operating_point_observability_report,
    linearized_observability_caracciolo,
    local_observability_codistribution_caracciolo,
)

# Frozen-time and trajectory-level observability Gramian tools.
from scout_structural_analysis.observability_gramian_caracciolo import (
    caracciolo_operating_point_observability_gramian_report,
    frozen_time_observability_gramian_caracciolo,
    trajectory_observability_gramian_caracciolo,
)

# Linearized controllability report/decomposition for the Caracciolo model.
from scout_structural_analysis.controllability_caracciolo import (
    caracciolo_operating_point_controllability_report,
    linearized_controllable_decomposition_caracciolo,
)


def generate_caracciolo_structural_plots(*args, **kwargs):
    """Lazily import the main Caracciolo structural plot/report generator.

    Keeping the plotting implementation behind a local import avoids pulling in
    report-generation dependencies when users only need symbolic/numerical
    structural computations.
    """
    from scout_structural_analysis.caracciolo_structural_plot_report import (
        generate_caracciolo_structural_plots as _impl,
    )

    return _impl(*args, **kwargs)


def generate_caracciolo_pc1_plots(*args, **kwargs):
    """Lazily import the PC1 identifiability plot/report generator."""
    from scout_structural_analysis.caracciolo_identifiability_plot_report import (
        generate_caracciolo_pc1_plots as _impl,
    )

    return _impl(*args, **kwargs)


def generate_caracciolo_pc2_plots(*args, **kwargs):
    """Lazily import the PC2 terrain-identifiability plot/report generator."""
    from scout_structural_analysis.caracciolo_pc2_plot_report import (
        generate_caracciolo_pc2_plots as _impl,
    )

    return _impl(*args, **kwargs)


# Keep the public surface explicit so the Caracciolo documents exactly
# which symbols are intended to be imported from here.
__all__ = [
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
]
