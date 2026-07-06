# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Public API for the Trojnacki structural-analysis branch.

This module does not implement the structural computations itself. Instead, it
re-exports the main entry points spread across the Trojnacki-specific files so
callers can import them from one stable place.

Conceptually, the exports are grouped into:

- wheel-drive model and nominal parameters;
- admissible outputs and operating points;
- accessibility / reachability tools;
- observability tools;
- local and augmented identifiability tools;
- optional plotting/report helpers.
"""

# Wheel-drive model objects and parameter helpers used as the foundation for
# every Trojnacki structural-analysis task.
from scout_structural_analysis.augmented_identifiability_trojnacki import (
    TrojnackiAugmentedWheelDriveModel,
    trojnacki_augmented_identifiability_report,
    trojnacki_augmented_structural_identifiability,
)

# Accessibility / reachability exports: drift field, input fields, Lie-based
# expansion and operating-point level summaries.
from scout_structural_analysis.accessibility_trojnacki import (
    expand_accessibility_fields_trojnacki,
    linearized_reachability_trojnacki,
    local_accessibility_distribution_trojnacki,
    trojnacki_accessibility_depth_sweep_report,
    trojnacki_drift_field,
    trojnacki_input_fields,
    trojnacki_operating_point_accessibility_report,
)

# Observability exports: both codistribution-style local tests and linearized
# operating-point reports, with optional output-dependent variants.
from scout_structural_analysis.observability_trojnacki import (
    linearized_observability_from_output_trojnacki,
    linearized_observability_trojnacki,
    local_observability_codistribution_from_output_trojnacki,
    local_observability_codistribution_trojnacki,
    numerical_lie_derivative_trojnacki,
    trojnacki_operating_point_observability_report,
)

# Canonical operating points used throughout the structural studies to compare
# rest, speed-rich, current-rich and mixed-excitation regimes.
from scout_structural_analysis.trojnacki_operating_points import (
    trojnacki_wheel_drive_current_rich_state,
    trojnacki_wheel_drive_mixed_excitation_state,
    trojnacki_wheel_drive_operating_points,
    trojnacki_wheel_drive_rest_state,
    trojnacki_wheel_drive_speed_rich_state,
)

# Output-set definitions exposed by the Trojnacki wheel-drive model.
from scout_structural_analysis.trojnacki_outputs import (
    trojnacki_wheel_drive_output_map,
    trojnacki_wheel_drive_output_matrix,
    trojnacki_wheel_drive_output_names,
    trojnacki_wheel_drive_supported_output_sets,
)

# Local wheel-drive identifiability helpers for the base parameterization.
from scout_structural_analysis.trojnacki_wheel_drive_identifiability import (
    trojnacki_wheel_drive_local_identifiability,
    trojnacki_wheel_drive_local_precheck_report,
    trojnacki_wheel_drive_local_windows,
)

# Base wheel-drive model, parameter names and nominal/true parameter vectors.
from scout_structural_analysis.trojnacki_wheel_drive_model import (
    TrojnackiWheelDriveModel,
    TrojnackiWheelDriveNominalParameters,
    trojnacki_wheel_drive_nominal_parameters,
    trojnacki_wheel_drive_parameter_names,
    trojnacki_wheel_drive_true_theta,
    trojnacki_zero_input,
)


def generate_trojnacki_structural_plots(*args, **kwargs):
    """Lazily import the plotting/report generator for Trojnacki studies.

    The implementation lives in the dedicated plotting module so importing the
    API does not immediately pull in plotting/report-generation
    dependencies unless they are actually requested.
    """
    from scout_structural_analysis.trojnacki_structural_plot_report import (
        generate_trojnacki_structural_plots as _impl,
    )

    return _impl(*args, **kwargs)


# Keep the public surface explicit so users can inspect exactly which Trojnacki
# symbols are intended to be imported from this API file.
__all__ = [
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
]
