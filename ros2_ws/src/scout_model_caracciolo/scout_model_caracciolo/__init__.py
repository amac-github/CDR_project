# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Public package surface for `scout_model_caracciolo`.

This file re-exports the symbols that are intended to be imported directly from
the package root, instead of from individual submodules.

The exported API is organized around a few main areas:

- configuration and state containers;
- reduced mechanics and terrain-disturbance helpers;
- look-ahead output / decoupling / FL tracking tools;
- plant and bridge classes;
- structural-analysis helpers such as relative degree and zero-dynamics
  reports.
"""

# Configuration and high-level package setup.
from scout_model_caracciolo.config import (
    CaraccioloConfig,
    CaraccioloFLConfig,
    CaraccioloPhysicalConfig,
    default_config_path,
    load_config,
)

# Controller-step containers and tracking-law interfaces.
from scout_model_caracciolo.control_step import CaraccioloExtendedFLControlStep, CaraccioloTorqueControlStep
from scout_model_caracciolo.controller_law import CaraccioloTrackingControllerLaw, CaraccioloTrackingResult

# Feedback-linearization decoupling primitives.
from scout_model_caracciolo.decoupling import (
    beta_vector,
    decoupling_determinant,
    decoupling_matrix,
    explicit_dynamic_feedback,
    solve_dynamic_feedback,
)

# Diagnostics and bridge entrypoints.
from scout_model_caracciolo.diagnostics import CaraccioloDiagnosticsSnapshot, snapshot
from scout_model_caracciolo.extended_fl_model_bridge import CaraccioloExtendedFLModelBridge

# Look-ahead output-space kinematics.
from scout_model_caracciolo.outputs import (
    lookahead_acceleration,
    lookahead_jerk,
    lookahead_jerk_terms,
    lookahead_output,
    lookahead_velocity,
)

# Extended plant plus structural-analysis helpers.
from scout_model_caracciolo.plant import CaraccioloPlant
from scout_model_caracciolo.relative_degree import (
    LOOKAHEAD_CHAIN_LABELS,
    lookahead_chain_coordinates,
    lookahead_chain_jacobian,
    lookahead_normal_form_report,
    lookahead_relative_degree_report,
)

# Reference generation and reduced torque branch bridge.
from scout_model_caracciolo.reference_manager import CaraccioloReferenceManager, CaraccioloReferenceSample
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge

# Reduced mechanics / disturbance model.
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    admissibility_matrix,
    admissibility_matrix_dot,
    admissible_generalized_velocity,
    constraint_matrix,
    input_matrix,
    mass_matrix,
    reduced_dynamics,
    reduced_state_derivative,
    static_feedback_torques_explicit,
    static_feedback_torques_general,
    terrain_disturbance_from_state,
    wheel_contact_velocities,
)

# State containers, validity checks and zero-dynamics helpers.
from scout_model_caracciolo.state import CaraccioloReducedState, CaraccioloState
from scout_model_caracciolo.validity import CaraccioloValidityReport, evaluate_validity
from scout_model_caracciolo.zero_dynamics import (
    lookahead_zero_dynamics_summary,
    lookahead_zero_manifold_sample,
)

# Keep `__all__` explicit so the intended package-level API stays stable and
# easy to inspect.
__all__ = [
    "CaraccioloConfig",
    "CaraccioloDiagnosticsSnapshot",
    "CaraccioloExtendedFLControlStep",
    "CaraccioloExtendedFLModelBridge",
    "CaraccioloFLConfig",
    "CaraccioloPhysicalConfig",
    "CaraccioloPlant",
    "CaraccioloReferenceManager",
    "CaraccioloReferenceSample",
    "CaraccioloReducedState",
    "CaraccioloReducedTorqueModelBridge",
    "CaraccioloState",
    "CaraccioloTorqueControlStep",
    "CaraccioloTrackingControllerLaw",
    "CaraccioloTrackingResult",
    "CaraccioloValidityReport",
    "TerrainDisturbance",
    "admissibility_matrix",
    "admissibility_matrix_dot",
    "admissible_generalized_velocity",
    "beta_vector",
    "constraint_matrix",
    "decoupling_determinant",
    "decoupling_matrix",
    "default_config_path",
    "evaluate_validity",
    "explicit_dynamic_feedback",
    "input_matrix",
    "load_config",
    "LOOKAHEAD_CHAIN_LABELS",
    "lookahead_acceleration",
    "lookahead_chain_coordinates",
    "lookahead_chain_jacobian",
    "lookahead_jerk",
    "lookahead_jerk_terms",
    "lookahead_normal_form_report",
    "lookahead_output",
    "lookahead_relative_degree_report",
    "lookahead_velocity",
    "lookahead_zero_dynamics_summary",
    "lookahead_zero_manifold_sample",
    "mass_matrix",
    "reduced_dynamics",
    "reduced_state_derivative",
    "snapshot",
    "solve_dynamic_feedback",
    "static_feedback_torques_explicit",
    "static_feedback_torques_general",
    "terrain_disturbance_from_state",
    "wheel_contact_velocities",
]
