# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Small self-check / summary script for the Caracciolo model package.

This module is not part of the runtime controller/plant flow. Its purpose is
to build a compact JSON snapshot that exposes representative quantities from
the main Caracciolo layers:

- reduced mechanics;
- terrain disturbance model;
- look-ahead output kinematics;
- decoupling / dynamic-feedback relations;
- full extended plant derivative.

It is therefore useful as a smoke-check and as a quick summary
of how the different submodules fit together numerically.
"""

from __future__ import annotations

import json

from scout_model_caracciolo.config import load_config
from scout_model_caracciolo.decoupling import (
    beta_vector,
    decoupling_determinant,
    decoupling_matrix,
    explicit_dynamic_feedback,
    solve_dynamic_feedback,
)
from scout_model_caracciolo.outputs import (
    lookahead_acceleration,
    lookahead_jerk,
    lookahead_output,
    lookahead_velocity,
)
from scout_model_caracciolo.plant import CaraccioloPlant
from scout_model_caracciolo.reduction import (
    TerrainDisturbance,
    admissibility_matrix,
    admissible_generalized_velocity,
    constraint_matrix,
    input_matrix,
    mass_matrix,
    reduced_dynamics,
    static_feedback_torques_explicit,
    static_feedback_torques_general,
    terrain_disturbance_from_state,
    wheel_contact_velocities,
)
from scout_model_caracciolo.state import CaraccioloReducedState, CaraccioloState


def build_summary() -> dict:
    """Assemble a representative JSON-serializable summary of the model.

    The function evaluates a fixed sample state/input so that the returned
    dictionary can be inspected manually or diffed across implementation
    changes.
    """
    config = load_config()
    plant = CaraccioloPlant(config)
    # Reduced and extended sample states chosen to exercise both the planar
    # mechanics layer and the FL-oriented dynamic-extension layer.
    reduced_state = CaraccioloReducedState(X=0.0, Y=0.0, theta=0.3, eta1=0.8, eta2=0.1)
    state = CaraccioloState(X=0.0, Y=0.0, theta=0.3, eta1=0.8, eta2=0.1, xi=0.2)
    # Hand-picked disturbance used to compare the explicit and general static
    # torque maps under nonzero disturbance.
    disturbance = TerrainDisturbance(R_x=0.6, F_y=-0.2, M_r=0.1)
    terrain_disturbance = terrain_disturbance_from_state(reduced_state, mu=0.8, f_r=0.1, config=config)
    # `u` is the reduced command, while `control` is the extended-plant virtual
    # input. In this script they are chosen equal for convenience.
    u = [0.05, -0.02]
    control = [0.05, -0.02]
    derivative = plant.derivative(state, control)
    alpha = decoupling_matrix(state, config)
    beta = beta_vector(state, config)
    tau_general = static_feedback_torques_general(reduced_state, u, disturbance, config)
    tau_explicit = static_feedback_torques_explicit(reduced_state, u, disturbance, config)
    jerk_cmd = [0.4, -0.3]
    return {
        "state": state.as_vector().tolist(),
        "derivative": derivative.tolist(),
        # Core reduced-model matrices.
        "mass_matrix": mass_matrix(config).tolist(),
        "constraint_matrix": constraint_matrix(state.theta, config).tolist(),
        "admissibility_matrix": admissibility_matrix(state.theta, config).tolist(),
        "A_times_S": (constraint_matrix(state.theta, config) @ admissibility_matrix(state.theta, config)).tolist(),
        "admissible_generalized_velocity": admissible_generalized_velocity(reduced_state, config).tolist(),
        # Wheel-contact and disturbance quantities.
        "wheel_contact_velocities": {
            "x_i": wheel_contact_velocities(reduced_state, config)[0].tolist(),
            "y_i": wheel_contact_velocities(reduced_state, config)[1].tolist(),
        },
        "terrain_disturbance_from_state": {
            "R_x": terrain_disturbance.R_x,
            "F_y": terrain_disturbance.F_y,
            "M_r": terrain_disturbance.M_r,
        },
        "input_matrix": input_matrix(state.theta, config).tolist(),
        "reduced_dynamics": reduced_dynamics(reduced_state, tau_general, disturbance, config).tolist(),
        # Compare the matrix-based and explicit closed-form torque maps.
        "static_feedback_torques_general": tau_general.tolist(),
        "static_feedback_torques_explicit": tau_explicit.tolist(),
        # Look-ahead output chain used by the Caracciolo FL branch.
        "lookahead_output": lookahead_output(state, config).tolist(),
        "lookahead_velocity": lookahead_velocity(state).tolist(),
        "lookahead_acceleration": lookahead_acceleration(state, config).tolist(),
        "lookahead_jerk": lookahead_jerk(state, jerk_cmd, config).tolist(),
        # Decoupling and feedback-inversion quantities.
        "decoupling_matrix": alpha.tolist(),
        "decoupling_determinant": decoupling_determinant(state, config),
        "beta_vector": beta.tolist(),
        "dynamic_feedback_solve": solve_dynamic_feedback(state, jerk_cmd, config).tolist(),
        "dynamic_feedback_explicit": explicit_dynamic_feedback(state, jerk_cmd, config).tolist(),
    }


def main() -> None:
    """Print the summary as pretty JSON for terminal inspection."""
    print(json.dumps(build_summary(), indent=2))


if __name__ == "__main__":
    main()
