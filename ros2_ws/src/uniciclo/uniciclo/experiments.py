# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from functools import partial

from .model import PlantParameters
from .references import (
    circle_path,
    figure_eight_reference,
    posture_goal,
    stationary_reference,
    velocity_excitation_reference,
)
from .simulation import ExperimentSpec


KINEMATIC_METHODS = (
    "approximate_linearization",
    "clf",
    "exact_feedback_linearization",
)
DYNAMIC_CONTROLLERS = (
    "independent_channel_pd",
    "computed_torque",
    "backstepping",
)


# Costruisce l'elenco completo degli esperimenti utilizzati nella presentazione,
# configurando task, controllori, condizioni iniziali, mismatch, disturbi e riferimenti.
def build_experiment_specs(
    model: PlantParameters,
    nominal_plant: PlantParameters,
    mismatch_plant: PlantParameters,
) -> list[ExperimentSpec]:
    """Return only the 25 simulations used by the final presentation."""
    specs: list[ExperimentSpec] = []
    circular_path = circle_path(radius=2.0)

    for method in KINEMATIC_METHODS:
        specs.append(
            ExperimentSpec(
                experiment_id=f"KIN_PATH_CIRCLE_{method.upper()}_FAR",
                category="kinematic",
                task="path_following",
                controller=method,
                condition="far_initial_condition",
                duration=32.0,
                initial_state=(3.25, -0.65, 1.20),
                path_function=circular_path,
                path_speed=0.62,
                description="Path following di una circonferenza da una posa iniziale distante.",
            )
        )
        specs.append(
            ExperimentSpec(
                experiment_id=f"KIN_TRAJECTORY_FIGURE_EIGHT_{method.upper()}_FAR",
                category="kinematic",
                task="trajectory_tracking",
                controller=method,
                condition="far_initial_condition",
                duration=48.0,
                initial_state=(2.7, -1.7, -1.0),
                reference_function=partial(figure_eight_reference, scale=2.2, rate=0.20),
                description="Trajectory tracking di una figura a otto da una posa iniziale distante.",
            )
        )

    task_definitions = {
        "POSTURE": {
            "task": "posture_control",
            "duration": 36.0,
            "initial_state": (-3.0, 2.3, -2.2, 0.0, 0.0),
            "reference_function": stationary_reference,
            "path_function": None,
            "path_speed": 0.0,
            "outer_method": "polar_coordinates",
        },
        "TRAJECTORY_FIGURE_EIGHT": {
            "task": "trajectory_tracking",
            "duration": 50.0,
            "initial_state": (2.7, -1.7, -1.0, 0.0, 0.0),
            "reference_function": partial(figure_eight_reference, scale=2.2, rate=0.20),
            "path_function": None,
            "path_speed": 0.0,
            "outer_method": "clf",
        },
        "PATH_CIRCLE": {
            "task": "path_following",
            "duration": 34.0,
            "initial_state": (3.25, -0.65, 1.20, 0.0, 0.0),
            "reference_function": stationary_reference,
            "path_function": circular_path,
            "path_speed": 0.62,
            "outer_method": "clf",
        },
    }

    conditions = {
        "NOMINAL": (nominal_plant, 0.0, 0.0),
        "SEVERE_MISMATCH": (mismatch_plant, 8.0, 2.4),
    }

    for task_id, definition in task_definitions.items():
        for controller in DYNAMIC_CONTROLLERS:
            for condition, (plant, force_disturbance, torque_disturbance) in conditions.items():
                specs.append(
                    ExperimentSpec(
                        experiment_id=f"DYN_{task_id}_{controller.upper()}_{condition}",
                        category="dynamic",
                        task=definition["task"],
                        controller=controller,
                        condition=condition.lower(),
                        duration=definition["duration"],
                        initial_state=definition["initial_state"],
                        reference_function=definition["reference_function"],
                        path_function=definition["path_function"],
                        path_speed=definition["path_speed"],
                        outer_method=definition["outer_method"],
                        plant=plant,
                        model=model,
                        goal=tuple(posture_goal()),
                        disturbance_force=force_disturbance,
                        disturbance_torque=torque_disturbance,
                        description="Simulazione dinamica usata nella presentazione.",
                    )
                )

    identification_plant = PlantParameters(
        mass=model.mass,
        inertia=model.inertia,
        linear_drag=model.linear_drag,
        yaw_drag=model.yaw_drag,
    )
    specs.append(
        ExperimentSpec(
            experiment_id="ADAPTIVE_IDENTIFICATION_FULL_EXCITATION",
            category="dynamic",
            task="velocity_identification",
            controller="adaptive_backstepping",
            condition="full_excitation",
            duration=80.0,
            initial_state=(0.0, 0.0, 0.0, 0.0, 0.0),
            reference_function=velocity_excitation_reference,
            outer_method="direct_velocity_reference",
            plant=identification_plant,
            model=model,
            initial_mass_estimate=0.50 * identification_plant.mass,
            initial_inertia_estimate=0.50 * identification_plant.inertia,
            initial_linear_drag_estimate=0.50 * identification_plant.linear_drag,
            initial_yaw_drag_estimate=0.50 * identification_plant.yaw_drag,
            description="Identificazione adattativa con eccitazione persistente.",
        )
    )

    return specs
