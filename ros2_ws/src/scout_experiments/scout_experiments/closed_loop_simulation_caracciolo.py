# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Build and run one Caracciolo closed-loop simulation."""

from __future__ import annotations

from typing import Any

from scout_controllers.controllers_caracciolo import CONTROLLERS_CARACCIOLO
from scout_controllers.gains import default_caracciolo_gains_file, load_gains_profile
from scout_experiments.simulation_engine_caracciolo import ClosedLoopSimulator
from scout_model_caracciolo.extended_fl_model_bridge import CaraccioloExtendedFLModelBridge
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_scenarios.trajectory_generator_caracciolo import TrajectoryGenerator


FL_CONTROLLER = "feedback_linearization_caracciolo"


# Assembla modello bridge, generatore di traiettoria, guadagni, controllore e simulatore Caracciolo, quindi esegue
# il closed loop e restituisce il risultato completo.
def run_closed_loop(
    controller_name: str,
    scenario_file: str,
    duration: float | None = None,
    dt: float = 0.005,
    gains_file: str | None = None,
    gains_profile: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
):
    """Run one controller on one scenario and return the simulation log."""

    if controller_name not in CONTROLLERS_CARACCIOLO:
        raise ValueError(f"Controllore Caracciolo sconosciuto: {controller_name}")

    kwargs = {} if model_kwargs is None else dict(model_kwargs)
    if controller_name == FL_CONTROLLER:
        model = CaraccioloExtendedFLModelBridge(**kwargs)
    else:
        model = CaraccioloReducedTorqueModelBridge(**kwargs)

    trajectory = TrajectoryGenerator.from_yaml(scenario_file, model=model)
    if controller_name == FL_CONTROLLER and trajectory.config.type.strip().lower() == "posture":
        raise ValueError(
            "La feedback linearization non viene usata per la postura; "
            "la postura usa il controllo polare con il modello ridotto."
        )

    gains = load_gains_profile(
        gains_file or default_caracciolo_gains_file(),
        controller_name,
        gains_profile,
        strict=True,
    )
    controller = CONTROLLERS_CARACCIOLO[controller_name](model, gains)
    simulator = ClosedLoopSimulator(model, controller, trajectory)
    return simulator.run(duration=duration, dt=dt)
