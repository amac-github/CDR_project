# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .controllers import ControllerLimits, DynamicGains, KinematicGains, dynamic_torque, outer_command, task_error
from .math_utils import rk4_step
from .model import (
    AdaptiveEstimates,
    Command,
    PlantParameters,
    ReducedReference,
    dynamic_derivative,
    kinematic_derivative,
    normalize_state_angles,
)
from .references import PathFunction, ReferenceFunction, stationary_reference


@dataclass(frozen=True)
# Descrive completamente un esperimento da simulare: identifica task e controllori scelti, durata, condizioni
# iniziali, riferimenti, eventuale mismatch del plant e disturbi. Viene passata alle funzioni di simulazione per
# evitare configurazioni sparse nel codice.
class ExperimentSpec:
    """Inputs required by one simulation shown in the presentation."""

    experiment_id: str
    category: str
    task: str
    controller: str
    condition: str
    duration: float
    initial_state: tuple[float, ...]
    reference_function: ReferenceFunction = stationary_reference
    path_function: PathFunction | None = None
    path_speed: float = 0.60
    outer_method: str = "clf"
    plant: PlantParameters = field(default_factory=PlantParameters)
    model: PlantParameters = field(default_factory=PlantParameters)
    goal: tuple[float, float, float] = (0.0, 0.0, 0.0)
    disturbance_force: float = 0.0
    disturbance_torque: float = 0.0
    initial_mass_estimate: float | None = None
    initial_inertia_estimate: float | None = None
    initial_linear_drag_estimate: float | None = None
    initial_yaw_drag_estimate: float | None = None
    description: str = ""


@dataclass
# Contiene l'intera storia temporale prodotta da un esperimento, inclusi stati, riferimenti, errori, comandi
# cinematici e dinamici, saturazioni e stime adattative. È l'oggetto usato successivamente per grafici, metriche e
# confronti tra controllori.
class ExperimentResult:
    """Only the histories needed to draw the final slides."""

    spec: ExperimentSpec
    time: np.ndarray
    state: np.ndarray
    reference_pose: np.ndarray
    task_error: np.ndarray
    parameter_estimates: np.ndarray
    gramian_eigenvalues: np.ndarray


# Prealloca tutti gli array usati come log durante la simulazione con dimensioni coerenti con il numero di campioni.
# In questo modo il ciclo numerico scrive direttamente nei buffer senza creare continuamente nuove strutture dati.
def _empty_histories(size: int, state_dimension: int) -> dict[str, np.ndarray]:
    return {
        "state": np.zeros((size, state_dimension), dtype=float),
        "reference_pose": np.zeros((size, 3), dtype=float),
        "task_error": np.zeros((size, 3), dtype=float),
        "parameter_estimates": np.full((size, 4), np.nan, dtype=float),
        "gramian_eigenvalues": np.zeros((size, 4), dtype=float),
    }


# Esegue un esperimento sul solo modello cinematico. Per ogni istante costruisce riferimento ed eventuale frame del
# path, calcola l'errore, genera il comando [v, omega] con l'outer controller, integra la posa con RK4 e registra
# tutte le grandezze necessarie all'analisi.
def simulate_kinematic(
    spec: ExperimentSpec,
    dt: float,
    limits: ControllerLimits,
    gains: KinematicGains,
) -> ExperimentResult:
    """Simulate one kinematic unicycle experiment."""
    time = np.arange(0.0, spec.duration + 0.5 * dt, dt)
    data = _empty_histories(time.size, 3)
    data["state"][0] = np.asarray(spec.initial_state[:3], dtype=float)
    goal = np.asarray(spec.goal, dtype=float)

    for index, current_time in enumerate(time):
        state = data["state"][index]
        reference = spec.reference_function(float(current_time))
        path_frame = spec.path_function(state) if spec.path_function else None

        if path_frame is None:
            data["reference_pose"][index] = [reference.x, reference.y, reference.theta]
        else:
            data["reference_pose"][index] = [path_frame.x, path_frame.y, path_frame.theta]

        data["task_error"][index] = task_error(spec.task, state, reference, goal, path_frame)
        command = outer_command(
            spec.task,
            spec.controller,
            state,
            reference,
            goal,
            path_frame,
            spec.path_function,
            spec.path_speed,
            limits,
            gains,
        )

        if index + 1 < time.size:
            next_state = rk4_step(state, dt, lambda sample: kinematic_derivative(sample, command))
            data["state"][index + 1] = normalize_state_angles(next_state)

    return ExperimentResult(spec=spec, time=time, **data)


# Costruisce le stime iniziali dei parametri per l'adaptive backstepping partendo dal modello nominale e applicando
# gli scostamenti previsti dall'esperimento. Mantiene quindi separati i parametri realmente usati dal plant dalle
# conoscenze iniziali del controllore adattativo.
def _initial_estimates(spec: ExperimentSpec) -> AdaptiveEstimates:
    return AdaptiveEstimates(
        spec.initial_mass_estimate if spec.initial_mass_estimate is not None else 0.60 * spec.model.mass,
        spec.initial_inertia_estimate if spec.initial_inertia_estimate is not None else 0.55 * spec.model.inertia,
        spec.initial_linear_drag_estimate
        if spec.initial_linear_drag_estimate is not None
        else 0.60 * spec.model.linear_drag,
        spec.initial_yaw_drag_estimate
        if spec.initial_yaw_drag_estimate is not None
        else 0.55 * spec.model.yaw_drag,
    )


# Esegue la simulazione completa del modello dinamico a cinque stati. A ogni passo calcola prima il comando cinematico
# desiderato, ne ricava l'accelerazione virtuale, applica PD/computed torque/backstepping/adaptive backstepping per
# ottenere forza e coppia, integra il plant con RK4 e aggiorna log, saturazioni e stime dei parametri.
def simulate_dynamic(
    spec: ExperimentSpec,
    dt: float,
    limits: ControllerLimits,
    dynamic_gains: DynamicGains,
    kinematic_gains: KinematicGains,
) -> ExperimentResult:
    """Simulate one dynamic unicycle experiment."""
    time = np.arange(0.0, spec.duration + 0.5 * dt, dt)
    data = _empty_histories(time.size, 5)
    data["state"][0] = np.asarray(spec.initial_state[:5], dtype=float)

    goal = np.asarray(spec.goal, dtype=float)
    previous_virtual = Command(0.0, 0.0)
    filtered_acceleration = Command(0.0, 0.0)
    estimates = _initial_estimates(spec)
    reference_state = np.zeros(3, dtype=float)
    gramian = np.zeros((4, 4), dtype=float)


    for index, current_time in enumerate(time):
        state = data["state"][index]
        reference = spec.reference_function(float(current_time))
        path_frame = spec.path_function(state) if spec.path_function else None

        if spec.task == "velocity_identification":
            if index > 0:
                previous_reference = spec.reference_function(float(time[index - 1]))
                reference_state = normalize_state_angles(
                    rk4_step(
                        reference_state,
                        dt,
                        lambda sample: kinematic_derivative(
                            sample,
                            Command(previous_reference.v, previous_reference.omega),
                        ),
                    )
                )
            data["reference_pose"][index] = reference_state
            control_task = "trajectory_tracking"
            control_method = "clf"
            control_reference = ReducedReference(
                reference.v,
                reference.omega,
                reference.a,
                reference.alpha,
                float(reference_state[0]),
                float(reference_state[1]),
                float(reference_state[2]),
            )
        else:
            control_task = spec.task
            control_method = spec.outer_method
            control_reference = reference
            if path_frame is None:
                data["reference_pose"][index] = [reference.x, reference.y, reference.theta]
            else:
                data["reference_pose"][index] = [path_frame.x, path_frame.y, path_frame.theta]

        data["task_error"][index] = task_error(spec.task, state, reference, goal, path_frame)
        virtual = outer_command(
            control_task,
            control_method,
            state,
            control_reference,
            goal,
            path_frame,
            spec.path_function,
            spec.path_speed,
            limits,
            kinematic_gains,
        )

        if index == 0:
            raw_acceleration = Command(reference.a, reference.alpha)
        else:
            raw_acceleration = Command(
                (virtual.first - previous_virtual.first) / dt,
                (virtual.second - previous_virtual.second) / dt,
            )
        previous_virtual = virtual

        if spec.task == "velocity_identification":
            filtered_acceleration = raw_acceleration
        else:
            smoothing = 0.16
            filtered_acceleration = Command(
                (1.0 - smoothing) * filtered_acceleration.first + smoothing * raw_acceleration.first,
                (1.0 - smoothing) * filtered_acceleration.second + smoothing * raw_acceleration.second,
            )

        torque_result = dynamic_torque(
            controller=spec.controller,
            task=spec.task,
            state=state,
            reference=reference,
            goal=goal,
            path_function=spec.path_function,
            virtual_command=virtual,
            virtual_acceleration=filtered_acceleration,
            model=spec.model,
            plant=spec.plant,
            gains=dynamic_gains,
            kinematic_gains=kinematic_gains,
            limits=limits,
            estimates=estimates if spec.controller == "adaptive_backstepping" else None,
            dt=dt,
        )
        if torque_result.estimates is not None:
            estimates = torque_result.estimates

        disturbance = Command(
            spec.disturbance_force * np.sin(0.73 * current_time),
            spec.disturbance_torque * np.cos(0.61 * current_time),
        )
        derivative = dynamic_derivative(state, torque_result.applied, spec.plant, disturbance)

        if spec.controller == "adaptive_backstepping":
            # The estimates are updated only by the Lyapunov law implemented
            # inside dynamic_torque; no post-processing or least squares is used.
            data["parameter_estimates"][index] = [
                estimates.mass,
                estimates.inertia,
                estimates.linear_drag,
                estimates.yaw_drag,
            ]
            # The two dynamics are independent:
            #   tau_v=[a_d, v] [m, b_v]^T,
            #   tau_w=[alpha_d, omega] [I_z, b_w]^T.
            # Therefore the PE Gramian is integral(Y^T Y), with the genuine
            # block-diagonal 2x4 regressor rather than an artificial outer
            # product of one four-entry vector.
            a_d, alpha_d, v, omega = map(float, torque_result.regressor)
            Y = np.array([[a_d, 0.0, v, 0.0], [0.0, alpha_d, 0.0, omega]])
            gramian += dt * (Y.T @ Y)
            data["gramian_eigenvalues"][index] = np.linalg.eigvalsh(gramian)

        if index + 1 < time.size:
            next_state = rk4_step(
                state,
                dt,
                lambda sample: dynamic_derivative(sample, torque_result.applied, spec.plant, disturbance),
            )
            data["state"][index + 1] = normalize_state_angles(next_state)

    return ExperimentResult(spec=spec, time=time, **data)
