# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .math_utils import saturate, sinc, wrap_angle
from .model import AdaptiveEstimates, Command, PathFrame, PlantParameters, ReducedReference, body_pose_error, posture_coordinates
from .references import PathFunction


# Raccoglie i limiti massimi applicabili ai comandi cinematici e dinamici del controllore.
@dataclass(frozen=True)
class ControllerLimits:
    max_v: float = 1.2
    max_omega: float = 2.4
    max_force: float = 120.0
    max_yaw_torque: float = 35.0


# Raccoglie i guadagni utilizzati dai controllori cinematici per path following, trajectory tracking e controllo di postura.
@dataclass(frozen=True)
class KinematicGains:
    path_normal: float = 1.4
    path_heading: float = 2.4
    trajectory_x: float = 1.4
    trajectory_y: float = 1.5
    trajectory_heading: float = 2.4
    posture_rho: float = 0.9
    posture_alpha: float = 2.2
    posture_beta: float = 0.7
    lookahead: float = 0.35


# Raccoglie i guadagni utilizzati dai controllori dinamici, inclusi computed torque, backstepping e adattamento parametrico.
@dataclass(frozen=True)
class DynamicGains:
    velocity: float = 6.0
    yaw_rate: float = 7.0
    backstepping_velocity: float = 6.5
    backstepping_yaw: float = 7.5
    robust_velocity: float = 20.0
    robust_yaw: float = 20.0
    gamma_mass: float = 20.0
    gamma_inertia: float = 20.0
    gamma_linear_drag: float = 20.0
    gamma_yaw_drag: float = 20.0
    p_velocity: float = 1.0
    p_yaw: float = 1.0


# Rappresenta il risultato del controllo dinamico, includendo comando calcolato, comando applicato, saturazioni e dati diagnostici.
@dataclass(frozen=True)
class TorqueResult:
    raw: Command
    applied: Command
    saturated: tuple[bool, bool]
    estimates: AdaptiveEstimates | None
    regressor: tuple[float, float]
    desired_acceleration: Command


# Costruisce il vettore di errore per il path following a partire dall'errore trasversale e dall'errore di orientamento.
def path_error(frame: PathFrame) -> np.ndarray:
    return np.array([frame.cross_track, frame.heading_error, 0.0], dtype=float)


# Calcola l'errore di posa per il trajectory tracking nel riferimento solidale al robot.
def trajectory_error(state: np.ndarray, reference: ReducedReference) -> np.ndarray:
    return body_pose_error(state, reference)


# Calcola l'errore di postura nelle coordinate polari rho, alpha e beta rispetto alla configurazione obiettivo.
def posture_error(state: np.ndarray, goal: np.ndarray) -> np.ndarray:
    rho, alpha, beta = posture_coordinates(state, goal)
    return np.array([rho, alpha, beta], dtype=float)


# Seleziona e restituisce il vettore di errore appropriato in base al task di controllo richiesto.
def task_error(
    task: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_frame: PathFrame | None,
) -> np.ndarray:
    if task == 'path_following':
        if path_frame is None:
            raise ValueError('A path frame is required for path following.')
        return path_error(path_frame)
    if task == 'trajectory_tracking':
        return trajectory_error(state, reference)
    if task == 'posture_control':
        return posture_error(state, goal)
    if task == 'velocity_identification':
        return np.array([reference.v - state[3], reference.omega - state[4], 0.0], dtype=float)
    raise ValueError(f'Unknown task: {task}')


# Calcola il comando cinematico di velocita lineare e angolare per il path following usando il metodo selezionato.
def path_command(
    method: str,
    state: np.ndarray,
    frame: PathFrame,
    path_function: PathFunction,
    speed: float,
    limits: ControllerLimits,
    gains: KinematicGains,
) -> Command:
    e_n = frame.cross_track
    e_psi = frame.heading_error
    speed = min(abs(float(speed)), limits.max_v)

    if method == 'approximate_linearization':
        v_raw = speed
        omega_raw = frame.curvature * speed + gains.path_normal * e_n - gains.path_heading * e_psi
    elif method == 'clf':
        denominator = 1.0 + frame.curvature * e_n
        denominator = math.copysign(max(abs(denominator), 0.20), denominator)
        v_raw = speed
        omega_feedforward = frame.curvature * v_raw * math.cos(e_psi) / denominator
        omega_raw = (
            omega_feedforward
            + gains.path_normal * v_raw * e_n * sinc(e_psi)
            - gains.path_heading * e_psi
        )
    elif method == 'exact_feedback_linearization':
        theta = float(state[2])
        d = gains.lookahead
        z_x = float(state[0] + d * math.cos(theta))
        z_y = float(state[1] + d * math.sin(theta))
        z_frame = path_function(np.array([z_x, z_y, theta], dtype=float))
        desired_z_dot = np.array(
            [
                speed * z_frame.tangent_x - gains.path_normal * z_frame.cross_track * z_frame.normal_x,
                speed * z_frame.tangent_y - gains.path_normal * z_frame.cross_track * z_frame.normal_y,
            ],
            dtype=float,
        )
        decoupling = np.array(
            [
                [math.cos(theta), -d * math.sin(theta)],
                [math.sin(theta), d * math.cos(theta)],
            ],
            dtype=float,
        )
        v_raw, omega_raw = np.linalg.solve(decoupling, desired_z_dot)
    else:
        raise ValueError(f'Unknown path controller: {method}')

    v, _ = saturate(float(v_raw), limits.max_v)
    omega, _ = saturate(float(omega_raw), limits.max_omega)
    return Command(v, omega)


# Calcola il comando cinematico di velocita lineare e angolare per il trajectory tracking usando il metodo selezionato.
def trajectory_command(
    method: str,
    state: np.ndarray,
    reference: ReducedReference,
    limits: ControllerLimits,
    gains: KinematicGains,
) -> Command:
    e1, e2, e3 = trajectory_error(state, reference)
    if method == 'approximate_linearization':
        v_raw = reference.v + gains.trajectory_x * e1
        omega_raw = reference.omega + gains.trajectory_y * e2 + gains.trajectory_heading * e3
    elif method == 'clf':
        v_raw = reference.v * math.cos(e3) + gains.trajectory_x * e1
        omega_raw = (
            reference.omega
            + gains.trajectory_y * reference.v * e2
            + gains.trajectory_heading * math.sin(e3)
        )
    elif method == 'exact_feedback_linearization':
        d = gains.lookahead
        theta = float(state[2])
        z = np.array(
            [state[0] + d * math.cos(theta), state[1] + d * math.sin(theta)],
            dtype=float,
        )
        z_d = np.array(
            [reference.x + d * math.cos(reference.theta), reference.y + d * math.sin(reference.theta)],
            dtype=float,
        )
        z_d_dot = np.array(
            [
                reference.v * math.cos(reference.theta) - d * reference.omega * math.sin(reference.theta),
                reference.v * math.sin(reference.theta) + d * reference.omega * math.cos(reference.theta),
            ],
            dtype=float,
        )
        desired_z_dot = z_d_dot + 2.0 * (z_d - z)
        decoupling = np.array(
            [
                [math.cos(theta), -d * math.sin(theta)],
                [math.sin(theta), d * math.cos(theta)],
            ],
            dtype=float,
        )
        v_raw, omega_raw = np.linalg.solve(decoupling, desired_z_dot)
    else:
        raise ValueError(f'Unknown trajectory controller: {method}')

    v, _ = saturate(float(v_raw), limits.max_v)
    omega, _ = saturate(float(omega_raw), limits.max_omega)
    return Command(v, omega)


# Calcola il comando cinematico che porta l'uniciclo verso una posa obiettivo mediante una legge di controllo in coordinate polari.
def posture_command(
    state: np.ndarray,
    goal: np.ndarray,
    limits: ControllerLimits,
    gains: KinematicGains,
) -> Command:
    rho, alpha, beta = posture_coordinates(state, goal)
    if rho < 0.025:
        v_raw = 0.0
        omega_raw = gains.posture_alpha * wrap_angle(float(goal[2] - state[2]))
    else:
        # Same rob2 polar law used in the Caracciolo and Trojnacki outer loops.
        # posture_rho = k1, posture_alpha = k2, posture_beta = lambda2.
        phi = wrap_angle(-beta)
        cos_alpha = math.cos(alpha)
        v_raw = rho * gains.posture_rho * cos_alpha
        omega_raw = (
            gains.posture_rho * sinc(alpha) * cos_alpha * (alpha + gains.posture_beta * phi)
            + gains.posture_alpha * alpha
        )
    v, _ = saturate(v_raw, limits.max_v)
    omega, _ = saturate(omega_raw, limits.max_omega)
    return Command(v, omega)


# Instrada il calcolo del comando cinematico verso il controllore appropriato in base al task corrente.
def outer_command(
    task: str,
    method: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_frame: PathFrame | None,
    path_function: PathFunction | None,
    path_speed: float,
    limits: ControllerLimits,
    gains: KinematicGains,
) -> Command:
    if task == 'path_following':
        if path_frame is None or path_function is None:
            raise ValueError('Path following requires a path function and a path frame.')
        return path_command(method, state, path_frame, path_function, path_speed, limits, gains)
    if task == 'trajectory_tracking':
        return trajectory_command(method, state, reference, limits, gains)
    if task == 'posture_control':
        return posture_command(state, goal, limits, gains)
    if task == 'velocity_identification':
        v, _ = saturate(reference.v, limits.max_v)
        omega, _ = saturate(reference.omega, limits.max_omega)
        return Command(v, omega)
    raise ValueError(f'Unknown task: {task}')


# Calcola la funzione di Lyapunov associata al task corrente, usata nella costruzione del controllo backstepping.
def task_lyapunov(
    task: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_frame: PathFrame | None,
    gains: KinematicGains,
) -> float:
    if task == 'path_following':
        if path_frame is None:
            raise ValueError('A path frame is required.')
        return 0.5 * gains.path_normal * path_frame.cross_track**2 + 0.5 * path_frame.heading_error**2
    if task == 'trajectory_tracking':
        e1, e2, e3 = trajectory_error(state, reference)
        return 0.5 * (e1 * e1 + e2 * e2) + (1.0 - math.cos(e3))
    if task == 'posture_control':
        rho, alpha, beta = posture_coordinates(state, goal)
        phi = wrap_angle(-beta)
        return 0.5 * (rho * rho + gains.posture_beta * phi * phi + alpha * alpha)
    if task == 'velocity_identification':
        e_v = reference.v - state[3]
        e_w = reference.omega - state[4]
        return 0.5 * (e_v * e_v + e_w * e_w)
    raise ValueError(f'Unknown task: {task}')


# Calcola numericamente il gradiente della funzione di Lyapunov rispetto alle coordinate di posa del robot.
def lyapunov_gradient_pose(
    task: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_function: PathFunction | None,
    gains: KinematicGains,
) -> np.ndarray:
    """Numerical pose gradient of the outer-loop Lyapunov function."""
    if task == 'velocity_identification':
        return np.zeros(3, dtype=float)
    epsilon = 1.0e-5
    gradient = np.zeros(3, dtype=float)
    for index in range(3):
        plus = np.asarray(state, dtype=float).copy()
        minus = np.asarray(state, dtype=float).copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        if index == 2:
            plus[index] = wrap_angle(float(plus[index]))
            minus[index] = wrap_angle(float(minus[index]))
        plus_frame = path_function(plus) if task == 'path_following' and path_function else None
        minus_frame = path_function(minus) if task == 'path_following' and path_function else None
        plus_value = task_lyapunov(task, plus, reference, goal, plus_frame, gains)
        minus_value = task_lyapunov(task, minus, reference, goal, minus_frame, gains)
        gradient[index] = (plus_value - minus_value) / (2.0 * epsilon)
    return gradient


# Calcola le accelerazioni desiderate dell'inner loop backstepping combinando tracking di velocita e termine di accoppiamento Lyapunov.
def backstepping_acceleration(
    task: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_function: PathFunction | None,
    virtual_command: Command,
    virtual_acceleration: Command,
    gains: DynamicGains,
    kinematic_gains: KinematicGains,
) -> Command:
    v = float(state[3])
    omega = float(state[4])
    z = np.array([virtual_command.first - v, virtual_command.second - omega], dtype=float)

    if task == 'velocity_identification':
        return Command(
            virtual_acceleration.first + gains.backstepping_velocity * z[0],
            virtual_acceleration.second + gains.backstepping_yaw * z[1],
        )

    cross_term = backstepping_cross_term(task, state, reference, goal, path_function, kinematic_gains)
    return Command(
        virtual_acceleration.first + (gains.backstepping_velocity * z[0] - cross_term[0]) / gains.p_velocity,
        virtual_acceleration.second + (gains.backstepping_yaw * z[1] - cross_term[1]) / gains.p_yaw,
    )


# Calcola il termine di accoppiamento del backstepping proiettando il gradiente di Lyapunov sulla mappa cinematica degli ingressi.
def backstepping_cross_term(
    task: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_function: PathFunction | None,
    kinematic_gains: KinematicGains,
) -> np.ndarray:
    if task == 'velocity_identification':
        return np.zeros(2, dtype=float)

    gradient = lyapunov_gradient_pose(task, state, reference, goal, path_function, kinematic_gains)
    theta = float(state[2])
    input_map = np.array(
        [[math.cos(theta), 0.0], [math.sin(theta), 0.0], [0.0, 1.0]],
        dtype=float,
    )
    return input_map.T @ gradient


# Calcola forza longitudinale e coppia di imbardata con il controllore dinamico selezionato e applica le saturazioni finali.
def dynamic_torque(
    controller: str,
    task: str,
    state: np.ndarray,
    reference: ReducedReference,
    goal: np.ndarray,
    path_function: PathFunction | None,
    virtual_command: Command,
    virtual_acceleration: Command,
    model: PlantParameters,
    plant: PlantParameters,
    gains: DynamicGains,
    kinematic_gains: KinematicGains,
    limits: ControllerLimits,
    estimates: AdaptiveEstimates | None,
    dt: float,
) -> TorqueResult:
    v = float(state[3])
    omega = float(state[4])
    z_v = virtual_command.first - v
    z_w = virtual_command.second - omega

    if controller == 'independent_channel_pd':
        desired_acceleration = Command(0.0, 0.0)
        raw_force = 42.0 * z_v
        raw_torque = 18.0 * z_w
        regressor = (0.0, 0.0)
    elif controller == 'computed_torque':
        desired_acceleration = Command(
            virtual_acceleration.first + gains.velocity * z_v,
            virtual_acceleration.second + gains.yaw_rate * z_w,
        )
        raw_force = model.mass * desired_acceleration.first + model.linear_drag * v
        raw_torque = model.inertia * desired_acceleration.second + model.yaw_drag * omega
        regressor = (desired_acceleration.first, desired_acceleration.second)
    elif controller == 'backstepping':
        desired_acceleration = backstepping_acceleration(
            task,
            state,
            reference,
            goal,
            path_function,
            virtual_command,
            virtual_acceleration,
            gains,
            kinematic_gains,
        )
        raw_force = model.mass * desired_acceleration.first + model.linear_drag * v
        raw_torque = model.inertia * desired_acceleration.second + model.yaw_drag * omega
        regressor = (desired_acceleration.first, desired_acceleration.second)
    elif controller == 'adaptive_backstepping':
        if estimates is None:
            estimates = AdaptiveEstimates(
                0.60 * model.mass,
                0.55 * model.inertia,
                0.60 * model.linear_drag,
                0.55 * model.yaw_drag,
            )
        desired_acceleration = virtual_acceleration
        cross_term = backstepping_cross_term(task, state, reference, goal, path_function, kinematic_gains)
        raw_force = (
            estimates.mass * desired_acceleration.first
            + estimates.linear_drag * v
            + gains.robust_velocity * z_v
            - cross_term[0]
        )
        raw_torque = (
            estimates.inertia * desired_acceleration.second
            + estimates.yaw_drag * omega
            + gains.robust_yaw * z_w
            - cross_term[1]
        )
        estimates = AdaptiveEstimates(
            min(max(estimates.mass + dt * gains.gamma_mass * desired_acceleration.first * z_v, 5.0), 120.0),
            min(max(estimates.inertia + dt * gains.gamma_inertia * desired_acceleration.second * z_w, 0.4), 25.0),
            min(max(estimates.linear_drag + dt * gains.gamma_linear_drag * v * z_v, 0.02), 20.0),
            min(max(estimates.yaw_drag + dt * gains.gamma_yaw_drag * omega * z_w, 0.01), 8.0),
        )
        regressor = (desired_acceleration.first, desired_acceleration.second, v, omega)
    else:
        raise ValueError(f'Unknown dynamic controller: {controller}')

    force, force_sat = saturate(raw_force, limits.max_force)
    torque, torque_sat = saturate(raw_torque, limits.max_yaw_torque)
    return TorqueResult(
        raw=Command(float(raw_force), float(raw_torque)),
        applied=Command(force, torque),
        saturated=(force_sat, torque_sat),
        estimates=estimates,
        regressor=regressor,
        desired_acceleration=desired_acceleration,
    )
