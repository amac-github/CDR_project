# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .math_utils import wrap_angle


@dataclass(frozen=True)
# Contiene i parametri del modello dinamico ridotto dell'uniciclo: massa, inerzia d'imbardata e coefficienti di
# smorzamento lineare e angolare che legano forza e coppia alle accelerazioni del corpo.
class PlantParameters:
    # Scout Mini bare chassis values used in the unicycle reduction.
    # mass comes from the AgileX user manual; inertia is estimated from
    # the rectangular footprint L x W because the datasheet does not provide Iz.
    mass: float = 20.0
    inertia: float = 1.29101944
    linear_drag: float = 2.0
    yaw_drag: float = 0.25


@dataclass(frozen=True)
# Raccoglie le dimensioni geometriche del rover usate per passare dalla cinematica del corpo alle velocità e ai
# vincoli delle singole ruote, in particolare passo, carreggiata e raggio ruota.
class Geometry:
    wheelbase: float = 0.452
    track_width: float = 0.450
    wheel_radius: float = 0.0875


@dataclass
# Memorizza le stime online dei parametri dinamici usate dall'adaptive backstepping, mantenendo separati i valori
# stimati da quelli reali del plant.
class AdaptiveEstimates:
    mass: float
    inertia: float
    linear_drag: float = 1.0
    yaw_drag: float = 0.25


@dataclass(frozen=True)
# Rappresenta una coppia di comandi scalari. Nel livello cinematico contiene tipicamente velocità lineare e angolare;
# nel livello dinamico viene riutilizzata per forza longitudinale e coppia d'imbardata.
class Command:
    first: float
    second: float


@dataclass(frozen=True)
# Raccoglie il riferimento ridotto usato dai controllori: posa desiderata, velocità lineare e angolare e relative
# derivate, così outer loop e inner loop condividono una struttura dati unica.
class ReducedReference:
    v: float
    omega: float
    a: float
    alpha: float
    x: float
    y: float
    theta: float


@dataclass(frozen=True)
# Descrive localmente il path rispetto al robot: punto proiettato, versore tangente e normale, curvatura, errore
# cross-track e errore di heading. È la struttura usata dalle leggi di path following.
class PathFrame:
    x: float
    y: float
    theta: float
    curvature: float
    cross_track: float
    heading_error: float
    normal_x: float
    normal_y: float
    tangent_x: float
    tangent_y: float


# Implementa la cinematica dell'uniciclo ideale: converte il comando [v, omega] nelle derivate della posa [x_dot,
# y_dot, theta_dot] usando l'orientamento corrente del robot.
def kinematic_derivative(state: np.ndarray, command: Command) -> np.ndarray:
    _x, _y, theta = state[:3]
    return np.array(
        [command.first * math.cos(theta), command.first * math.sin(theta), command.second],
        dtype=float,
    )


# Implementa il modello dinamico ridotto a cinque stati. Propaga posa, velocità lineare e yaw rate applicando forza e
# coppia, includendo i termini dissipativi definiti nei parametri del plant.
def dynamic_derivative(
    state: np.ndarray,
    command: Command,
    plant: PlantParameters,
    disturbance: Command = Command(0.0, 0.0),
) -> np.ndarray:
    _x, _y, theta, v, omega = state
    force = command.first + disturbance.first - plant.linear_drag * v
    yaw_torque = command.second + disturbance.second - plant.yaw_drag * omega
    return np.array(
        [
            v * math.cos(theta),
            v * math.sin(theta),
            omega,
            force / plant.mass,
            yaw_torque / plant.inertia,
        ],
        dtype=float,
    )


# Normalizza la componente angolare dello stato dopo l'integrazione numerica, evitando che l'heading cresca
# indefinitamente oltre l'intervallo principale.
def normalize_state_angles(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=float).copy()
    state[2] = wrap_angle(float(state[2]))
    return state


# Calcola l'errore di posa della traiettoria nel riferimento solidale al robot: trasforma la differenza cartesiana
# globale nel body frame e normalizza l'errore di orientamento. È l'errore usato dal trajectory tracking.
def body_pose_error(state: np.ndarray, reference: ReducedReference) -> np.ndarray:
    x, y, theta = state[:3]
    dx = reference.x - x
    dy = reference.y - y
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array(
        [c * dx + s * dy, -s * dx + c * dy, wrap_angle(reference.theta - theta)],
        dtype=float,
    )


# Trasforma l'errore rispetto a una posa obiettivo nelle coordinate polari [rho, alpha, beta] usate dalla legge non
# lineare di posture regulation.
def posture_coordinates(state: np.ndarray, goal: np.ndarray) -> tuple[float, float, float]:
    x, y, theta = state[:3]
    gx, gy, gtheta = goal
    dx = gx - x
    dy = gy - y
    rho = math.hypot(dx, dy)
    gamma = math.atan2(dy, dx)
    alpha = wrap_angle(gamma - theta)
    beta = wrap_angle(gtheta - gamma)
    return rho, alpha, beta


# Calcola per ogni ruota la velocità laterale residua al punto di contatto generata dal moto del corpo. Serve a
# mostrare che, con quattro ruote fisse, una rotazione non può soddisfare simultaneamente il puro rotolamento laterale
# su tutti i contatti.
def wheel_lateral_residuals(vy: float, omega: float, geometry: Geometry) -> np.ndarray:
    half_length = 0.5 * geometry.wheelbase
    x_coordinates = np.array([half_length, half_length, -half_length, -half_length])
    return float(vy) + float(omega) * x_coordinates


# Calcola la velocità longitudinale richiesta a ciascuna delle quattro ruote a partire da velocità lineare e yaw rate
# del corpo, tenendo conto della carreggiata e convertendo poi tale velocità nella corrispondente velocità
# periferica/angolare quando richiesto dal chiamante.
def wheel_longitudinal_speeds(vx: float, omega: float, geometry: Geometry) -> np.ndarray:
    half_track = 0.5 * geometry.track_width
    y_coordinates = np.array([half_track, -half_track, half_track, -half_track])
    return float(vx) - float(omega) * y_coordinates
