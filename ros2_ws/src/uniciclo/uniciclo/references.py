# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

import math
from functools import partial
from typing import Callable

import numpy as np

from .math_utils import wrap_angle
from .model import PathFrame, ReducedReference

PathFunction = Callable[[np.ndarray], PathFrame]
ReferenceFunction = Callable[[float], ReducedReference]


# Calcola il frame di Frenet del path circolare nel punto associato allo stato corrente: determina punto proiettato
# sul cerchio, versori tangente e normale, curvatura, errore cross-track ed errore di heading da usare nel path
# following.
def circle_path_frame(
    state: np.ndarray,
    radius: float = 2.0,
    center_x: float = 0.0,
    center_y: float = 0.0,
    direction: float = 1.0,
) -> PathFrame:
    """Closest-point Frenet frame for a circular path."""
    x, y, theta = state[:3]
    dx = float(x - center_x)
    dy = float(y - center_y)
    distance = max(math.hypot(dx, dy), 1.0e-9)
    nx = dx / distance
    ny = dy / distance
    direction = 1.0 if direction >= 0.0 else -1.0
    tx = -direction * ny
    ty = direction * nx
    tangent = math.atan2(ty, tx)
    return PathFrame(
        x=center_x + radius * nx,
        y=center_y + radius * ny,
        theta=tangent,
        curvature=direction / radius,
        cross_track=distance - radius,
        heading_error=wrap_angle(float(theta - tangent)),
        normal_x=nx,
        normal_y=ny,
        tangent_x=tx,
        tangent_y=ty,
    )


# Restituisce una funzione di path circolare con raggio fissato, chiudendo il parametro `radius` in una callable che
# il controllore può interrogare a ogni passo per ottenere il relativo `PathFrame`.
def circle_path(radius: float = 2.0, direction: float = 1.0) -> PathFunction:
    return partial(circle_path_frame, radius=radius, direction=direction)


# Costruisce un riferimento statico nella posa assegnata, con velocità e accelerazioni desiderate nulle; viene usato
# quando il task richiede mantenimento o regolazione verso una configurazione fissa.
def stationary_reference(_t: float) -> ReducedReference:
    return ReducedReference(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


# Genera il riferimento temporale della traiettoria a otto: dalla parametrizzazione in funzione del tempo ricava posa,
# heading, velocità lineare, yaw rate e relative derivate necessarie sia al controllo cinematico sia al controllo
# dinamico.
def figure_eight_reference(t: float, scale: float = 2.2, rate: float = 0.20) -> ReducedReference:
    """Smooth figure-eight trajectory with velocity, acceleration and yaw acceleration."""
    phase = rate * t
    x = scale * math.sin(phase)
    y = scale * math.sin(phase) * math.cos(phase)
    x_dot = scale * rate * math.cos(phase)
    y_dot = scale * rate * math.cos(2.0 * phase)
    x_ddot = -scale * rate * rate * math.sin(phase)
    y_ddot = -2.0 * scale * rate * rate * math.sin(2.0 * phase)
    x_dddot = -scale * rate**3 * math.cos(phase)
    y_dddot = -4.0 * scale * rate**3 * math.cos(2.0 * phase)
    speed_sq = max(x_dot * x_dot + y_dot * y_dot, 1.0e-10)
    speed = math.sqrt(speed_sq)
    numerator = x_dot * y_ddot - y_dot * x_ddot
    numerator_dot = x_dot * y_dddot - y_dot * x_dddot
    denominator_dot = 2.0 * (x_dot * x_ddot + y_dot * y_ddot)
    omega = numerator / speed_sq
    alpha = (numerator_dot * speed_sq - numerator * denominator_dot) / (speed_sq * speed_sq)
    tangential_acceleration = (x_dot * x_ddot + y_dot * y_ddot) / speed
    return ReducedReference(
        v=speed,
        omega=omega,
        a=tangential_acceleration,
        alpha=alpha,
        x=x,
        y=y,
        theta=math.atan2(y_dot, x_dot),
    )


# Genera un riferimento di velocità appositamente variabile per gli esperimenti di identificazione, combinando
# componenti temporali che eccitano sia il canale longitudinale sia quello di imbardata e rendono osservabili i
# parametri dinamici adattativi.
def velocity_excitation_reference(t: float) -> ReducedReference:
    """Rich bounded velocity reference used by adaptive identification."""
    v = 0.70 + 0.25 * math.sin(0.67 * t) + 0.12 * math.sin(1.47 * t + 0.30)
    omega = 0.45 * math.sin(0.91 * t) + 0.22 * math.cos(0.37 * t)
    a = 0.25 * 0.67 * math.cos(0.67 * t) + 0.12 * 1.47 * math.cos(1.47 * t + 0.30)
    alpha = 0.45 * 0.91 * math.cos(0.91 * t) - 0.22 * 0.37 * math.sin(0.37 * t)
    return ReducedReference(v, omega, a, alpha, 0.0, 0.0, 0.0)


# Restituisce la posa obiettivo usata nell'esperimento di posture regulation, separando la definizione del goal dalla
# logica del controllore e mantenendo la stessa configurazione di riferimento tra simulazioni diverse.
def posture_goal() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0], dtype=float)
