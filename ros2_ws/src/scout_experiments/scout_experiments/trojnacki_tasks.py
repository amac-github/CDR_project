# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Smooth posture, trajectory and path references for Trojnacki control.

Every sample exposes world-frame pose derivatives up to jerk.  These are the
orders required by the exact voltage-level computed-torque and by the final
backstepping extension; no reference derivative is reconstructed with finite
differences inside the controller.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from scout_model_trojnacki import ControlOrientedTrojnackiPlant, wrap_angle

Array = np.ndarray


# Raccoglie un campione completo del task Trojnacki: posa, velocità, accelerazioni e dati geometrici utilizzati dal
# controllore al tempo corrente.
@dataclass(frozen=True)
class TaskSample:
    q_ref: Array
    nu_ref: Array
    nu_ref_dot: Array
    mode: str
    path_error: float = 0.0
    path_heading_error: float = 0.0
    q_ref_dot: Array = None  # type: ignore[assignment]
    q_ref_ddot: Array = None  # type: ignore[assignment]
    q_ref_jerk: Array = None  # type: ignore[assignment]

    # Converte e valida gli array del campione dopo la costruzione, garantendo dimensioni coerenti prima che il
    # riferimento raggiunga il controllore.
    def __post_init__(self) -> None:
        # Backward-compatible defaults for any external task implementation.
        if self.q_ref_dot is None:
            object.__setattr__(self, "q_ref_dot", np.zeros(3))
        if self.q_ref_ddot is None:
            object.__setattr__(self, "q_ref_ddot", np.zeros(3))
        if self.q_ref_jerk is None:
            object.__setattr__(self, "q_ref_jerk", np.zeros(3))


# Definisce l'interfaccia comune dei task Trojnacki, con metodi per reset, posa iniziale e generazione del
# riferimento al tempo corrente.
class Task:
    name = ""
    title = ""
    duration = 0.0

    # Azzera la memoria interna di `Task` prima di un nuovo esperimento, evitando che cache, progressi o stime del
    # run precedente influenzino il successivo.
    def reset(self) -> None:
        """Reset task-internal state before a new simulation."""

    # Restituisce la posa da cui deve partire il task `Task`, mantenendo la stessa condizione iniziale per tutti i
    # controllori confrontati.
    def initial_pose(self) -> Array:
        raise NotImplementedError

    # Genera il campione di riferimento di `Task` al tempo corrente usando tempo e stato disponibili, restituendo le
    # grandezze necessarie al controllore.
    def sample(self, t: float, state: Array, plant: ControlOrientedTrojnackiPlant) -> TaskSample:
        raise NotImplementedError


# Costruisce la trasformazione di rotazione planare usata nella definizione dei task Trojnacki di postura,
# trajectory tracking e path following per passare tra frame mondo e frame corpo.
def _rotation(psi: float) -> Array:
    c = math.cos(float(psi))
    s = math.sin(float(psi))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# Costruisce la matrice antisimmetrica associata alla velocità angolare, usata nelle derivate di vettori espressi
# nel frame rotante.
def _omega_matrix(yaw_rate: float) -> Array:
    w = float(yaw_rate)
    return np.array([[0.0, -w, 0.0], [w, 0.0, 0.0], [0.0, 0.0, 0.0]])


# Calcola il prodotto vettoriale scalare tra due vettori del piano, usato nelle formule geometriche di curvatura e
# orientamento.
def _cross2(a: Array, b: Array) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


# Ricava heading, yaw rate e yaw acceleration da velocità e accelerazioni cartesiane del riferimento, mantenendo
# continuità della direzione di moto.
def _angle_kinematics(g: Array, g1: Array, g2: Array, g3: Array) -> tuple[float, float, float, float]:
    """Angle of a nonzero planar vector and its first three derivatives."""
    norm_sq = max(float(g @ g), 1.0e-14)
    numerator = _cross2(g, g1)
    norm_sq_dot = 2.0 * float(g @ g1)
    numerator_dot = _cross2(g, g2)
    norm_sq_ddot = 2.0 * float(g1 @ g1 + g @ g2)
    numerator_ddot = _cross2(g1, g2) + _cross2(g, g3)
    angle = math.atan2(float(g[1]), float(g[0]))
    angle_dot = numerator / norm_sq
    angle_ddot = numerator_dot / norm_sq - numerator * norm_sq_dot / norm_sq**2
    angle_jerk = (
        numerator_ddot / norm_sq
        - 2.0 * numerator_dot * norm_sq_dot / norm_sq**2
        - numerator * norm_sq_ddot / norm_sq**2
        + 2.0 * numerator * norm_sq_dot**2 / norm_sq**3
    )
    return angle, angle_dot, angle_ddot, angle_jerk


# Converte la cinematica cartesiana della traiettoria nel riferimento di velocità e accelerazione espresso nel frame
# del corpo.
def _body_reference(q_ref: Array, q_dot: Array, q_ddot: Array) -> tuple[Array, Array]:
    rotation = _rotation(float(q_ref[2]))
    nu = rotation.T @ q_dot
    nu_dot = rotation.T @ q_ddot - _omega_matrix(float(q_dot[2])) @ nu
    return nu, nu_dot


# Calcola posizione e derivate della figura a otto rispetto al parametro geometrico, fornendo la base analitica sia
# per trajectory tracking sia per path following.
def _figure_eight_geometry(theta: float, a: float, b: float) -> tuple[Array, Array, Array, Array, Array]:
    position = np.array([a * math.sin(theta), b * math.sin(2.0 * theta)])
    p1 = np.array([a * math.cos(theta), 2.0 * b * math.cos(2.0 * theta)])
    p2 = np.array([-a * math.sin(theta), -4.0 * b * math.sin(2.0 * theta)])
    p3 = np.array([-a * math.cos(theta), -8.0 * b * math.cos(2.0 * theta)])
    p4 = np.array([a * math.sin(theta), 16.0 * b * math.sin(2.0 * theta)])
    return position, p1, p2, p3, p4


# Definisce un task di regolazione verso una posa fissa, con riferimento di velocità e accelerazione nullo al goal.
class PostureTask(Task):
    name = "posture"
    title = "controllo di postura"
    duration = 18.0

    # Restituisce la posa da cui deve partire il task `PostureTask`, mantenendo la stessa condizione iniziale per
    # tutti i controllori confrontati.
    def initial_pose(self) -> Array:
        return np.array([-0.50, 0.30, -0.50])

    # Restituisce al tempo corrente la posa obiettivo fissa e i riferimenti dinamici nulli usati dalla regolazione
    # di postura.
    def sample(self, t: float, state: Array, plant: ControlOrientedTrojnackiPlant) -> TaskSample:
        del t, state, plant
        zero = np.zeros(3)
        return TaskSample(
            np.zeros(3), zero, zero, "posture", q_ref_dot=zero, q_ref_ddot=zero, q_ref_jerk=zero
        )


# Genera una figura a otto temporizzata: il parametro geometrico è imposto dal tempo e determina direttamente dove
# il rover dovrebbe trovarsi a ogni istante.
class FigureEightTrajectory(Task):
    name = "trajectory8"
    title = "trajectory tracking a otto da condizione iniziale lontana"
    ramp_duration = 3.0
    cruise_duration = 44.0
    motion_duration = 2.0 * ramp_duration + cruise_duration
    duration = motion_duration + 6.0

    # Inizializza `FigureEightTrajectory` memorizzando i parametri di costruzione (a, b, initial_phase) e preparando
    # cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(self, a: float = 1.15, b: float = 0.75, initial_phase: float = 0.5 * math.pi) -> None:
        self.a = float(a)
        self.b = float(b)
        self.initial_phase = float(initial_phase)

    # Restituisce la posa da cui deve partire il task `FigureEightTrajectory`, mantenendo la stessa condizione
    # iniziale per tutti i controllori confrontati.
    def initial_pose(self) -> Array:
        # The reference starts moving immediately.  This initial condition is
        # deliberately far from it, so the transient is genuine trajectory
        # tracking and not a preceding point-stabilisation manoeuvre.
        return np.array([-2.10, -1.45, 0.35])

    # Calcola parametro della curva e sue derivate temporali con una legge regolare di avvio, così il riferimento
    # non introduce accelerazioni discontinue.
    def _time_law(self, t: float) -> tuple[float, float, float, float, float]:
        # A C^3 speed profile begins at t=0, reaches constant speed after a
        # short ramp and is symmetrically stopped at the end.  The integral is
        # selected so that the moving reference completes exactly one lap.
        ramp = self.ramp_duration
        cruise = self.cruise_duration
        effective_time = cruise + ramp  # two half-area ramps
        omega = 2.0 * math.pi / effective_time
        instant = float(np.clip(t, 0.0, self.motion_duration))

        # Calcola una transizione polinomiale liscia usata per attivare gradualmente un riferimento senza introdurre
        # discontinuità.
        def smoothstep(u: float) -> tuple[float, float, float, float, float]:
            u = float(np.clip(u, 0.0, 1.0))
            s = 35.0 * u**4 - 84.0 * u**5 + 70.0 * u**6 - 20.0 * u**7
            s1 = 140.0 * u**3 - 420.0 * u**4 + 420.0 * u**5 - 140.0 * u**6
            s2 = 420.0 * u**2 - 1680.0 * u**3 + 2100.0 * u**4 - 840.0 * u**5
            s3 = 840.0 * u - 5040.0 * u**2 + 8400.0 * u**3 - 4200.0 * u**4
            integral = 7.0 * u**5 - 14.0 * u**6 + 10.0 * u**7 - 2.5 * u**8
            return s, s1, s2, s3, integral

        if instant < ramp:
            u = instant / ramp
            s, s1, s2, s3, integral = smoothstep(u)
            theta = self.initial_phase + omega * ramp * integral
            return theta, omega * s, omega * s1 / ramp, omega * s2 / ramp**2, omega * s3 / ramp**3

        if instant < ramp + cruise:
            elapsed = instant - ramp
            theta = self.initial_phase + omega * (0.5 * ramp + elapsed)
            return theta, omega, 0.0, 0.0, 0.0

        if instant < self.motion_duration:
            elapsed = instant - ramp - cruise
            u = elapsed / ramp
            s, s1, s2, s3, integral = smoothstep(u)
            theta = self.initial_phase + omega * (
                0.5 * ramp + cruise + ramp * (u - integral)
            )
            return (
                theta,
                omega * (1.0 - s),
                -omega * s1 / ramp,
                -omega * s2 / ramp**2,
                -omega * s3 / ramp**3,
            )

        return self.initial_phase + 2.0 * math.pi, 0.0, 0.0, 0.0, 0.0

    # Valuta la figura a otto alla fase temporale corrente e restituisce posa, velocità e accelerazioni desiderate
    # del corpo.
    def sample(self, t: float, state: Array, plant: ControlOrientedTrojnackiPlant) -> TaskSample:
        del state, plant
        theta, th1, th2, th3, th4 = self._time_law(float(t))
        position, p1, p2, p3, p4 = _figure_eight_geometry(theta, self.a, self.b)
        position_dot = p1 * th1
        position_ddot = p2 * th1**2 + p1 * th2
        position_jerk = p3 * th1**3 + 3.0 * p2 * th1 * th2 + p1 * th3

        tangent_1 = p2 * th1
        tangent_2 = p3 * th1**2 + p2 * th2
        tangent_3 = p4 * th1**3 + 3.0 * p3 * th1 * th2 + p2 * th3
        yaw, yaw_rate, yaw_acceleration, yaw_jerk = _angle_kinematics(
            p1, tangent_1, tangent_2, tangent_3
        )

        q_ref = np.array([position[0], position[1], yaw])
        q_dot = np.array([position_dot[0], position_dot[1], yaw_rate])
        q_ddot = np.array([position_ddot[0], position_ddot[1], yaw_acceleration])
        q_jerk = np.array([position_jerk[0], position_jerk[1], yaw_jerk])
        nu_ref, nu_ref_dot = _body_reference(q_ref, q_dot, q_ddot)
        return TaskSample(
            q_ref,
            nu_ref,
            nu_ref_dot,
            "trajectory",
            q_ref_dot=q_dot,
            q_ref_ddot=q_ddot,
            q_ref_jerk=q_jerk,
        )


# Definisce la figura a otto come percorso geometrico non temporizzato e mantiene una proiezione continua del rover
# per il path following.
class FigureEightPath(Task):
    """Geometric figure-eight with a smooth controller-selected progression."""

    name = "path8"
    title = "path following a otto con aggancio da lontano"
    duration = 58.0

    # Inizializza `FigureEightPath` memorizzando i parametri di costruzione (a, b, speed) e preparando cache,
    # guadagni o stato interno necessari ai passi successivi.
    def __init__(self, a: float = 1.15, b: float = 0.75, speed: float = 0.30) -> None:
        self.a = float(a)
        self.b = float(b)
        self.speed = float(speed)
        self.ramp_duration = 3.0
        self.stop_start = 45.0
        self.stop_end = 52.0
        self.theta_grid = np.linspace(0.0, 2.0 * np.pi, 4800, endpoint=False)
        self.path = np.column_stack(
            [self.a * np.sin(self.theta_grid), self.b * np.sin(2.0 * self.theta_grid)]
        )
        self._projection_index: int | None = None

    # Azzera la memoria interna di `FigureEightPath` prima di un nuovo esperimento, evitando che cache, progressi o
    # stime del run precedente influenzino il successivo.
    def reset(self) -> None:
        self._projection_index = None

    # Trova il punto del path più coerente con la posizione corrente limitando la ricerca attorno al progresso
    # precedente per evitare salti tra i due lobi.
    def _project_index(self, position: Array) -> int:
        if self._projection_index is None:
            self._projection_index = int(np.argmin(np.sum((self.path - position) ** 2, axis=1)))
            return self._projection_index
        count = len(self.path)
        offsets = np.arange(-8, 121)
        candidates = (self._projection_index + offsets) % count
        distances = np.sum((self.path[candidates] - position) ** 2, axis=1)
        self._projection_index = int(candidates[int(np.argmin(distances))])
        return self._projection_index

    # Calcola la velocità di avanzamento desiderata lungo il path in funzione della geometria e della fase della
    # manovra.
    def _speed_profile(self, t: float) -> tuple[float, float, float]:
        if t < self.ramp_duration:
            phase = t / self.ramp_duration
            # Quintic ramp: speed, acceleration and jerk are continuous.
            h = 10.0 * phase**3 - 15.0 * phase**4 + 6.0 * phase**5
            h1 = (30.0 * phase**2 - 60.0 * phase**3 + 30.0 * phase**4) / self.ramp_duration
            h2 = (60.0 * phase - 180.0 * phase**2 + 120.0 * phase**3) / self.ramp_duration**2
            return self.speed * h, self.speed * h1, self.speed * h2
        if t < self.stop_start:
            return self.speed, 0.0, 0.0
        if t >= self.stop_end:
            return 0.0, 0.0, 0.0
        duration = self.stop_end - self.stop_start
        phase = (t - self.stop_start) / duration
        argument = math.pi * phase
        speed = 0.5 * self.speed * (1.0 + math.cos(argument))
        speed_dot = -0.5 * self.speed * (math.pi / duration) * math.sin(argument)
        speed_ddot = -0.5 * self.speed * (math.pi / duration) ** 2 * math.cos(argument)
        return speed, speed_dot, speed_ddot

    # Restituisce la posa da cui deve partire il task `FigureEightPath`, mantenendo la stessa condizione iniziale
    # per tutti i controllori confrontati.
    def initial_pose(self) -> Array:
        return np.array([-2.10, -1.45, 0.35])

    # Proietta lo stato corrente sul path e costruisce il riferimento locale di posa, velocità e accelerazione usato
    # dal controllore.
    def sample(self, t: float, state: Array, plant: ControlOrientedTrojnackiPlant) -> TaskSample:
        unpacked = plant.unpack(state)
        pose = unpacked.pose if hasattr(unpacked, "pose") else unpacked[0]
        index = self._project_index(pose[:2])
        theta = float(self.theta_grid[index])
        position, p1, p2, p3, p4 = _figure_eight_geometry(theta, self.a, self.b)
        speed, speed_dot, speed_ddot = self._speed_profile(float(t))

        metric = max(float(np.linalg.norm(p1)), 1.0e-10)
        metric_1 = float(p1 @ p2) / metric
        metric_2 = (
            float(p2 @ p2 + p1 @ p3) / metric
            - float(p1 @ p2) ** 2 / metric**3
        )
        th1 = speed / metric
        th2 = (speed_dot - metric_1 * th1**2) / metric
        th3 = (speed_ddot - metric_2 * th1**3 - 3.0 * metric_1 * th1 * th2) / metric

        position_dot = p1 * th1
        position_ddot = p2 * th1**2 + p1 * th2
        position_jerk = p3 * th1**3 + 3.0 * p2 * th1 * th2 + p1 * th3
        tangent_1 = p2 * th1
        tangent_2 = p3 * th1**2 + p2 * th2
        tangent_3 = p4 * th1**3 + 3.0 * p3 * th1 * th2 + p2 * th3
        yaw, yaw_rate, yaw_acceleration, yaw_jerk = _angle_kinematics(
            p1, tangent_1, tangent_2, tangent_3
        )

        q_ref = np.array([position[0], position[1], yaw])
        q_dot = np.array([position_dot[0], position_dot[1], yaw_rate])
        q_ddot = np.array([position_ddot[0], position_ddot[1], yaw_acceleration])
        q_jerk = np.array([position_jerk[0], position_jerk[1], yaw_jerk])
        nu_ref, nu_ref_dot = _body_reference(q_ref, q_dot, q_ddot)
        path_error = float(np.linalg.norm(pose[:2] - position))
        return TaskSample(
            q_ref,
            nu_ref,
            nu_ref_dot,
            "path",
            path_error,
            wrap_angle(yaw - pose[2]),
            q_ref_dot=q_dot,
            q_ref_ddot=q_ddot,
            q_ref_jerk=q_jerk,
        )


TASKS = {
    "posture": PostureTask(),
    "trajectory8": FigureEightTrajectory(),
    "path8": FigureEightPath(),
}


__all__ = [
    "FigureEightPath",
    "FigureEightTrajectory",
    "PostureTask",
    "TASKS",
    "TaskSample",
]
