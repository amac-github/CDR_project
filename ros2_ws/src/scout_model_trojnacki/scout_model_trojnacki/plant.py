# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Four-wheel Trojnacki plant implemented from the paper equations.

State order
-----------
``[x, y, psi, v_x, v_y, omega_z, omega_1..omega_4, i_1..i_4]``.

The implementation evaluates, at every derivative call:

* wheel-centre velocities, paper Eqs. (4)-(9);
* longitudinal/lateral slip, Eqs. (10)-(11);
* Dugoff contact forces, Eqs. (16)-(18);
* planar Newton-Euler dynamics, Eqs. (23)-(24);
* wheel spin dynamics, Eq. (26);
* DC drive dynamics, Eq. (28).

The normal loads of Eq. (14) depend on body acceleration.  A small fixed-point
iteration closes these two implicit equations.  No measured or pre-computed
trajectory is inserted in the plant.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .parameters import TrojnackiParameters, load_parameters

Array = np.ndarray


@dataclass(frozen=True)
# Raccoglie i blocchi in cui viene suddiviso lo stato completo del plant fisico: posa, velocità del corpo, velocità
# angolari delle quattro ruote e correnti dei quattro motori. Serve a rendere leggibili le equazioni senza perdere
# l'ordinamento del vettore di stato.
class StateBlocks:
    pose: Array
    body_velocity: Array
    wheel_speed: Array
    current: Array


# Implementa il plant fisico wheel-by-wheel di Trojnacki. A partire dalle quattro tensioni motore calcola correnti,
# coppie, dinamica ruote, slip, forze Dugoff ai contatti, risultante sul corpo e infine evoluzione della posa.
class TrojnackiPlant:
    state_size = 14
    input_size = 4

    # Memorizza i parametri fisici e numerici del modello e prepara le quantità geometriche costanti dei quattro
    # contatti, così i calcoli di cinematica ruota, forze e momenti possono essere eseguiti in modo coerente a ogni
    # passo.
    def __init__(self, parameters: TrojnackiParameters | None = None, *, parameter_file: str | Path | None = None):
        self.params = parameters or load_parameters(parameter_file)

    @staticmethod
    # Concatena i quattro blocchi fisici dello stato in un unico vettore NumPy con l'ordinamento previsto
    # dall'integratore e dalle funzioni dinamiche.
    def pack(pose: Array, body_velocity: Array, wheel_speed: Array, current: Array) -> Array:
        return np.concatenate(tuple(np.asarray(block, dtype=float).reshape(-1) for block in (pose, body_velocity, wheel_speed, current)))

    @staticmethod
    # Separa il vettore di stato nei blocchi `StateBlocks`, permettendo alle equazioni di lavorare direttamente con
    # posa, velocità corpo, ruote e correnti.
    def unpack(state: Array) -> StateBlocks:
        x = np.asarray(state, dtype=float).reshape(14)
        return StateBlocks(x[:3], x[3:6], x[6:10], x[10:14])

    # Crea una copia del plant modificando soltanto i parametri elettrici del drive, così è possibile simulare
    # mismatch su resistenza e contro-EMF senza cambiare geometria, pneumatici o parametri meccanici.
    def clone_with_electrical_parameters(self, *, resistance: float, back_emf: float) -> "TrojnackiPlant":
        return TrojnackiPlant(self.params.with_electrical_parameters(resistance=resistance, back_emf=back_emf))

    # Costruisce la matrice di ingresso affine del modello, mostrando che le quattro tensioni agiscono direttamente
    # solo sulle derivate delle correnti motore attraverso l'induttanza del drive.
    def input_matrix(self) -> Array:
        matrix = np.zeros((14, 4))
        matrix[10:14, :] = np.eye(4) / self.params.drive.inductance
        return matrix

    # Calcola la dinamica autonoma del plant ponendo a zero le tensioni. È il termine f(x) della forma affine x_dot =
    # f(x) + G u usata nelle analisi strutturali e nelle verifiche del modello.
    def drift(self, state: Array) -> Array:
        return self.dynamics(state, np.zeros(4))

    # Calcola per ogni ruota la velocità locale del punto di contatto nel frame del corpo, combinando velocità
    # traslazionale e contributo di imbardata in funzione della posizione geometrica della ruota.
    def _wheel_kinematics(self, blocks: StateBlocks) -> tuple[Array, Array]:
        positions = self.params.geometry.wheel_positions
        vx, vy, yaw_rate = blocks.body_velocity
        return vx - yaw_rate * positions[:, 1], vy + yaw_rate * positions[:, 0]

    # Calcola slip longitudinale e laterale confrontando la velocità periferica della ruota con la velocità locale del
    # contatto, applicando le regolarizzazioni numeriche necessarie vicino alla velocità nulla.
    def _slip(self, longitudinal_velocity: Array, lateral_velocity: Array, wheel_speed: Array) -> tuple[Array, Array, Array]:
        radius = self.params.geometry.wheel_radius
        circumferential = radius * wheel_speed
        floor = self.params.numerics.speed_floor
        abs_center = np.sqrt(longitudinal_velocity**2 + floor**2)
        abs_tread = np.sqrt(circumferential**2 + floor**2)
        # Differentiable approximation of max(|v_Ax|, |r omega|), used only to
        # remove the singularity at zero velocity in paper Eq. (10).
        denominator = 0.5 * (abs_center + abs_tread + np.sqrt((abs_center - abs_tread) ** 2 + floor**2))
        slip_ratio = np.clip((circumferential - longitudinal_velocity) / denominator, -0.95, 0.95)
        slip_angle = np.arctan2(lateral_velocity, abs_center)
        slip_velocity = np.column_stack((longitudinal_velocity - circumferential, lateral_velocity))
        return slip_ratio, slip_angle, slip_velocity

    # Calcola i carichi verticali sulle quattro ruote a partire da peso, geometria e accelerazioni del corpo,
    # includendo il trasferimento di carico longitudinale e laterale previsto dal modello.
    def _normal_loads(self, acceleration: Array) -> Array:
        p = self.params
        ax, ay = acceleration
        positions = p.geometry.wheel_positions
        lever = float(np.mean(p.geometry.wheel_radius)) + p.body.center_of_mass_height
        loads = np.full(4, p.body.mass * p.body.gravity / 4.0)
        loads -= p.body.mass * ay * lever * np.sign(positions[:, 1]) / (2.0 * p.geometry.track_width)
        loads -= p.body.mass * ax * lever * np.sign(positions[:, 0]) / (2.0 * p.geometry.wheelbase)
        minimum = 0.02 * p.body.mass * p.body.gravity / 4.0
        loads = np.maximum(loads, minimum)
        return loads * (p.body.mass * p.body.gravity / np.sum(loads))

    # Applica il modello di pneumatico Dugoff per trasformare slip, rigidezze, carico normale e coefficiente di
    # attrito nelle forze longitudinali e laterali generate da ciascun contatto.
    def _dugoff_forces(self, normal_load: Array, slip_ratio: Array, slip_angle: Array, longitudinal_velocity: Array) -> tuple[Array, Array]:
        tire = self.params.tire
        tangent = np.tan(slip_angle)
        slip_speed = np.abs(longitudinal_velocity) * np.sqrt(slip_ratio**2 + tangent**2)
        friction = np.maximum(0.05, tire.friction * (1.0 - tire.friction_speed_slope * slip_speed))
        longitudinal_term = tire.longitudinal_stiffness * slip_ratio
        lateral_term = tire.lateral_stiffness * tangent
        combined = np.sqrt(longitudinal_term**2 + lateral_term**2 + 1.0e-18)
        z = friction * normal_load * (1.0 - slip_ratio) / (2.0 * combined)
        saturation = np.where(z < 1.0, z * (2.0 - z), 1.0)
        denominator = np.maximum(1.0 - slip_ratio, 0.05)
        return longitudinal_term * saturation / denominator, -lateral_term * saturation / denominator

    # Esegue il calcolo completo del contatto ruota-terreno per lo stato corrente: cinematica locale, slip, carichi
    # normali e forze Dugoff. Restituisce le grandezze di contatto usate successivamente nella dinamica di ruote e
    # corpo.
    def contact(self, state: Array) -> dict[str, Array]:
        """Solve the acceleration/load closure and return wheel-contact data."""
        blocks = self.unpack(state)
        v_ax, v_ay = self._wheel_kinematics(blocks)
        slip_ratio, slip_angle, slip_velocity = self._slip(v_ax, v_ay, blocks.wheel_speed)
        acceleration = np.zeros(2)
        relaxation = self.params.numerics.contact_relaxation
        for _ in range(self.params.numerics.contact_iterations):
            normal = self._normal_loads(acceleration)
            force_x, force_y = self._dugoff_forces(normal, slip_ratio, slip_angle, v_ax)
            slip_speed = np.linalg.norm(slip_velocity, axis=1)
            fade = slip_speed / np.sqrt(slip_speed**2 + self.params.numerics.slip_force_fade**2)
            force_x = force_x * fade
            force_y = force_y * fade
            updated = np.array([np.sum(force_x), np.sum(force_y)]) / self.params.body.mass
            if np.linalg.norm(updated - acceleration) <= self.params.numerics.contact_tolerance:
                acceleration = updated
                break
            acceleration = (1.0 - relaxation) * acceleration + relaxation * updated
        normal = self._normal_loads(acceleration)
        force_x, force_y = self._dugoff_forces(normal, slip_ratio, slip_angle, v_ax)
        slip_speed = np.linalg.norm(slip_velocity, axis=1)
        fade = slip_speed / np.sqrt(slip_speed**2 + self.params.numerics.slip_force_fade**2)
        force_x = force_x * fade
        force_y = force_y * fade
        deflection = np.clip(normal / self.params.wheel.radial_stiffness, 0.0, 0.99 * self.params.geometry.wheel_radius)
        contact_length = 2.0 * np.sqrt(np.maximum(2.0 * self.params.geometry.wheel_radius * deflection - deflection**2, 0.0))
        contact_radius = 0.25 * np.sqrt(contact_length**2 + self.params.geometry.wheel_width**2)
        yaw_moment = -self.params.wheel.contact_yaw_friction * normal * contact_radius * np.tanh(
            self.params.numerics.smooth_sign_gain * blocks.body_velocity[2]
        )
        return {
            "v_Aix": v_ax,
            "v_Aiy": v_ay,
            "slip_ratio": slip_ratio,
            "slip_angle": slip_angle,
            "slip_velocity": slip_velocity,
            "F_Aix": force_x,
            "F_Aiy": force_y,
            "F_Aiz": normal,
            "T_Aiz": yaw_moment,
        }

    # Converte le forze longitudinali calcolate al contatto nelle coppie resistenti applicate alle singole ruote,
    # includendo raggio ruota e resistenza al rotolamento.
    def _wheel_load_from_contact(self, blocks: StateBlocks, data: dict[str, Array]) -> Array:
        radius = self.params.geometry.wheel_radius
        rolling = data["F_Aiz"] * radius * self.params.wheel.rolling_resistance * np.tanh(
            self.params.numerics.smooth_sign_gain * blocks.wheel_speed
        )
        return data["F_Aix"] * radius + rolling

    # Espone pubblicamente il calcolo delle coppie di carico ruota a partire da un risultato di contatto già
    # disponibile, evitando di ricalcolare slip e forze.
    def wheel_load_from_contact(self, state: Array, contact: dict[str, Array]) -> Array:
        """Return the four resisting wheel torques for a precomputed contact."""
        return self._wheel_load_from_contact(self.unpack(state), contact)

    # Calcola direttamente le coppie resistenti sulle quattro ruote a partire dallo stato, richiamando internamente il
    # modello di contatto quando il risultato non è già disponibile.
    def wheel_load(self, state: Array) -> Array:
        """Return the four resisting wheel torques."""
        contact = self.contact(state)
        return self.wheel_load_from_contact(state, contact)

    # Calcola la derivata completa dello stato sotto le quattro tensioni applicate: dinamica elettrica delle correnti,
    # coppie motore, accelerazioni ruota, forze di contatto, accelerazioni del corpo e cinematica della posa.
    def dynamics(self, state: Array, voltage: Array) -> Array:
        blocks = self.unpack(state)
        voltage = np.asarray(voltage, dtype=float).reshape(4)
        p = self.params
        data = self.contact(state)
        psi = float(blocks.pose[2])
        vx, vy, yaw_rate = blocks.body_velocity

        pose_dot = np.array([
            math.cos(psi) * vx - math.sin(psi) * vy,
            math.sin(psi) * vx + math.cos(psi) * vy,
            yaw_rate,
        ])
        force_x = data["F_Aix"]
        force_y = data["F_Aiy"]
        acceleration_body = np.array([
            np.sum(force_x) / p.body.mass + yaw_rate * vy,
            np.sum(force_y) / p.body.mass - yaw_rate * vx,
        ])
        positions = p.geometry.wheel_positions
        yaw_acceleration = np.sum(positions[:, 0] * force_y - positions[:, 1] * force_x + data["T_Aiz"]) / p.body.yaw_inertia
        body_dot = np.array([acceleration_body[0], acceleration_body[1], yaw_acceleration])

        torque = p.drive.torque_gain * blocks.current
        wheel_dot = (torque - self._wheel_load_from_contact(blocks, data)) / p.wheel.spin_inertia
        current_dot = (
            voltage
            - p.drive.resistance * blocks.current
            - p.drive.back_emf * p.drive.gear_ratio * blocks.wheel_speed
        ) / p.drive.inductance
        return self.pack(pose_dot, body_dot, wheel_dot, current_dot)

    # Calcola e raccoglie in un'unica struttura le principali grandezze fisiche istantanee del plant, come contatto,
    # slip, carichi, forze e segnali del drive, senza avanzare la simulazione. Viene usato per diagnostica e analisi
    # dei risultati.
    def snapshot(self, state: Array) -> dict[str, Array]:
        return self.contact(state)

    # Integra il plant fisico per un passo `dt` con Runge-Kutta del quarto ordine, mantenendo costanti le quattro
    # tensioni durante i sottopassi e restituendo lo stato aggiornato con heading normalizzato.
    def rk4(self, state: Array, voltage: Array, dt: float) -> Array:
        x = np.asarray(state, dtype=float)
        u = np.asarray(voltage, dtype=float)
        k1 = self.dynamics(x, u)
        k2 = self.dynamics(x + 0.5 * dt * k1, u)
        k3 = self.dynamics(x + 0.5 * dt * k2, u)
        k4 = self.dynamics(x + dt * k3, u)
        next_state = x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        next_state[2] = (next_state[2] + np.pi) % (2.0 * np.pi) - np.pi
        return next_state
