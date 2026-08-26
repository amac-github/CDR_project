# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Controllers for the nominal Trojnacki wheel-drive model.

The implementation targets the differentiable 14-state model in
:mod:`scout_model_trojnacki.control_model`::

    q_dot     = R(psi) nu
    omega_dot = (k_t i - d(omega, nu)) / J_w
    nu_dot    = H omega_dot + k_s (H omega - nu)
    i_dot     = (u - R_a i - k_e n_d omega) / L_a.

``ComputedTorqueTrojnacki`` imposes a second-order wheel-speed error model.
``BacksteppingTrojnacki`` extends the kinematic reference through body
velocity and motor current while stabilizing the wheel null-space mode.
``AdaptiveBacksteppingTrojnacki`` uses a linearly parameterized electrical
model with a Lyapunov update and an optional finite-excitation correction.
Reference derivatives are supplied analytically by the task definitions.
"""

# These controllers target ControlOrientedTrojnackiPlant. Simulations using
# the wheel-ground model are implemented in trojnacki_physical.py and
# trojnacki_physical_audit.py.
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Protocol

import numpy as np

from scout_model_trojnacki import ControlOrientedTrojnackiPlant, wrap_angle

Array = np.ndarray


# Raccoglie il riferimento Trojnacki usato dall'outer loop, con posa desiderata, velocità e accelerazioni del corpo
# e informazioni specifiche del task.
class ReferenceSample(Protocol):
    q_ref: Array
    q_ref_dot: Array
    q_ref_ddot: Array
    q_ref_jerk: Array
    nu_ref: Array
    nu_ref_dot: Array
    mode: str
    path_error: float


# Raccoglie guadagni di posa, ruote, correnti, limiti di tensione e parametri dell'eccitazione persistente usati dai
# controllori Trojnacki.
@dataclass(frozen=True)
class TrojnackiGains:
    """Positive-definite design matrices used in the Lyapunov derivation."""

    # Kinematic CLF: Gamma = R^T(q) (q_d_dot + Lambda e).
    pose: Array = field(default_factory=lambda: np.array([1.8, 1.8, 2.2]))

    # Computed-torque wheel error: e_w_ddot + Kd e_w_dot + Kp e_w = 0.
    ct_wheel_kp: float = 900.0
    ct_wheel_kd: float = 60.0

    # Backstepping matrices.  P matrices are kept explicit so the implemented
    # equations correspond directly to rob2 Eq. (3.42).
    body_p: Array = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    body_k: Array = field(default_factory=lambda: np.array([7.0, 7.0, 8.0]))
    current_p: Array = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    current_k: Array = field(default_factory=lambda: np.array([85.0, 85.0, 90.0]))
    null_wheel_k: float = 8.0
    null_current_k: float = 90.0

    # Adaptive law theta_hat_dot = -Gamma * phi.
    gamma_resistance: float = 0.1645
    gamma_back_emf: float = 0.055

    # Persistent excitation injected only in the redundant wheel mode ker(H).
    # It leaves the commanded chassis motion unchanged in the synthesis model.
    pe_null_amplitude: float = 3.50
    pe_null_omega_1: float = 1.70
    pe_null_omega_2: float = 6.00
    pe_start: float = 8.0
    pe_ramp_on: float = 4.0
    pe_ramp_off_start: float = 46.0
    pe_ramp_off_end: float = 52.0
    composite_gain: float = 1.50
    composite_information_threshold: float = 1.0e-3
    resistance_bounds: tuple[float, float] = (0.02, 2.0)
    back_emf_bounds: tuple[float, float] = (0.05, 5.0)
    voltage_limit: float = 32.0


GAINS = {
    "computed_torque": TrojnackiGains(),
    "backstepping": TrojnackiGains(),
    "adaptive_backstepping": TrojnackiGains(),
}


# Costruisce la matrice di rotazione planare associata all'heading, usata per passare tra errori espressi nel frame
# mondo e nel frame corpo.
def _rotation(psi: float) -> Array:
    c = math.cos(float(psi))
    s = math.sin(float(psi))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# Costruisce la matrice antisimmetrica associata allo yaw rate, utile nelle derivate di grandezze espresse in un
# frame rotante.
def _omega_matrix(yaw_rate: float) -> Array:
    """Body angular-velocity matrix such that R_dot = R Omega."""
    w = float(yaw_rate)
    return np.array([[0.0, -w, 0.0], [w, 0.0, 0.0], [0.0, 0.0, 0.0]])


# Raccoglie il riferimento cinematico prodotto dall'outer loop: velocità del corpo desiderata e sue derivate, già
# coerenti con l'errore di posa.
@dataclass(frozen=True)
class KinematicReference:
    error_world: Array
    gamma: Array
    gamma_dot: Array
    gamma_ddot: Array
    rotation: Array
    error_dot: Array


# Raccoglie le quantità della cascata meccanica Trojnacki, come slip, carico ruota e termini equivalenti usati dagli
# inner loop.
@dataclass(frozen=True)
class MechanicalTerms:
    slip: Array
    slip_dot: Array
    load: Array
    load_dot: Array
    omega_dot: Array
    nu_dot: Array


# Classe base dei controllori Trojnacki: calcola errori di posa, riferimento cinematico e termini meccanici comuni
# prima della legge specifica di tensione.
class TrojnackiController:
    name = "base"

    # Inizializza `TrojnackiController` memorizzando i parametri di costruzione (model, gains) e preparando cache,
    # guadagni o stato interno necessari ai passi successivi.
    def __init__(self, model: ControlOrientedTrojnackiPlant, gains: TrojnackiGains) -> None:
        self.model = model
        self.g = gains
        self.last: dict[str, Array] = {}
        self.theta_hat = np.array([model.p.resistance, model.p.back_emf_gear], dtype=float)
        _u, _s, vh = np.linalg.svd(model.H)
        null_vector = np.asarray(vh[-1], dtype=float)
        self.null_vector = null_vector / max(float(np.linalg.norm(null_vector)), 1.0e-12)
        self._theta_dot = np.zeros(2)
        self._identification_enabled = False
        self._identification_time = 0.0
        self._information_matrix = np.zeros((2, 2), dtype=float)
        self._information_vector = np.zeros(2, dtype=float)
        self._identification_pending_state: Array | None = None
        self._identification_pending_voltage: Array | None = None
        self._identification_pending_dt: float | None = None

    # Esprime l'errore di posa nel frame del rover, fornendo le componenti longitudinali, laterali e angolari usate
    # dall'outer loop.
    @staticmethod
    def pose_error_body(pose: Array, reference: Array) -> Array:
        """Compatibility helper used by plotting code."""
        dx = float(reference[0] - pose[0])
        dy = float(reference[1] - pose[1])
        c = math.cos(float(pose[2]))
        s = math.sin(float(pose[2]))
        return np.array(
            [c * dx + s * dy, -s * dx + c * dy, wrap_angle(reference[2] - pose[2])]
        )

    # Calcola l'errore di posa direttamente nel frame mondo, utile per diagnostica e formulazioni che non richiedono
    # la rotazione nel body frame.
    @staticmethod
    def pose_error_world(pose: Array, reference: Array) -> Array:
        error = np.asarray(reference, dtype=float).reshape(3) - np.asarray(pose, dtype=float).reshape(3)
        error[2] = wrap_angle(error[2])
        return error

    # Calcola slip, carichi e termini della dinamica ruota-corpo per lo stato corrente, centralizzando le quantità
    # riutilizzate dai diversi controllori.
    def mechanical_terms(self, state: Array) -> MechanicalTerms:
        """Return exact nominal mechanical derivatives needed by the laws."""
        p = self.model.p
        _pose, nu, omega, current = self.model.unpack(state)
        slip = self.model.H @ omega - nu
        load = p.wheel_damping * omega + self.model.H.T @ (p.slip_stiffness * slip)
        omega_dot = (p.torque_gain * current - load) / p.wheel_inertia
        nu_dot = self.model.H @ omega_dot + p.body_slip_gain * slip
        # From the nominal closure: s_dot = H omega_dot - nu_dot = -k_s s.
        slip_dot = -p.body_slip_gain * slip
        load_dot = p.wheel_damping * omega_dot + self.model.H.T @ (
            p.slip_stiffness * slip_dot
        )
        return MechanicalTerms(slip, slip_dot, load, load_dot, omega_dot, nu_dot)

    # Costruisce il riferimento di velocità del corpo a partire da posa e task, combinando feedforward e feedback
    # sulla posa e calcolandone le derivate.
    def kinematic_reference(self, state: Array, sample: ReferenceSample) -> KinematicReference:
        """CLF reference and its first two exact total derivatives.

        Let e = q_d-q and ``Gamma = R^T(q)(q_d_dot + Lambda e)``.  For the
        ideal kinematic system ``q_dot=R Gamma`` one gets
        ``V_dot=-e^T Lambda e`` with ``V=1/2 e^T e``.
        """
        pose, nu, _omega, _current = self.model.unpack(state)
        terms = self.mechanical_terms(state)
        rotation = _rotation(float(pose[2]))
        omega_matrix = _omega_matrix(float(nu[2]))
        omega_matrix_dot = _omega_matrix(float(terms.nu_dot[2]))
        lam = np.diag(np.asarray(self.g.pose, dtype=float))

        qd_dot = np.asarray(sample.q_ref_dot, dtype=float).reshape(3)
        qd_ddot = np.asarray(sample.q_ref_ddot, dtype=float).reshape(3)
        qd_jerk = np.asarray(sample.q_ref_jerk, dtype=float).reshape(3)
        error = self.pose_error_world(pose, sample.q_ref)
        error_dot = qd_dot - rotation @ nu
        gamma = rotation.T @ (qd_dot + lam @ error)
        gamma_dot = rotation.T @ (qd_ddot + lam @ error_dot) - omega_matrix @ gamma

        error_ddot = qd_ddot - rotation @ (omega_matrix @ nu + terms.nu_dot)
        gamma_ddot = (
            rotation.T @ (qd_jerk + lam @ error_ddot)
            - 2.0 * omega_matrix @ gamma_dot
            - (omega_matrix_dot + omega_matrix @ omega_matrix) @ gamma
        )
        return KinematicReference(error, gamma, gamma_dot, gamma_ddot, rotation, error_dot)

    # Definisce l'interfaccia comune che ogni controllore Trojnacki deve implementare per trasformare stato e
    # riferimento nelle quattro tensioni motore.
    def command(self, state: Array, sample: ReferenceSample, dt: float) -> Array:
        raise NotImplementedError


# Implementa il computed torque Trojnacki compensando nominalmente dinamica ruota e dinamica elettrica per imporre
# le accelerazioni desiderate.
class ComputedTorqueTrojnacki(TrojnackiController):
    """Exact nominal computed torque at motor-voltage level.

    Differentiating the wheel equation once gives

    ``J omega_ddot = k_t/L (u-Ri-k_e omega) - d_dot``.

    The implemented voltage imposes

    ``e_w_ddot + Kd e_w_dot + Kp e_w = 0``

    exactly on the nominal model, with ``e_w=omega_r-omega``.
    """

    name = "computed_torque"

    # Calcola riferimenti di corpo e ruote, determina la coppia/corrente richiesta e compensa resistenza e contro-
    # EMF per ottenere le quattro tensioni.
    def command(self, state: Array, sample: ReferenceSample, dt: float) -> Array:
        del dt
        p = self.model.p
        _pose, _nu, omega, current = self.model.unpack(state)
        kin = self.kinematic_reference(state, sample)
        mech = self.mechanical_terms(state)

        wheel_reference = self.model.H_pinv @ kin.gamma
        wheel_reference_dot = self.model.H_pinv @ kin.gamma_dot
        wheel_reference_ddot = self.model.H_pinv @ kin.gamma_ddot
        wheel_error = wheel_reference - omega
        wheel_error_dot = wheel_reference_dot - mech.omega_dot
        desired_wheel_ddot = (
            wheel_reference_ddot
            + self.g.ct_wheel_kd * wheel_error_dot
            + self.g.ct_wheel_kp * wheel_error
        )
        voltage = (
            p.resistance * current
            + p.back_emf_gear * omega
            + (p.inductance / p.torque_gain)
            * (p.wheel_inertia * desired_wheel_ddot + mech.load_dot)
        )
        current_reference = (
            p.wheel_inertia * wheel_reference_dot + mech.load
        ) / p.torque_gain
        self.last = {
            "e_pose": kin.error_world,
            "nu_cmd": kin.gamma,
            "w_ref": wheel_reference,
            "i_ref": current_reference,
            "theta_hat": np.array([p.resistance, p.back_emf_gear]),
            "lyapunov_terms": np.array(
                [float(kin.error_world @ kin.error_world), float(wheel_error @ wheel_error)]
            ),
        }
        return np.clip(voltage, -self.g.voltage_limit, self.g.voltage_limit)


# Implementa il backstepping Trojnacki lungo la cascata posa-corpo-ruote-correnti, includendo un riferimento sul
# modo nullo delle quattro ruote.
class BacksteppingTrojnacki(TrojnackiController):
    """Lyapunov backstepping through body velocity and motor current.

    With ``z=nu-Gamma`` and ``z_i=H i-i_b,r``, the implemented virtual
    controls cancel the two cross terms in the derivative of

    ``W = 1/2 e^T e + 1/2 z^T P z + 1/2 z_i^T P_i z_i``.

    The single wheel-speed mode in ``ker(H)`` is stabilized by an independent
    scalar backstepping extension.  No empirical coefficients are present.
    """

    name = "backstepping"

    # Genera il riferimento del modo ridondante delle quattro ruote, includendo l'eventuale eccitazione persistente
    # senza alterare il moto del corpo desiderato.
    def _null_mode_reference(self) -> tuple[float, float, float]:
        """Return a smooth PE reference for the wheel mode in ker(H).

        The signal is enabled only for the explicit parameter-convergence
        experiment.  Because ``H n = 0``, it does not alter the nominal body
        velocity command.  Its first two derivatives are analytic, so the
        backstepping cancellation remains exact.
        """
        if not self._identification_enabled:
            return 0.0, 0.0, 0.0
        t = float(self._identification_time)
        a = float(self.g.pe_null_amplitude)
        w1 = float(self.g.pe_null_omega_1)
        w2 = float(self.g.pe_null_omega_2)

        # Genera una transizione polinomiale regolare usata per attivare e disattivare gradualmente l'eccitazione
        # del modo nullo.
        def smoothstep(x: float) -> tuple[float, float, float]:
            x = float(np.clip(x, 0.0, 1.0))
            h = 10.0 * x**3 - 15.0 * x**4 + 6.0 * x**5
            h1 = 30.0 * x**2 - 60.0 * x**3 + 30.0 * x**4
            h2 = 60.0 * x - 180.0 * x**2 + 120.0 * x**3
            return h, h1, h2

        if t < self.g.pe_start:
            envelope, envelope_dot, envelope_ddot = 0.0, 0.0, 0.0
        elif t < self.g.pe_start + self.g.pe_ramp_on:
            local = t - self.g.pe_start
            h, h1, h2 = smoothstep(local / self.g.pe_ramp_on)
            envelope = h
            envelope_dot = h1 / self.g.pe_ramp_on
            envelope_ddot = h2 / self.g.pe_ramp_on**2
        elif t <= self.g.pe_ramp_off_start:
            envelope, envelope_dot, envelope_ddot = 1.0, 0.0, 0.0
        elif t < self.g.pe_ramp_off_end:
            duration = self.g.pe_ramp_off_end - self.g.pe_ramp_off_start
            h, h1, h2 = smoothstep((self.g.pe_ramp_off_end - t) / duration)
            envelope = h
            envelope_dot = -h1 / duration
            envelope_ddot = h2 / duration**2
        else:
            envelope, envelope_dot, envelope_ddot = 0.0, 0.0, 0.0

        base = math.sin(w1 * t) + 0.55 * math.sin(w2 * t + 0.35)
        base_dot = w1 * math.cos(w1 * t) + 0.55 * w2 * math.cos(w2 * t + 0.35)
        base_ddot = -(w1**2) * math.sin(w1 * t) - 0.55 * (w2**2) * math.sin(w2 * t + 0.35)
        value = a * envelope * base
        first = a * (envelope_dot * base + envelope * base_dot)
        second = a * (envelope_ddot * base + 2.0 * envelope_dot * base_dot + envelope * base_ddot)
        return value, first, second

    # Costruisce errori e riferimenti intermedi dei livelli corpo, ruote e correnti necessari alla ricorsione
    # backstepping.
    def _backstepping_coordinates(
        self, state: Array, sample: ReferenceSample
    ) -> tuple[Array, dict[str, Array | float]]:
        p = self.model.p
        _pose, nu, omega, current = self.model.unpack(state)
        kin = self.kinematic_reference(state, sample)
        mech = self.mechanical_terms(state)

        p_body = np.diag(np.asarray(self.g.body_p, dtype=float))
        k_body = np.diag(np.asarray(self.g.body_k, dtype=float))
        p_current = np.diag(np.asarray(self.g.current_p, dtype=float))
        k_current = np.diag(np.asarray(self.g.current_k, dtype=float))
        p_body_inv = np.diag(1.0 / np.asarray(self.g.body_p, dtype=float))
        p_current_inv = np.diag(1.0 / np.asarray(self.g.current_p, dtype=float))

        z_body = nu - kin.gamma
        body_acceleration_reference = (
            kin.gamma_dot
            - p_body_inv @ (k_body @ z_body)
            + p_body_inv @ (kin.rotation.T @ kin.error_world)
        )

        body_current = self.model.H @ current
        wheel_projection = self.model.H @ omega
        body_current_reference = (p.wheel_inertia / p.torque_gain) * (
            body_acceleration_reference
            + (self.model.H @ mech.load) / p.wheel_inertia
            - p.body_slip_gain * mech.slip
        )
        z_current = body_current - body_current_reference

        # Exact total derivative of the virtual body-current control.
        z_body_dot = mech.nu_dot - kin.gamma_dot
        rotation_t_dot_error = -_omega_matrix(float(nu[2])) @ (
            kin.rotation.T @ kin.error_world
        )
        body_acceleration_reference_dot = (
            kin.gamma_ddot
            - p_body_inv @ (k_body @ z_body_dot)
            + p_body_inv
            @ (rotation_t_dot_error + kin.rotation.T @ kin.error_dot)
        )
        body_current_reference_dot = (p.wheel_inertia / p.torque_gain) * (
            body_acceleration_reference_dot
            + (self.model.H @ mech.load_dot) / p.wheel_inertia
            - p.body_slip_gain * mech.slip_dot
        )

        body_input_gain = p.torque_gain / p.wheel_inertia
        desired_body_current_dot = (
            body_current_reference_dot
            - p_current_inv @ (k_current @ z_current)
            - p_current_inv @ (body_input_gain * p_body @ z_body)
        )

        # Stabilize (and, in the identification run, excite) the redundant
        # wheel mode n^T omega.  Let z_n = n^T omega-r_n.  The virtual current
        # imposes z_n_dot=-k_n z_n+(k_t/J_w) z_in.
        n = self.null_vector
        wheel_null = float(n @ omega)
        current_null = float(n @ current)
        null_reference, null_reference_dot, null_reference_ddot = self._null_mode_reference()
        wheel_null_error = wheel_null - null_reference
        wheel_null_dot = float(n @ mech.omega_dot)
        wheel_null_error_dot = wheel_null_dot - null_reference_dot
        desired_wheel_null_dot = null_reference_dot - self.g.null_wheel_k * wheel_null_error
        null_current_reference = (
            p.wheel_inertia * desired_wheel_null_dot + p.wheel_damping * wheel_null
        ) / p.torque_gain
        null_current_error = current_null - null_current_reference
        null_current_reference_dot = (
            p.wheel_inertia
            * (null_reference_ddot - self.g.null_wheel_k * wheel_null_error_dot)
            + p.wheel_damping * wheel_null_dot
        ) / p.torque_gain
        desired_null_current_dot = (
            null_current_reference_dot
            - self.g.null_current_k * null_current_error
            - body_input_gain * wheel_null_error
        )

        data: dict[str, Array | float] = {
            "kin_error": kin.error_world,
            "gamma": kin.gamma,
            "wheel_reference": self.model.H_pinv @ kin.gamma + n * null_reference,
            "body_current": body_current,
            "wheel_projection": wheel_projection,
            "body_current_reference": body_current_reference,
            "body_current_reference_dot": body_current_reference_dot,
            "z_body": z_body,
            "z_current": z_current,
            "desired_body_current_dot": desired_body_current_dot,
            "wheel_null": wheel_null,
            "wheel_null_reference": null_reference,
            "wheel_null_error": wheel_null_error,
            "current_null": current_null,
            "null_current_reference": null_current_reference,
            "null_current_reference_dot": null_current_reference_dot,
            "null_current_error": null_current_error,
            "desired_null_current_dot": desired_null_current_dot,
            "p_body": p_body,
            "p_current": p_current,
        }
        return kin.gamma, data

    # Converte la corrente desiderata e la sua dinamica nel comando di tensione compensando resistenza e contro-EMF
    # del modello nominale.
    def _electrical_compensation(self) -> tuple[float, float]:
        p = self.model.p
        return p.resistance, p.back_emf_gear

    # Esegue l'intera ricorsione backstepping e restituisce le quattro tensioni limitate, insieme alle diagnostiche
    # degli errori intermedi.
    def command(self, state: Array, sample: ReferenceSample, dt: float) -> Array:
        del dt
        p = self.model.p
        _pose, _nu, omega, current = self.model.unpack(state)
        _gamma, data = self._backstepping_coordinates(state, sample)
        resistance, back_emf = self._electrical_compensation()

        body_current = np.asarray(data["body_current"])
        wheel_projection = np.asarray(data["wheel_projection"])
        desired_body_current_dot = np.asarray(data["desired_body_current_dot"])
        current_null = float(data["current_null"])
        wheel_null = float(data["wheel_null"])
        desired_null_current_dot = float(data["desired_null_current_dot"])

        body_voltage = (
            resistance * body_current
            + back_emf * wheel_projection
            + p.inductance * desired_body_current_dot
        )
        null_voltage = (
            resistance * current_null
            + back_emf * wheel_null
            + p.inductance * desired_null_current_dot
        )
        voltage = self.model.H_pinv @ body_voltage + self.null_vector * null_voltage

        body_current_reference = np.asarray(data["body_current_reference"])
        current_reference = (
            self.model.H_pinv @ body_current_reference
            + self.null_vector * float(data["null_current_reference"])
        )
        z_body = np.asarray(data["z_body"])
        z_current = np.asarray(data["z_current"])
        self.last = {
            "e_pose": np.asarray(data["kin_error"]),
            "nu_cmd": np.asarray(data["gamma"]),
            "w_ref": np.asarray(data["wheel_reference"]),
            "i_ref": current_reference,
            "theta_hat": self.theta_hat.copy(),
            "lyapunov_terms": np.array(
                [
                    float(np.asarray(data["kin_error"]) @ np.asarray(data["kin_error"])),
                    float(z_body @ np.asarray(data["p_body"]) @ z_body),
                    float(z_current @ np.asarray(data["p_current"]) @ z_current),
                    float(data["wheel_null_error"]) ** 2,
                    float(data["null_current_error"]) ** 2,
                ]
            ),
        }
        return np.clip(voltage, -self.g.voltage_limit, self.g.voltage_limit)


# Estende il backstepping con identificazione online di resistenza e costante di contro-EMF dei motori, usando un
# regressore elettrico e proiezione delle stime.
class AdaptiveBacksteppingTrojnacki(BacksteppingTrojnacki):
    """Adaptive backstepping with a Lyapunov parameter-update law.

    The unknown electrical vector is ``theta=[R_a, k_e n_d]``.  In body and
    null coordinates the regressor is respectively ``[H i, H omega]`` and
    ``[n^T i, n^T omega]``.  With ``theta_tilde=theta-theta_hat`` the law

    ``theta_hat_dot = -Gamma phi``

    cancels the parameter-error term in ``W_dot``.  Projection only prevents
    non-physical estimates and is inactive when the estimate lies inside the
    declared convex bounds.
    """

    name = "adaptive_backstepping"

    # Abilita o disabilita l'aggiornamento dei parametri elettrici, separando le prove di tracking da quelle
    # dedicate all'identificazione.
    def enable_parameter_identification(self) -> None:
        """Enable the analytically differentiated null-space PE reference."""
        self._identification_enabled = True
        self._identification_time = 0.0
        self._information_matrix.fill(0.0)
        self._information_vector.fill(0.0)
        self._identification_pending_state = None
        self._identification_pending_voltage = None
        self._identification_pending_dt = None

    # Limita le stime adattative agli intervalli fisicamente ammessi per impedire valori di resistenza o contro-EMF
    # non realistici.
    @staticmethod
    def _project_box(theta: Array, theta_dot: Array, lower: Array, upper: Array) -> Array:
        projected = np.asarray(theta_dot, dtype=float).copy()
        for index in range(len(theta)):
            if theta[index] <= lower[index] and projected[index] < 0.0:
                projected[index] = 0.0
            if theta[index] >= upper[index] and projected[index] > 0.0:
                projected[index] = 0.0
        return projected

    # Calcola la tensione usando le stime correnti dei parametri elettrici invece dei valori nominali e prepara i
    # termini necessari all'adattamento.
    def _electrical_compensation(self) -> tuple[float, float]:
        return float(self.theta_hat[0]), float(self.theta_hat[1])

    # Esegue il backstepping con compensazione elettrica adattativa e memorizza regressori ed errori necessari
    # all'aggiornamento dopo il passo di plant.
    def command(self, state: Array, sample: ReferenceSample, dt: float) -> Array:
        del dt
        p = self.model.p
        _pose, _nu, omega, current = self.model.unpack(state)
        _gamma, data = self._backstepping_coordinates(state, sample)

        resistance_hat, back_emf_hat = self._electrical_compensation()
        body_current = np.asarray(data["body_current"])
        wheel_projection = np.asarray(data["wheel_projection"])
        desired_body_current_dot = np.asarray(data["desired_body_current_dot"])
        current_null = float(data["current_null"])
        wheel_null = float(data["wheel_null"])
        desired_null_current_dot = float(data["desired_null_current_dot"])

        body_voltage = (
            resistance_hat * body_current
            + back_emf_hat * wheel_projection
            + p.inductance * desired_body_current_dot
        )
        null_voltage = (
            resistance_hat * current_null
            + back_emf_hat * wheel_null
            + p.inductance * desired_null_current_dot
        )
        voltage = self.model.H_pinv @ body_voltage + self.null_vector * null_voltage

        z_current = np.asarray(data["z_current"])
        p_current = np.asarray(data["p_current"])
        null_current_error = float(data["null_current_error"])
        # phi is the coefficient of theta_tilde in W_dot with a minus sign.
        phi = (
            np.array(
                [
                    float(body_current @ (p_current @ z_current)),
                    float(wheel_projection @ (p_current @ z_current)),
                ]
            )
            + null_current_error * np.array([current_null, wheel_null])
        ) / p.inductance
        raw_theta_dot = -np.diag(
            [self.g.gamma_resistance, self.g.gamma_back_emf]
        ) @ phi
        # The Lyapunov proof assumes an unsaturated actuator.  Freeze the
        # estimator during the far-acquisition phase or when clipping would
        # invalidate the matching equation; adaptation resumes automatically
        # once the reference is moving and the voltage is feasible.
        if sample.mode == "posture" or float(np.max(np.abs(voltage))) >= 0.98 * self.g.voltage_limit:
            raw_theta_dot = np.zeros_like(raw_theta_dot)
        lower = np.array(
            [self.g.resistance_bounds[0], self.g.back_emf_bounds[0]], dtype=float
        )
        upper = np.array(
            [self.g.resistance_bounds[1], self.g.back_emf_bounds[1]], dtype=float
        )
        self._theta_dot = self._project_box(self.theta_hat, raw_theta_dot, lower, upper)

        body_current_reference = np.asarray(data["body_current_reference"])
        current_reference = (
            self.model.H_pinv @ body_current_reference
            + self.null_vector * float(data["null_current_reference"])
        )
        z_body = np.asarray(data["z_body"])
        self.last = {
            "e_pose": np.asarray(data["kin_error"]),
            "nu_cmd": np.asarray(data["gamma"]),
            "w_ref": np.asarray(data["wheel_reference"]),
            "i_ref": current_reference,
            "theta_hat": self.theta_hat.copy(),
            "theta_dot": self._theta_dot.copy(),
            "lyapunov_terms": np.array(
                [
                    float(np.asarray(data["kin_error"]) @ np.asarray(data["kin_error"])),
                    float(z_body @ np.asarray(data["p_body"]) @ z_body),
                    float(z_current @ p_current @ z_current),
                    float(data["wheel_null_error"]) ** 2,
                    float(data["null_current_error"]) ** 2,
                ]
            ),
        }
        return np.clip(voltage, -self.g.voltage_limit, self.g.voltage_limit)

    # Aggiorna le stime di resistenza e contro-EMF usando i dati del passo appena simulato, applicando guadagni
    # adattativi e proiezione nei limiti.
    def adapt_after_step(self, state: Array, voltage: Array, next_state: Array, dt: float) -> None:
        step = max(float(dt), 1.0e-9)
        theta_dot = self._theta_dot.copy()
        if self._identification_enabled:
            if self._identification_pending_state is None:
                # Keep the first interval.  The next call closes a two-step
                # window, allowing Simpson quadrature for i and omega while
                # integrating the piecewise-constant voltage exactly.
                self._identification_pending_state = np.asarray(state, dtype=float).copy()
                self._identification_pending_voltage = np.asarray(voltage, dtype=float).copy()
                self._identification_pending_dt = step
            else:
                first_step = float(self._identification_pending_dt or step)
                state0 = np.asarray(self._identification_pending_state, dtype=float)
                voltage0 = np.asarray(self._identification_pending_voltage, dtype=float)
                _pose0, _nu0, omega0, current0 = self.model.unpack(state0)
                _pose1, _nu1, omega1, current1 = self.model.unpack(state)
                _pose2, _nu2, omega2, current2 = self.model.unpack(next_state)
                interval = first_step + step
                if abs(first_step - step) <= 1.0e-12 * max(first_step, step, 1.0):
                    current_integral = (step / 3.0) * (current0 + 4.0 * current1 + current2)
                    omega_integral = (step / 3.0) * (omega0 + 4.0 * omega1 + omega2)
                else:
                    # Variable-step fallback: second-order endpoint rule on
                    # each of the two subintervals.
                    current_integral = 0.5 * first_step * (current0 + current1) + 0.5 * step * (current1 + current2)
                    omega_integral = 0.5 * first_step * (omega0 + omega1) + 0.5 * step * (omega1 + omega2)
                voltage_integral = first_step * voltage0 + step * np.asarray(voltage, dtype=float)
                phi_average = np.column_stack(
                    (current_integral / interval, omega_integral / interval)
                )
                output_average = (
                    voltage_integral
                    - self.model.p.inductance * (current2 - current0)
                ) / interval
                self._information_matrix += interval * (phi_average.T @ phi_average)
                self._information_vector += interval * (phi_average.T @ output_average)
                self._identification_pending_state = None
                self._identification_pending_voltage = None
                self._identification_pending_dt = None
            information = 0.5 * (self._information_matrix + self._information_matrix.T)
            if float(np.min(np.linalg.eigvalsh(information))) >= self.g.composite_information_threshold:
                ls_target = np.linalg.solve(information, self._information_vector)
                theta_dot += self.g.composite_gain * (ls_target - self.theta_hat)
        self.theta_hat = self.theta_hat + step * theta_dot
        self.theta_hat[0] = float(
            np.clip(
                self.theta_hat[0],
                self.g.resistance_bounds[0],
                self.g.resistance_bounds[1],
            )
        )
        self.theta_hat[1] = float(
            np.clip(
                self.theta_hat[1],
                self.g.back_emf_bounds[0],
                self.g.back_emf_bounds[1],
            )
        )
        self._identification_time += step


CONTROLLERS = {
    "computed_torque": ComputedTorqueTrojnacki,
    "backstepping": BacksteppingTrojnacki,
    "adaptive_backstepping": AdaptiveBacksteppingTrojnacki,
}


# Factory che seleziona e costruisce computed torque, backstepping o adaptive backstepping Trojnacki a partire dal
# nome richiesto.
def create_controller(name: str, model: ControlOrientedTrojnackiPlant) -> TrojnackiController:
    try:
        return CONTROLLERS[name](model, GAINS[name])
    except KeyError as error:
        raise ValueError(f"Unknown Trojnacki controller: {name}") from error


__all__ = [
    "AdaptiveBacksteppingTrojnacki",
    "BacksteppingTrojnacki",
    "ComputedTorqueTrojnacki",
    "TrojnackiGains",
    "create_controller",
    "wrap_angle",
]
