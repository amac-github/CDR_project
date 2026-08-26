# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Polar posture controller shared by the Caracciolo and Trojnacki models.

The outer loop follows Sec. 2.2.5 of ``rob2.pdf`` using the polar errors
``rho``, ``phi``, and ``alpha``. Caracciolo applies the law to its look-ahead
point ``D``; the nominal Trojnacki model applies it to the chassis centre.
The convention used at ``rho = 0`` is handled explicitly because the polar
coordinate map is singular at the target position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scout_controllers.common_math import normalize_angle


# Raccoglie i guadagni della legge polare di postura e ne verifica la coerenza con le condizioni di stabilità
# richieste.
@dataclass(frozen=True)
class PolarPostureGains:
    """Tuning and practical bounds for the shared polar posture law."""

    k1: float
    k2: float
    lambda1: float = 1.0
    lambda2: float = 0.5
    hold_radius: float = 0.08
    hold_yaw: float = 0.08
    max_v: float = np.inf
    max_omega: float = np.inf
    coordinate_epsilon: float = 1.0e-9

    # Valida i guadagni subito dopo la costruzione, impedendo configurazioni che renderebbero non valida la legge di
    # regolazione polare.
    def __post_init__(self) -> None:
        positive = {
            "k1": self.k1,
            "k2": self.k2,
            "lambda1": self.lambda1,
            "lambda2": self.lambda2,
            "hold_radius": self.hold_radius,
            "hold_yaw": self.hold_yaw,
            "coordinate_epsilon": self.coordinate_epsilon,
        }
        invalid = [name for name, value in positive.items() if not np.isfinite(value) or value <= 0.0]
        if invalid:
            raise ValueError(f"Polar posture gains must be finite and positive: {', '.join(invalid)}")
        if self.max_v <= 0.0 or self.max_omega <= 0.0:
            raise ValueError("Polar posture command bounds must be positive")


# Raccoglie comando lineare/angolare, derivate e coordinate polari calcolate dalla legge di postura, così controller
# e diagnostica usano gli stessi risultati.
@dataclass(frozen=True)
class PolarPostureResult:
    """Complete result of one evaluation of the polar posture controller."""

    body_command: np.ndarray
    body_command_dot: np.ndarray
    body_pose_error: np.ndarray
    rho: float
    phi: float
    alpha: float
    beta: float
    gamma: float
    yaw_error: float
    rho_dot: float
    phi_dot: float
    alpha_dot: float
    w_command: float
    lyapunov_terms: np.ndarray
    lyapunov_value: float
    lyapunov_dot_nominal: float
    lyapunov_gradient_body: np.ndarray
    held: bool
    coordinate_singular: bool


# Implementa la regolazione di postura in coordinate polari ρ, α, β con gestione della fase finale di allineamento
# dell'orientamento.
class PolarPostureController:
    """Evaluate the single posture outer loop shared by both rover models."""

    controller_name = "rob2_polar_posture"

    # Inizializza `PolarPostureController` memorizzando i parametri di costruzione (gains) e preparando cache,
    # guadagni o stato interno necessari ai passi successivi.
    def __init__(self, gains: PolarPostureGains) -> None:
        self.gains = gains

    # Calcola sinc(α) con una formulazione regolare vicino a zero, evitando instabilità numeriche nella legge
    # polare.
    @staticmethod
    def _sinc(angle: float) -> float:
        """Numerically stable ``sin(angle) / angle``."""
        angle = float(angle)
        if abs(angle) <= 1.0e-6:
            angle2 = angle * angle
            return 1.0 - angle2 / 6.0 + angle2 * angle2 / 120.0
        return float(np.sin(angle) / angle)

    # Calcola la derivata di sinc necessaria per ottenere in forma analitica le derivate del comando di postura.
    @staticmethod
    def _dsinc(angle: float) -> float:
        """Derivative of ``sinc`` with a small-angle expansion."""
        angle = float(angle)
        if abs(angle) <= 1.0e-6:
            angle2 = angle * angle
            return -angle / 3.0 + angle * angle2 / 30.0
        return float((angle * np.cos(angle) - np.sin(angle)) / (angle * angle))

    # Esprime l'errore di posa nel frame solidale al rover, base per costruire le coordinate polari della
    # regolazione.
    @staticmethod
    def _body_pose_error(current_pose: np.ndarray, goal_pose: np.ndarray) -> np.ndarray:
        """Return ``[e_x_body, e_y_body, e_yaw]`` for the selected control point."""
        x, y, theta = np.asarray(current_pose, dtype=float).reshape(3)
        x_d, y_d, theta_d = np.asarray(goal_pose, dtype=float).reshape(3)
        dx = float(x_d - x)
        dy = float(y_d - y)
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        return np.array(
            [
                c * dx + s * dy,
                -s * dx + c * dy,
                normalize_angle(float(theta_d - theta)),
            ],
            dtype=float,
        )

    # Valuta la legge polare per stato e goal correnti e restituisce velocità, yaw rate, relative derivate e
    # coordinate di errore.
    def evaluate(
        self,
        current_pose: np.ndarray,
        goal_pose: np.ndarray,
        current_body_velocity: np.ndarray,
    ) -> PolarPostureResult:
        """Compute the rob2 polar command and its time derivative.

        ``current_body_velocity`` is ``[v, omega]`` at the selected unicycle point.  The
        derivative of the virtual command is evaluated along the *actual*
        current motion, which is the quantity needed by computed-torque and
        backstepping inner loops.
        """
        x, y, theta = np.asarray(current_pose, dtype=float).reshape(3)
        x_d, y_d, theta_d = np.asarray(goal_pose, dtype=float).reshape(3)
        v, omega = np.asarray(current_body_velocity, dtype=float).reshape(2)
        pose_error = self._body_pose_error(current_pose, goal_pose)

        dx = float(x_d - x)
        dy = float(y_d - y)
        rho = float(np.hypot(dx, dy))
        yaw_error = normalize_angle(float(theta_d - theta))
        coordinate_singular = rho <= self.gains.coordinate_epsilon

        if coordinate_singular:
            # At the target position the line-of-sight angle is undefined.
            # Set gamma to the desired yaw so that only angular correction remains.
            gamma = float(theta_d)
            phi = 0.0
            alpha = yaw_error
            rho_dot = 0.0
            phi_dot = 0.0
            alpha_dot = -float(omega)
        else:
            gamma = float(np.arctan2(dy, dx))
            phi = normalize_angle(gamma - float(theta_d))
            alpha = normalize_angle(gamma - float(theta))
            rho_dot = -float(v) * float(np.cos(alpha))
            phi_dot = float(v) * float(np.sin(alpha)) / rho
            alpha_dot = phi_dot - float(omega)

        # Compatibility alias often used in mobile-robot literature:
        # beta = theta_d - gamma = -phi.
        beta = normalize_angle(float(theta_d - gamma))

        k1 = float(self.gains.k1)
        k2 = float(self.gains.k2)
        lambda1 = float(self.gains.lambda1)
        lambda2 = float(self.gains.lambda2)

        # Keep the polar-error terms available when the terminal hold is active.
        lyapunov_terms = np.array(
            [
                0.5 * lambda1 * rho * rho,
                0.5 * lambda2 * phi * phi,
                0.5 * alpha * alpha,
            ],
            dtype=float,
        )
        lyapunov_value = float(np.sum(lyapunov_terms))
        rho_safe = max(rho, self.gains.coordinate_epsilon)
        gradient_v = float(
            -lambda1 * rho * np.cos(alpha)
            + (lambda2 * phi + alpha) * np.sin(alpha) / rho_safe
        )
        gradient_omega = -alpha
        lyapunov_gradient_body = np.array([gradient_v, gradient_omega], dtype=float)

        if rho <= self.gains.hold_radius and abs(yaw_error) <= self.gains.hold_yaw:
            zeros2 = np.zeros(2, dtype=float)
            return PolarPostureResult(
                body_command=zeros2,
                body_command_dot=zeros2.copy(),
                body_pose_error=pose_error,
                rho=rho,
                phi=phi,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                yaw_error=yaw_error,
                rho_dot=rho_dot,
                phi_dot=phi_dot,
                alpha_dot=alpha_dot,
                w_command=0.0,
                lyapunov_terms=lyapunov_terms,
                lyapunov_value=lyapunov_value,
                # The applied hold command is zero; the theoretical polar law
                # is intentionally not active inside this practical deadband.
                lyapunov_dot_nominal=0.0,
                lyapunov_gradient_body=lyapunov_gradient_body,
                held=True,
                coordinate_singular=coordinate_singular,
            )

        sinc_alpha = self._sinc(alpha)
        dsinc_alpha = self._dsinc(alpha)
        cos_alpha = float(np.cos(alpha))
        sin_alpha = float(np.sin(alpha))
        h_alpha = sinc_alpha * cos_alpha
        h_alpha_dot = (dsinc_alpha * cos_alpha - sinc_alpha * sin_alpha) * alpha_dot

        w_cmd = k1 * cos_alpha
        v_cmd = rho * w_cmd
        omega_cmd = k1 * h_alpha * (alpha + lambda2 * phi) + k2 * alpha

        v_cmd_dot = k1 * (rho_dot * cos_alpha - rho * sin_alpha * alpha_dot)
        omega_cmd_dot = k1 * (
            h_alpha_dot * (alpha + lambda2 * phi)
            + h_alpha * (alpha_dot + lambda2 * phi_dot)
        ) + k2 * alpha_dot

        body_command = np.array([v_cmd, omega_cmd], dtype=float)
        body_command_dot = np.array([v_cmd_dot, omega_cmd_dot], dtype=float)

        clipped_v = float(np.clip(body_command[0], -self.gains.max_v, self.gains.max_v))
        clipped_omega = float(np.clip(body_command[1], -self.gains.max_omega, self.gains.max_omega))
        if clipped_v != float(body_command[0]):
            body_command[0] = clipped_v
            body_command_dot[0] = 0.0
        if clipped_omega != float(body_command[1]):
            body_command[1] = clipped_omega
            body_command_dot[1] = 0.0

        lyapunov_dot_nominal = float(
            -lambda1 * k1 * rho * rho * cos_alpha * cos_alpha - k2 * alpha * alpha
        )

        return PolarPostureResult(
            body_command=body_command,
            body_command_dot=body_command_dot,
            body_pose_error=pose_error,
            rho=rho,
            phi=phi,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            yaw_error=yaw_error,
            rho_dot=rho_dot,
            phi_dot=phi_dot,
            alpha_dot=alpha_dot,
            w_command=w_cmd,
            lyapunov_terms=lyapunov_terms,
            lyapunov_value=lyapunov_value,
            lyapunov_dot_nominal=lyapunov_dot_nominal,
            lyapunov_gradient_body=lyapunov_gradient_body,
            held=False,
            coordinate_singular=coordinate_singular,
        )


