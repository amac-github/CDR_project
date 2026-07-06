# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Adaptation-policy helpers shared by the adaptive Caracciolo controllers.

This file does not implement the full controller. Instead, it encapsulates the
parameter-update laws used by the adaptive Caracciolo branch after the
regressor and adaptation surface have already been computed upstream.

The adaptive parameter vector has four channels, kept in the fixed order:
`[mass_like, cornering_like, terrain_mu_like, rolling_friction_like]`.
Different policies then decide how aggressively those channels are updated and
how much regularization is applied around low-information operating regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from scout_controllers.gains import require_gain


# Projection callback supplied by the controller:
# given a raw parameter estimate candidate, return
# `(projected_parameter_hat, projection_active_mask)`.
ProjectParameterHatFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class CaraccioloAdaptationStep:
    """Container for one discrete adaptation update.

    Besides the next estimate, the structure exposes the intermediate terms
    used to produce it so that controllers can log rich diagnostics.
    """

    parameter_hat_next: np.ndarray
    parameter_dot: np.ndarray
    drive: np.ndarray
    normalizer: np.ndarray
    projection_active: np.ndarray
    gate_scale: np.ndarray
    leakage: np.ndarray


class BaseCaraccioloAdaptationPolicy:
    """Shared scaffold for Caracciolo adaptation laws."""

    _EPS = 1.0e-6

    def __init__(
        self,
        gains: dict[str, object],
        *,
        parameter_hat0: np.ndarray,
        controller_name: str,
    ) -> None:
        # Initial estimate used both as the reset state and, for some policies,
        # as the "nominal anchor" toward which leakage pulls the estimates back.
        self._parameter_hat0 = np.asarray(parameter_hat0, dtype=float).reshape(4).copy()
        # Per-channel adaptation gains. The channel order is project-wide and
        # must stay consistent with the regressor columns.
        self._adaptation_gain = np.array(
            [
                require_gain(gains, "gamma_mass", controller_name),
                require_gain(gains, "gamma_jc", controller_name),
                require_gain(gains, "gamma_k_mu", controller_name),
                require_gain(gains, "gamma_k_fr", controller_name),
            ],
            dtype=float,
        )

    @property
    def parameter_hat0(self) -> np.ndarray:
        """Return a copy of the initial/admissible nominal parameter estimate."""
        return self._parameter_hat0.copy()

    def reset_parameter_hat(self) -> np.ndarray:
        """Reset the adaptive estimate to its configured initial value."""
        return self.parameter_hat0

    def _resolve_channel_mask(self, channel_mask: np.ndarray | None) -> np.ndarray:
        """Resolve optional per-channel excitation masks.

        Identification scenarios may intentionally excite only a subset of the
        parameter channels. The mask lets higher-level logic freeze or
        de-emphasize the others without changing the update law itself.
        """
        if channel_mask is None:
            return np.ones(4, dtype=float)
        mask = np.asarray(channel_mask, dtype=float).reshape(4)
        return np.clip(mask, 0.0, 1.0)

    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        project_parameter_hat: ProjectParameterHatFn,
    ) -> CaraccioloAdaptationStep:
        """Compute one adaptation step."""
        raise NotImplementedError


class TrackingRegularizedCaraccioloAdaptationPolicy(BaseCaraccioloAdaptationPolicy):
    """Tracking-oriented policy with deadzone and leakage regularization.

    This policy is meant for closed-loop tracking use. When the adaptation
    surface is very small, parameter updates are gated down and a leakage term
    pulls the estimate back toward its nominal value. That makes the adaptive
    layer less sensitive to noise or weak excitation.
    """

    def __init__(
        self,
        gains: dict[str, object],
        *,
        parameter_hat0: np.ndarray,
        controller_name: str,
    ) -> None:
        super().__init__(gains, parameter_hat0=parameter_hat0, controller_name=controller_name)
        # Small-surface deadzone: if the adaptation surface norm is too small,
        # we treat the information content as insufficient for aggressive
        # parameter motion.
        self._adaptation_surface_deadzone = max(
            float(gains.get("adaptive_surface_deadzone", 0.05)),
            0.0,
        )
        # Sigma-modification / leakage strengths for the four channels.
        self._adaptation_leakage = np.array(
            [
                float(gains.get("sigma_mass", 1.0)),
                float(gains.get("sigma_jc", 0.2)),
                float(gains.get("sigma_k_mu", 0.15)),
                float(gains.get("sigma_k_fr", 0.1)),
            ],
            dtype=float,
        )

    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        project_parameter_hat: ProjectParameterHatFn,
    ) -> CaraccioloAdaptationStep:
        """Apply the tracking-oriented adaptation update.

        Conceptually:
        1. Build the raw update drive from `Y^T s`
        2. Gate it down near the surface deadzone
        3. Add leakage toward the nominal estimate when excitation is weak
        4. Integrate one Euler step
        5. Project the candidate back into the admissible parameter region
        """
        dt = max(float(dt), self._EPS)
        regressor = np.asarray(adaptation_regressor, dtype=float)
        surface = np.asarray(adaptation_surface, dtype=float).reshape(2)
        parameter_hat_arr = np.asarray(parameter_hat, dtype=float).reshape(4)
        mask = self._resolve_channel_mask(channel_mask)
        surface_norm = float(np.linalg.norm(surface))

        # Raw adaptive drive: one scalar contribution per estimated parameter.
        raw_drive = regressor.T @ surface
        if surface_norm <= self._adaptation_surface_deadzone:
            gate_scale_scalar = 0.0
        else:
            # Smoothly open the adaptation gate once the surface leaves the
            # deadzone, instead of using a hard discontinuous switch.
            gate_scale_scalar = (surface_norm - self._adaptation_surface_deadzone) / max(surface_norm, self._EPS)
        drive = mask * (gate_scale_scalar * raw_drive)

        if self._adaptation_surface_deadzone > self._EPS:
            # When the surface is small, leakage is strongest; when the surface
            # is large, leakage fades out and adaptation dominates.
            leakage_scale = min(1.0, self._adaptation_surface_deadzone / max(surface_norm, self._EPS))
        else:
            leakage_scale = 0.0
        leakage = mask * leakage_scale * self._adaptation_leakage * (parameter_hat_arr - self._parameter_hat0)
        # Standard gradient-like update with channel-wise gamma gains and
        # regularizing leakage toward the nominal estimate.
        parameter_dot = mask * (self._adaptation_gain * drive - leakage)
        parameter_candidate = parameter_hat_arr + dt * parameter_dot
        parameter_hat_next, projection_active = project_parameter_hat(parameter_candidate)
        return CaraccioloAdaptationStep(
            parameter_hat_next=np.asarray(parameter_hat_next, dtype=float).reshape(4).copy(),
            parameter_dot=np.asarray(parameter_dot, dtype=float).reshape(4).copy(),
            drive=np.asarray(drive, dtype=float).reshape(4).copy(),
            normalizer=np.ones(4, dtype=float),
            projection_active=np.asarray(projection_active, dtype=float).reshape(4).copy(),
            gate_scale=np.full(4, gate_scale_scalar, dtype=float),
            leakage=np.asarray(leakage, dtype=float).reshape(4).copy(),
        )


class IdentificationOrientedCaraccioloAdaptationPolicy(BaseCaraccioloAdaptationPolicy):
    """Pure excitation-driven policy for identification runs.

    Unlike the tracking-oriented policy, this version removes deadzone and
    leakage regularization so the estimates are driven only by the excitation
    content present in the regressor/surface pair, modulo masking and physical
    projection.
    """

    def update(
        self,
        *,
        parameter_hat: np.ndarray,
        adaptation_regressor: np.ndarray,
        adaptation_surface: np.ndarray,
        dt: float,
        channel_mask: np.ndarray | None,
        project_parameter_hat: ProjectParameterHatFn,
    ) -> CaraccioloAdaptationStep:
        """Apply the identification-oriented adaptation update."""
        dt = max(float(dt), self._EPS)
        regressor = np.asarray(adaptation_regressor, dtype=float)
        surface = np.asarray(adaptation_surface, dtype=float).reshape(2)
        parameter_hat_arr = np.asarray(parameter_hat, dtype=float).reshape(4)
        mask = self._resolve_channel_mask(channel_mask)

        # Pure masked gradient drive without deadzone or leakage.
        drive = mask * (regressor.T @ surface)
        parameter_dot = mask * (self._adaptation_gain * drive)
        parameter_candidate = parameter_hat_arr + dt * parameter_dot
        parameter_hat_next, projection_active = project_parameter_hat(parameter_candidate)
        return CaraccioloAdaptationStep(
            parameter_hat_next=np.asarray(parameter_hat_next, dtype=float).reshape(4).copy(),
            parameter_dot=np.asarray(parameter_dot, dtype=float).reshape(4).copy(),
            drive=np.asarray(drive, dtype=float).reshape(4).copy(),
            normalizer=np.ones(4, dtype=float),
            projection_active=np.asarray(projection_active, dtype=float).reshape(4).copy(),
            gate_scale=np.ones(4, dtype=float),
            leakage=np.zeros(4, dtype=float),
        )
