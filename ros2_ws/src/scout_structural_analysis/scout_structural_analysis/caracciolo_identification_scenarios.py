# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Open-loop excitation scenarios for Caracciolo PC1 identification.

The PC1 identification studies act on the reduced torque-level Caracciolo model
through two wheel torques ``tau1`` and ``tau2``. It is often more convenient to
design those torques through:

- a *common* component, exciting mainly the longitudinal / mass channel;
- a *differential* component, exciting mainly the yaw / inertia channel.

This file defines a small catalog of analytic torque waveforms used to probe
those channels individually or jointly.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PC1ScenarioSample:
    """One instantaneous sample of a PC1 excitation scenario."""

    tau1: float
    tau2: float
    common_component: float
    differential_component: float

    @property
    def s_tau(self) -> float:
        """Return the common torque combination ``tau1 + tau2``."""
        return float(self.tau1 + self.tau2)

    @property
    def d_tau(self) -> float:
        """Return the differential torque combination ``tau2 - tau1``."""
        return float(self.tau2 - self.tau1)


@dataclass(frozen=True)
class PC1ExcitationScenario:
    """Description of one analytic PC1 excitation experiment."""

    name: str
    duration: float
    torque_limit: float
    description: str
    expected_excitation: tuple[str, ...]
    torque_eval: Callable[[float], PC1ScenarioSample]

    def sample(self, t: float) -> PC1ScenarioSample:
        """Evaluate the scenario at one time instant."""
        return self.torque_eval(float(t))

    def sample_history(self, times: np.ndarray) -> dict[str, np.ndarray]:
        """Sample the scenario on a full time grid and return signal histories."""
        samples = [self.sample(float(t)) for t in np.asarray(times, dtype=float).reshape(-1)]
        return {
            "tau1": np.array([item.tau1 for item in samples], dtype=float),
            "tau2": np.array([item.tau2 for item in samples], dtype=float),
            "s_tau": np.array([item.s_tau for item in samples], dtype=float),
            "d_tau": np.array([item.d_tau for item in samples], dtype=float),
            "common_component": np.array([item.common_component for item in samples], dtype=float),
            "differential_component": np.array([item.differential_component for item in samples], dtype=float),
        }


DEFAULT_PC1_SCENARIO_SET = (
    "common_mode_multisine",
    "differential_mode_multisine",
    "combined_multisine",
    "chirp_sumdiff",
)


def _clip(value: float, limit: float) -> float:
    """Apply the symmetric torque saturation used by all scenario builders."""
    return float(np.clip(float(value), -float(limit), float(limit)))


def _compose_wheel_torque(common_component: float, differential_component: float, *, limit: float) -> PC1ScenarioSample:
    """Map common/differential channels into left/right wheel torques.

    The construction is:

    - ``tau1 = common - 0.5 * differential``
    - ``tau2 = common + 0.5 * differential``

    followed by saturation to the scenario torque limit.
    """
    common = _clip(common_component, limit)
    differential = _clip(differential_component, limit)
    tau1 = _clip(common - 0.5 * differential, limit)
    tau2 = _clip(common + 0.5 * differential, limit)
    return PC1ScenarioSample(
        tau1=tau1,
        tau2=tau2,
        common_component=common,
        differential_component=differential,
    )


def common_mode_multisine_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.6,
    bias: float = 0.55,
    amp1: float = 0.28,
    amp2: float = 0.14,
) -> PC1ExcitationScenario:
    """Build a mainly longitudinal/common-mode multisine excitation."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC1ScenarioSample:
        common = bias + amp1 * np.sin(omega * t) + amp2 * np.sin(2.3 * omega * t + 0.35)
        return _compose_wheel_torque(common, 0.0, limit=torque_limit)

    return PC1ExcitationScenario(
        name="common_mode_multisine",
        duration=float(duration),
        torque_limit=float(torque_limit),
        description="Common-mode multisine torque exciting mainly the longitudinal/mass channel.",
        expected_excitation=("common_mode", "mass_dominant"),
        torque_eval=torque_eval,
    )


def differential_mode_multisine_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.6,
    common_bias: float = 0.35,
    diff_amp1: float = 0.65,
    diff_amp2: float = 0.22,
) -> PC1ExcitationScenario:
    """Build a mainly differential/yaw multisine excitation."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC1ScenarioSample:
        differential = diff_amp1 * np.sin(1.1 * omega * t + 0.2) + diff_amp2 * np.sin(2.7 * omega * t)
        return _compose_wheel_torque(common_bias, differential, limit=torque_limit)

    return PC1ExcitationScenario(
        name="differential_mode_multisine",
        duration=float(duration),
        torque_limit=float(torque_limit),
        description="Differential multisine torque exciting mainly the yaw/inertia channel while keeping mild forward drive.",
        expected_excitation=("differential_mode", "inertia_dominant"),
        torque_eval=torque_eval,
    )


def combined_multisine_scenario(
    *,
    duration: float = 12.0,
    torque_limit: float = 1.8,
    common_bias: float = 0.50,
    common_amp: float = 0.30,
    diff_amp: float = 0.60,
) -> PC1ExcitationScenario:
    """Build a mixed common+differential multisine for full PC1 excitation."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC1ScenarioSample:
        common = common_bias + common_amp * np.sin(0.9 * omega * t) + 0.15 * np.sin(2.2 * omega * t + 0.4)
        differential = diff_amp * np.sin(1.4 * omega * t + 0.15) + 0.20 * np.sin(3.0 * omega * t)
        return _compose_wheel_torque(common, differential, limit=torque_limit)

    return PC1ExcitationScenario(
        name="combined_multisine",
        duration=float(duration),
        torque_limit=float(torque_limit),
        description="Combined common and differential multisines intended to close the full 2-parameter PC1 regression.",
        expected_excitation=("common_mode", "differential_mode", "mixed_channel"),
        torque_eval=torque_eval,
    )


def chirp_sumdiff_scenario(
    *,
    duration: float = 12.0,
    torque_limit: float = 1.8,
    common_bias: float = 0.45,
    common_amp: float = 0.26,
    diff_amp: float = 0.55,
) -> PC1ExcitationScenario:
    """Build a broadband chirp-based common/differential excitation."""
    t_end = max(float(duration), 1.0e-6)
    f0_sum = 0.15
    f1_sum = 1.0
    f0_diff = 0.20
    f1_diff = 1.25
    k_sum = (f1_sum - f0_sum) / t_end
    k_diff = (f1_diff - f0_diff) / t_end

    def torque_eval(t: float) -> PC1ScenarioSample:
        phase_sum = 2.0 * np.pi * (f0_sum * t + 0.5 * k_sum * t * t)
        phase_diff = 2.0 * np.pi * (f0_diff * t + 0.5 * k_diff * t * t)
        common = common_bias + common_amp * np.sin(phase_sum)
        differential = diff_amp * np.sin(phase_diff + 0.35)
        return _compose_wheel_torque(common, differential, limit=torque_limit)

    return PC1ExcitationScenario(
        name="chirp_sumdiff",
        duration=float(duration),
        torque_limit=float(torque_limit),
        description="Sum/difference chirp torques with increasing frequency content for broadband PC1 excitation.",
        expected_excitation=("common_mode", "differential_mode", "broadband"),
        torque_eval=torque_eval,
    )


def _scenario_factories() -> dict[str, Callable[..., PC1ExcitationScenario]]:
    """Return the scenario-name to factory-function registry."""
    return {
        "common_mode_multisine": common_mode_multisine_scenario,
        "differential_mode_multisine": differential_mode_multisine_scenario,
        "combined_multisine": combined_multisine_scenario,
        "chirp_sumdiff": chirp_sumdiff_scenario,
    }


def available_pc1_excitation_scenarios() -> dict[str, PC1ExcitationScenario]:
    """Instantiate and return the default catalog of PC1 scenarios."""
    return {name: factory() for name, factory in _scenario_factories().items()}


def build_pc1_excitation_scenario(name: str, *, duration: float | None = None) -> PC1ExcitationScenario:
    """Construct one named PC1 scenario, optionally overriding its duration."""
    scenario_name = str(name).strip().lower()
    factory = _scenario_factories().get(scenario_name)
    if factory is None:
        raise ValueError(f"Unsupported Caracciolo PC1 excitation scenario: {name}")
    return factory() if duration is None else factory(duration=float(duration))


def sample_pc1_scenario_history(
    scenario: PC1ExcitationScenario,
    *,
    dt: float,
    sim_duration: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sample one PC1 scenario on a uniform time grid."""
    duration = float(sim_duration) if sim_duration is not None else float(scenario.duration)
    num_samples = max(2, int(np.floor(duration / float(dt))) + 1)
    times = np.linspace(0.0, duration, num_samples, dtype=float)
    return times, scenario.sample_history(times)
