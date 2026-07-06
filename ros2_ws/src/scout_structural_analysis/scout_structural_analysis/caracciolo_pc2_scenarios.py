# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Open-loop excitation scenarios for Caracciolo PC2 terrain identification.

PC2 studies reuse the reduced torque-level Caracciolo model, but the objective
changes: instead of inertial parameters, the scenarios are designed to excite
terrain-related effects. As in PC1, wheel torques are parameterized through:

- a *common* component, mainly associated with longitudinal / rolling-resistance
  excitation;
- a *differential* component, mainly associated with turning / lateral-terrain
  excitation.

The scenario catalog is grouped into:
- ``PC2A``: scenarios mainly suited to rolling resistance ``f_r``;
- ``PC2B``: scenarios mainly suited to friction-related ``mu`` effects;
- ``PC2``: mixed scenarios intended for the joint two-parameter problem.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PC2ScenarioSample:
    """One instantaneous sample of a PC2 excitation scenario."""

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
class PC2ExcitationScenario:
    """Description of one analytic PC2 excitation experiment."""

    name: str
    duration: float
    torque_limit: float
    description: str
    expected_excitation: tuple[str, ...]
    torque_eval: Callable[[float], PC2ScenarioSample]

    def sample(self, t: float) -> PC2ScenarioSample:
        """Evaluate the scenario at one time instant."""
        return self.torque_eval(float(t))

    def sample_history(self, times: np.ndarray) -> dict[str, np.ndarray]:
        """Sample the scenario on a full time grid and return signal histories."""
        samples = [self.sample(float(t)) for t in np.asarray(times, dtype=float).reshape(-1)]
        return {
            'tau1': np.array([item.tau1 for item in samples], dtype=float),
            'tau2': np.array([item.tau2 for item in samples], dtype=float),
            's_tau': np.array([item.s_tau for item in samples], dtype=float),
            'd_tau': np.array([item.d_tau for item in samples], dtype=float),
            'common_component': np.array([item.common_component for item in samples], dtype=float),
            'differential_component': np.array([item.differential_component for item in samples], dtype=float),
        }


# Default milestone scenario sets for the three terrain-identification groups.
DEFAULT_PC2_SCENARIO_SETS: dict[str, tuple[str, ...]] = {
    'PC2A': (
        'straight_const',
        'straight_multisine',
        'accel_decel_common',
        'common_mode_multisine',
    ),
    'PC2B': (
        'turn_const',
        'differential_mode_multisine',
        'yaw_chirp',
        'figure8_torque',
    ),
    'PC2': (
        'common_mode_multisine',
        'combined_multisine',
        'chirp_sumdiff',
        'turning_combined_multisine',
    ),
}


def _clip(value: float, limit: float) -> float:
    """Apply the symmetric torque saturation used by all scenario builders."""
    return float(np.clip(float(value), -float(limit), float(limit)))



def _compose_wheel_torque(common_component: float, differential_component: float, *, limit: float) -> PC2ScenarioSample:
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
    return PC2ScenarioSample(
        tau1=tau1,
        tau2=tau2,
        common_component=common,
        differential_component=differential,
    )



def straight_const_scenario(
    *,
    duration: float = 8.0,
    torque_limit: float = 1.6,
    common_bias: float = 0.70,
) -> PC2ExcitationScenario:
    """Build a constant near-straight excitation for ``PC2A``."""
    def torque_eval(t: float) -> PC2ScenarioSample:
        _ = t
        return _compose_wheel_torque(common_bias, 0.0, limit=torque_limit)

    return PC2ExcitationScenario(
        name='straight_const',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Constant common-mode torque for near-straight motion and rolling-resistance screening.',
        expected_excitation=('common_mode', 'straight', 'fr_dominant'),
        torque_eval=torque_eval,
    )



def straight_multisine_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.8,
    bias: float = 0.62,
    amp1: float = 0.25,
    amp2: float = 0.12,
) -> PC2ExcitationScenario:
    """Build a straight common-mode multisine for ``PC2A``."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        common = bias + amp1 * np.sin(omega * t) + amp2 * np.sin(2.4 * omega * t + 0.3)
        return _compose_wheel_torque(common, 0.0, limit=torque_limit)

    return PC2ExcitationScenario(
        name='straight_multisine',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Straight multisine torque with common-mode excitation and no intentional yaw.',
        expected_excitation=('common_mode', 'straight', 'fr_dominant'),
        torque_eval=torque_eval,
    )



def accel_decel_common_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.8,
    bias: float = 0.58,
    amp: float = 0.28,
) -> PC2ExcitationScenario:
    """Build a transient longitudinal common-mode excitation for ``PC2A``."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        common = bias + amp * np.sin(omega * t - 0.5 * np.pi)
        return _compose_wheel_torque(common, 0.0, limit=torque_limit)

    return PC2ExcitationScenario(
        name='accel_decel_common',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Acceleration/deceleration common-mode torque for longitudinal terrain excitation without intentional steering.',
        expected_excitation=('common_mode', 'straight', 'transient_longitudinal'),
        torque_eval=torque_eval,
    )



def common_mode_multisine_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.8,
    bias: float = 0.58,
    amp1: float = 0.28,
    amp2: float = 0.15,
) -> PC2ExcitationScenario:
    """Build a generic common-mode multisine, reusable in ``PC2A`` and joint PC2."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        common = bias + amp1 * np.sin(omega * t) + amp2 * np.sin(2.3 * omega * t + 0.35)
        return _compose_wheel_torque(common, 0.0, limit=torque_limit)

    return PC2ExcitationScenario(
        name='common_mode_multisine',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Common-mode multisine torque intended to excite rolling resistance strongly while remaining weak for lateral terrain channels.',
        expected_excitation=('common_mode', 'fr_dominant'),
        torque_eval=torque_eval,
    )



def turn_const_scenario(
    *,
    duration: float = 8.0,
    torque_limit: float = 1.8,
    common_bias: float = 0.60,
    differential_bias: float = 0.80,
) -> PC2ExcitationScenario:
    """Build a constant turning excitation for ``PC2B``."""
    def torque_eval(t: float) -> PC2ScenarioSample:
        _ = t
        return _compose_wheel_torque(common_bias, differential_bias, limit=torque_limit)

    return PC2ExcitationScenario(
        name='turn_const',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Constant turning torque exciting the lateral/yaw terrain channel under a steady turning regime.',
        expected_excitation=('differential_mode', 'turning', 'mu_dominant'),
        torque_eval=torque_eval,
    )



def differential_mode_multisine_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.8,
    common_bias: float = 0.42,
    diff_amp1: float = 0.70,
    diff_amp2: float = 0.25,
) -> PC2ExcitationScenario:
    """Build a differential multisine emphasizing turning-induced terrain effects."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        differential = diff_amp1 * np.sin(1.15 * omega * t + 0.25) + diff_amp2 * np.sin(2.8 * omega * t)
        return _compose_wheel_torque(common_bias, differential, limit=torque_limit)

    return PC2ExcitationScenario(
        name='differential_mode_multisine',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Differential multisine torque emphasizing turning-induced terrain effects and yaw resistance.',
        expected_excitation=('differential_mode', 'turning', 'mu_dominant'),
        torque_eval=torque_eval,
    )



def yaw_chirp_scenario(
    *,
    duration: float = 10.0,
    torque_limit: float = 1.8,
    common_bias: float = 0.38,
    diff_amp: float = 0.75,
) -> PC2ExcitationScenario:
    """Build a broadband differential chirp for lateral-terrain excitation."""
    t_end = max(float(duration), 1.0e-6)
    f0 = 0.18
    f1 = 1.20
    k = (f1 - f0) / t_end

    def torque_eval(t: float) -> PC2ScenarioSample:
        phase = 2.0 * np.pi * (f0 * t + 0.5 * k * t * t)
        differential = diff_amp * np.sin(phase + 0.25)
        return _compose_wheel_torque(common_bias, differential, limit=torque_limit)

    return PC2ExcitationScenario(
        name='yaw_chirp',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Differential chirp torque for broadband turning excitation of the lateral terrain channel.',
        expected_excitation=('differential_mode', 'turning', 'broadband_mu'),
        torque_eval=torque_eval,
    )



def figure8_torque_scenario(
    *,
    duration: float = 12.0,
    torque_limit: float = 1.8,
    common_bias: float = 0.48,
    diff_amp: float = 0.78,
) -> PC2ExcitationScenario:
    """Build an alternating-turn excitation with repeated sign reversals."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        differential = diff_amp * np.sin(omega * t) * (0.65 + 0.35 * np.sin(2.0 * omega * t + 0.4))
        return _compose_wheel_torque(common_bias, differential, limit=torque_limit)

    return PC2ExcitationScenario(
        name='figure8_torque',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Alternating differential torque that repeatedly changes turning direction, analogous to a figure-8 maneuver.',
        expected_excitation=('differential_mode', 'turning', 'sign_reversal'),
        torque_eval=torque_eval,
    )



def combined_multisine_scenario(
    *,
    duration: float = 12.0,
    torque_limit: float = 1.9,
    common_bias: float = 0.52,
    common_amp: float = 0.30,
    diff_amp: float = 0.62,
) -> PC2ExcitationScenario:
    """Build a mixed common+differential multisine for the joint PC2 problem."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        common = common_bias + common_amp * np.sin(0.9 * omega * t) + 0.15 * np.sin(2.2 * omega * t + 0.4)
        differential = diff_amp * np.sin(1.4 * omega * t + 0.15) + 0.20 * np.sin(3.0 * omega * t)
        return _compose_wheel_torque(common, differential, limit=torque_limit)

    return PC2ExcitationScenario(
        name='combined_multisine',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Combined common and differential multisine torque intended to close the joint terrain regression.',
        expected_excitation=('common_mode', 'differential_mode', 'joint_terrain'),
        torque_eval=torque_eval,
    )



def chirp_sumdiff_scenario(
    *,
    duration: float = 12.0,
    torque_limit: float = 1.9,
    common_bias: float = 0.45,
    common_amp: float = 0.26,
    diff_amp: float = 0.58,
) -> PC2ExcitationScenario:
    """Build a broadband common+differential chirp for joint terrain excitation."""
    t_end = max(float(duration), 1.0e-6)
    f0_sum = 0.15
    f1_sum = 1.0
    f0_diff = 0.20
    f1_diff = 1.25
    k_sum = (f1_sum - f0_sum) / t_end
    k_diff = (f1_diff - f0_diff) / t_end

    def torque_eval(t: float) -> PC2ScenarioSample:
        phase_sum = 2.0 * np.pi * (f0_sum * t + 0.5 * k_sum * t * t)
        phase_diff = 2.0 * np.pi * (f0_diff * t + 0.5 * k_diff * t * t)
        common = common_bias + common_amp * np.sin(phase_sum)
        differential = diff_amp * np.sin(phase_diff + 0.35)
        return _compose_wheel_torque(common, differential, limit=torque_limit)

    return PC2ExcitationScenario(
        name='chirp_sumdiff',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Broadband sum/difference chirp torque for joint rolling-resistance and lateral-terrain excitation.',
        expected_excitation=('common_mode', 'differential_mode', 'broadband_joint'),
        torque_eval=torque_eval,
    )



def turning_combined_multisine_scenario(
    *,
    duration: float = 12.0,
    torque_limit: float = 1.9,
    common_bias: float = 0.55,
    diff_bias: float = 0.40,
    common_amp: float = 0.24,
    diff_amp: float = 0.45,
) -> PC2ExcitationScenario:
    """Build a persistently turning mixed-channel excitation for joint PC2."""
    omega = 2.0 * np.pi / max(float(duration), 1.0e-6)

    def torque_eval(t: float) -> PC2ScenarioSample:
        common = common_bias + common_amp * np.sin(omega * t + 0.2)
        differential = diff_bias + diff_amp * np.sin(1.7 * omega * t) + 0.18 * np.sin(2.9 * omega * t + 0.4)
        return _compose_wheel_torque(common, differential, limit=torque_limit)

    return PC2ExcitationScenario(
        name='turning_combined_multisine',
        duration=float(duration),
        torque_limit=float(torque_limit),
        description='Persistently turning combined multisine torque keeping both common and differential terrain channels active.',
        expected_excitation=('common_mode', 'differential_mode', 'turning_joint'),
        torque_eval=torque_eval,
    )



def _scenario_factories() -> dict[str, Callable[..., PC2ExcitationScenario]]:
    """Return the scenario-name to factory-function registry."""
    return {
        'straight_const': straight_const_scenario,
        'straight_multisine': straight_multisine_scenario,
        'accel_decel_common': accel_decel_common_scenario,
        'common_mode_multisine': common_mode_multisine_scenario,
        'turn_const': turn_const_scenario,
        'differential_mode_multisine': differential_mode_multisine_scenario,
        'yaw_chirp': yaw_chirp_scenario,
        'figure8_torque': figure8_torque_scenario,
        'combined_multisine': combined_multisine_scenario,
        'chirp_sumdiff': chirp_sumdiff_scenario,
        'turning_combined_multisine': turning_combined_multisine_scenario,
    }



def available_pc2_excitation_scenarios(group: str | None = None) -> tuple[str, ...]:
    """Return all PC2 scenario names or the default set for one subgroup."""
    if group is None:
        return tuple(_scenario_factories().keys())
    key = str(group).strip().upper()
    if key not in DEFAULT_PC2_SCENARIO_SETS:
        raise ValueError(f'Unsupported Caracciolo PC2 scenario group: {group}')
    return DEFAULT_PC2_SCENARIO_SETS[key]



def build_pc2_excitation_scenario(name: str, *, duration: float | None = None) -> PC2ExcitationScenario:
    """Construct one named PC2 scenario, optionally overriding its duration."""
    scenario_name = str(name).strip().lower()
    factory = _scenario_factories().get(scenario_name)
    if factory is None:
        raise ValueError(f'Unsupported Caracciolo PC2 excitation scenario: {name}')
    return factory() if duration is None else factory(duration=float(duration))



def sample_pc2_scenario_history(
    scenario: PC2ExcitationScenario,
    *,
    dt: float,
    sim_duration: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sample one PC2 scenario on a uniform time grid."""
    duration = float(sim_duration) if sim_duration is not None else float(scenario.duration)
    num_samples = max(2, int(np.floor(duration / float(dt))) + 1)
    times = np.linspace(0.0, duration, num_samples, dtype=float)
    return times, scenario.sample_history(times)


# Keep the public surface focused on the PC2 scenario-building helpers.
__all__ = [
    'DEFAULT_PC2_SCENARIO_SETS',
    'PC2ExcitationScenario',
    'PC2ScenarioSample',
    'available_pc2_excitation_scenarios',
    'build_pc2_excitation_scenario',
    'sample_pc2_scenario_history',
]
