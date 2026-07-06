# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Scenario rollouts for Caracciolo PC1/PC2 identification studies.

This file generates the state/input histories used by the structural
identifiability reports for the reduced torque-level Caracciolo model.

Two families of rollouts are supported:
- ``PC1``: inertial-parameter studies with zero terrain disturbance;
- ``PC2``: terrain-parameter studies with a state-dependent terrain model.

The scenarios supply open-loop wheel-torque references. The rollout utilities
integrate the reduced model forward in time and return uniformly sampled
histories together with small metadata summaries used by downstream reports.
"""

from dataclasses import dataclass

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.reduction import TerrainDisturbance, reduced_dynamics, terrain_disturbance_from_state
from scout_model_caracciolo.state import CaraccioloReducedState
from scout_structural_analysis.caracciolo_identification_scenarios import (
    PC1ExcitationScenario,
    available_pc1_excitation_scenarios,
)
from scout_structural_analysis.caracciolo_pc2_regression import pc2_true_terrain_parameters
from scout_structural_analysis.caracciolo_pc2_scenarios import (
    PC2ExcitationScenario,
    available_pc2_excitation_scenarios,
)


@dataclass(frozen=True)
class PC1RolloutResult:
    """Container for one simulated PC1 excitation rollout."""

    scenario_name: str
    times: np.ndarray
    states: np.ndarray
    inputs: np.ndarray
    references: dict[str, np.ndarray]
    controller_summary: dict[str, float | str]


@dataclass(frozen=True)
class PC2RolloutResult:
    """Container for one simulated PC2 excitation rollout."""

    scenario_name: str
    times: np.ndarray
    states: np.ndarray
    inputs: np.ndarray
    references: dict[str, np.ndarray]
    controller_summary: dict[str, float | str]



def _cfg(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Load the default Caracciolo configuration when absent."""
    return load_config() if config is None else config



def default_pc1_initial_state(*, eta1: float = 0.60, theta: float = 0.0) -> np.ndarray:
    """Return the nominal reduced initial state used by PC1 rollouts."""
    return np.array([0.0, 0.0, float(theta), float(eta1), 0.0], dtype=float)



def default_pc2_initial_state(*, eta1: float = 0.60, theta: float = 0.0) -> np.ndarray:
    """Return the nominal reduced initial state used by PC2 rollouts."""
    return default_pc1_initial_state(eta1=eta1, theta=theta)



def _terrain_disturbance_from_parameters(
    state: np.ndarray,
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> TerrainDisturbance:
    """Build the reduced-model terrain disturbance from an explicit parameter set."""
    cfg = _cfg(config)
    x = np.asarray(state, dtype=float).reshape(-1)
    if terrain_parameters is None:
        return TerrainDisturbance()
    terrain = pc2_true_terrain_parameters()
    terrain.update({key: float(value) for key, value in terrain_parameters.items()})
    return terrain_disturbance_from_state(
        x,
        mu=float(terrain['mu']),
        f_r=float(terrain['f_r']),
        gravity=float(terrain['gravity']),
        config=cfg,
    )



def _state_dot_from_torque(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Evaluate the full 5-state reduced derivative under a torque command.

    This wraps the reduced Caracciolo dynamics and reconstructs the kinematic
    pose derivatives ``X_dot``, ``Y_dot`` and ``theta_dot`` from the reduced
    pseudovelocities.
    """
    cfg = _cfg(config)
    x = np.asarray(state, dtype=float).reshape(-1)
    command = np.asarray(tau, dtype=float).reshape(-1)
    if x.shape[0] != 5:
        raise ValueError('Caracciolo reduced state must have 5 elements')
    if command.shape[0] != 2:
        raise ValueError('Caracciolo torque input must have 2 elements')

    reduced = CaraccioloReducedState.from_vector(x)
    disturbance = _terrain_disturbance_from_parameters(x, terrain_parameters=terrain_parameters, config=cfg)
    eta_dot = reduced_dynamics(reduced, command, disturbance=disturbance, config=cfg)
    return np.array(
        [
            np.cos(reduced.theta) * reduced.eta1 - np.sin(reduced.theta) * reduced.eta2,
            np.sin(reduced.theta) * reduced.eta1 + np.cos(reduced.theta) * reduced.eta2,
            -reduced.eta2 / cfg.physical.d0,
            float(eta_dot[0]),
            float(eta_dot[1]),
        ],
        dtype=float,
    )



def _rk4_step(
    state: np.ndarray,
    t: float,
    dt: float,
    scenario: PC1ExcitationScenario | PC2ExcitationScenario,
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Advance the reduced state by one internal RK4 integration step."""
    def f(x_eval: np.ndarray, t_eval: float) -> np.ndarray:
        sample = scenario.sample(t_eval)
        tau = np.array([sample.tau1, sample.tau2], dtype=float)
        return _state_dot_from_torque(x_eval, tau, terrain_parameters=terrain_parameters, config=config)

    x = np.asarray(state, dtype=float)
    k1 = f(x, t)
    k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(x + dt * k3, t + dt)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)



def _recommended_internal_step(requested_dt: float) -> float:
    """Choose a conservative internal integration step for rollout accuracy."""
    return min(float(requested_dt), 0.01)



def _advance_state_over_interval(
    scenario: PC1ExcitationScenario | PC2ExcitationScenario,
    state: np.ndarray,
    t_start: float,
    t_stop: float,
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Integrate one sampling interval using one or more internal RK4 steps.

    The external reporting grid can be fairly coarse (for example ``dt=0.05``),
    so the function may subdivide each interval internally to reduce numerical
    integration error before the next reported sample is stored.
    """
    duration = float(t_stop - t_start)
    if duration <= 0.0:
        return np.asarray(state, dtype=float).copy()
    dt_internal_max = _recommended_internal_step(duration)
    num_internal = max(1, int(np.ceil(duration / dt_internal_max)))
    dt_internal = duration / num_internal
    x = np.asarray(state, dtype=float).copy()
    for step_idx in range(num_internal):
        t_eval = float(t_start + step_idx * dt_internal)
        x = _rk4_step(x, t_eval, dt_internal, scenario, terrain_parameters=terrain_parameters, config=config)
        if not np.all(np.isfinite(x)):
            raise FloatingPointError('Non-finite reduced state encountered during Caracciolo rollout')
    return x



def rollout_pc1_excitation_scenario(
    scenario: PC1ExcitationScenario,
    *,
    dt: float = 0.05,
    sim_duration: float | None = None,
    initial_state: np.ndarray | None = None,
    config: CaraccioloConfig | None = None,
) -> PC1RolloutResult:
    """Simulate one PC1 excitation scenario on the nominal reduced model.

    PC1 rollouts are *parameter-blind torque* rollouts with zero terrain
    disturbance, matching the inertial-parameter identification assumptions used
    in the milestone reports.
    """
    cfg = _cfg(config)
    duration = float(sim_duration) if sim_duration is not None else float(scenario.duration)
    num_samples = max(2, int(np.floor(duration / float(dt))) + 1)
    times = np.linspace(0.0, duration, num_samples, dtype=float)

    state = (
        np.asarray(initial_state, dtype=float).reshape(-1)
        if initial_state is not None
        else default_pc1_initial_state()
    )
    if state.shape[0] != 5:
        raise ValueError('initial_state must have shape (5,)')

    states = np.zeros((num_samples, 5), dtype=float)
    inputs = np.zeros((num_samples, 2), dtype=float)
    references = scenario.sample_history(times)

    # Store one sampled state/input pair on the reporting grid, then integrate
    # to the next grid point using the internal RK4 routine.
    for idx, t in enumerate(times):
        sample = scenario.sample(float(t))
        tau = np.array([sample.tau1, sample.tau2], dtype=float)
        states[idx, :] = state
        inputs[idx, :] = tau
        if idx + 1 < num_samples:
            state = _advance_state_over_interval(
                scenario,
                state,
                float(times[idx]),
                float(times[idx + 1]),
                terrain_parameters=None,
                config=cfg,
            )

    return PC1RolloutResult(
        scenario_name=scenario.name,
        times=times,
        states=states,
        inputs=inputs,
        references=references,
        controller_summary={
            'command_mode': 'parameter_blind_torque',
            'torque_limit': float(scenario.torque_limit),
            'disturbance_model': 'zero',
            'model_variant': 'reduced_torque_level_5state',
        },
    )



def rollout_pc2_excitation_scenario(
    scenario: PC2ExcitationScenario,
    *,
    dt: float = 0.05,
    sim_duration: float | None = None,
    initial_state: np.ndarray | None = None,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> PC2RolloutResult:
    """Simulate one PC2 excitation scenario on the terrain-aware reduced model.

    In contrast with PC1, the reduced dynamics include the state-dependent
    terrain disturbance built from the supplied ``f_r`` / ``mu`` parameter
    values.
    """
    cfg = _cfg(config)
    duration = float(sim_duration) if sim_duration is not None else float(scenario.duration)
    num_samples = max(2, int(np.floor(duration / float(dt))) + 1)
    times = np.linspace(0.0, duration, num_samples, dtype=float)

    terrain = pc2_true_terrain_parameters()
    if terrain_parameters is not None:
        terrain.update({key: float(value) for key, value in terrain_parameters.items()})

    state = (
        np.asarray(initial_state, dtype=float).reshape(-1)
        if initial_state is not None
        else default_pc2_initial_state()
    )
    if state.shape[0] != 5:
        raise ValueError('initial_state must have shape (5,)')

    states = np.zeros((num_samples, 5), dtype=float)
    inputs = np.zeros((num_samples, 2), dtype=float)
    references = scenario.sample_history(times)

    # As in PC1, the reporting grid and the internal integration grid are
    # decoupled so the generated histories stay numerically stable.
    for idx, t in enumerate(times):
        sample = scenario.sample(float(t))
        tau = np.array([sample.tau1, sample.tau2], dtype=float)
        states[idx, :] = state
        inputs[idx, :] = tau
        if idx + 1 < num_samples:
            state = _advance_state_over_interval(
                scenario,
                state,
                float(times[idx]),
                float(times[idx + 1]),
                terrain_parameters=terrain,
                config=cfg,
            )

    return PC2RolloutResult(
        scenario_name=scenario.name,
        times=times,
        states=states,
        inputs=inputs,
        references=references,
        controller_summary={
            'command_mode': 'parameter_blind_torque',
            'torque_limit': float(scenario.torque_limit),
            'disturbance_model': 'state_dependent_terrain',
            'model_variant': 'reduced_torque_level_5state',
            'f_r_true': float(terrain['f_r']),
            'mu_true': float(terrain['mu']),
            'gravity': float(terrain['gravity']),
        },
    )


# Keep the public surface focused on scenario availability and rollout helpers.
__all__ = [
    'PC1RolloutResult',
    'PC2RolloutResult',
    'available_pc1_excitation_scenarios',
    'available_pc2_excitation_scenarios',
    'default_pc1_initial_state',
    'default_pc2_initial_state',
    'rollout_pc1_excitation_scenario',
    'rollout_pc2_excitation_scenario',
]
