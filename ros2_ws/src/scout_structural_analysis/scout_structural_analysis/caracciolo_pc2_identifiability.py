# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""PC2 identifiability studies for terrain parameters in the Caracciolo model.

This file is the PC2 counterpart of ``caracciolo_identifiability.py``. The
focus shifts from inertial parameters to terrain-related quantities entering the
reduced torque-level model:

- ``PC2A``: rolling-resistance parameter only;
- ``PC2B``: friction-related parameter only;
- ``PC2``: the joint terrain-parameter pair.

As in PC1, the workflow combines:

1. local structural identifiability on an augmented reduced model;
2. local algebraic identifiability of the mode-aware terrain regressor;
3. finite-horizon excitation screening on canonical scenarios;
4. cumulative least-squares validation on noiseless reduced-model rollouts.

The reduced-state output hypothesis is intentionally frozen on ``R1`` because
the milestone studies assume direct access to the reduced coordinates used to
build the interval-integral regressors.
"""

from dataclasses import asdict, dataclass

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.reduction import static_feedback_torques_explicit, terrain_disturbance_from_state
from scout_model_caracciolo.state import CaraccioloReducedState
from scout_structural_analysis.caracciolo_identification_rollout import rollout_pc2_excitation_scenario
from scout_structural_analysis.caracciolo_measurement_models import build_caracciolo_pc2_measurement_history
from scout_structural_analysis.caracciolo_pc2_regression import (
    accumulate_pc2_regressor,
    accumulate_pc2_regressor_windowed,
    pc2_least_squares_identification,
    pc2_local_regression_sample,
    pc2_parameter_names,
    pc2_regressor_metrics,
    pc2_true_terrain_parameters,
    pc2_true_theta,
    pc2_window_regression_rows,
)
from scout_structural_analysis.caracciolo_pc2_scenarios import (
    DEFAULT_PC2_SCENARIO_SETS,
    available_pc2_excitation_scenarios,
    build_pc2_excitation_scenario,
)
from scout_structural_analysis.numerical_tools import FiniteDifferenceConfig, RankToleranceConfig, svd_rank
from scout_structural_analysis.observability_caracciolo import (
    linearized_observability_from_output_caracciolo,
    local_observability_codistribution_from_output_caracciolo,
)


PC2_OUTPUT_SET = 'R1'
# PC2A isolates rolling resistance, PC2B isolates friction, and PC2 couples
# both terrain parameters in a joint identification problem.
PC2_GROUPS = ('PC2A', 'PC2B', 'PC2')
# Quantities held fixed while asking whether the terrain sub-parameters are
# structurally/practically identifiable.
BASE_KNOWN_PARAMETER_ASSUMPTIONS = ['m', 'I_z', 'r', 't', 'd0', 'a', 'b']


@dataclass(frozen=True)
class _ArrayState:
    """Minimal wrapper matching the interface expected by observability helpers."""

    vector: np.ndarray

    def as_vector(self) -> np.ndarray:
        """Return a defensive copy of the stored vector."""
        return np.asarray(self.vector, dtype=float).copy()


class PC2AugmentedReducedModel:
    """Augmented reduced model for structural PC2 identifiability.

    The physical reduced state is

        x_red = [X, Y, theta, eta1, eta2]

    and one or two terrain parameters are appended depending on the selected
    group. They are treated as constant states so local identifiability can be
    analyzed as observability of an augmented nonlinear system.
    """

    def __init__(
        self,
        group: str,
        config: CaraccioloConfig | None = None,
        terrain_parameters: dict[str, float] | None = None,
    ) -> None:
        self.group = _normalize_group(group)
        self.config = load_config() if config is None else config
        self.nominal_theta = pc2_true_theta(self.group)
        self.nominal_terrain = _terrain_parameters(terrain_parameters)

    def state_dimension(self) -> int:
        """Return the augmented-state dimension for the selected PC2 group."""
        return 5 + len(pc2_parameter_names(self.group))

    def input_dimension(self) -> int:
        """Return the wheel-torque input dimension ``[tau_L, tau_R]``."""
        return 2

    def default_state(self) -> _ArrayState:
        """Return a nominal non-singular augmented state."""
        return _ArrayState(
            np.concatenate([
                np.array([0.0, 0.0, 0.0, 0.6, 0.0], dtype=float),
                self.nominal_theta,
            ])
        )

    def derivative(self, x_aug: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """Evaluate the augmented reduced dynamics under a torque command.

        The appended terrain parameters have zero derivative. The reduced-state
        dynamics are evaluated using the selected terrain hypothesis embedded in
        the augmented state.
        """
        x, theta_group = _split_augmented_state(x_aug, self.group)
        terrain = self.nominal_terrain.copy()
        if self.group == 'PC2A':
            terrain['f_r'] = float(theta_group[0])
        elif self.group == 'PC2B':
            terrain['mu'] = float(theta_group[0])
        else:
            terrain['f_r'] = float(theta_group[0])
            terrain['mu'] = float(theta_group[1])

        reduced = CaraccioloReducedState.from_vector(x)
        command = np.asarray(tau, dtype=float).reshape(-1)
        if command.shape[0] != 2:
            raise ValueError('PC2 augmented model expects a 2-element torque input')

        disturbance = terrain_disturbance_from_state(
            x,
            mu=float(terrain['mu']),
            f_r=float(terrain['f_r']),
            gravity=float(terrain['gravity']),
            config=self.config,
        )
        eta_dot = np.asarray(reduced_dynamics(reduced, command, disturbance=disturbance, config=self.config), dtype=float)
        return np.concatenate(
            [
                np.array(
                    [
                        np.cos(reduced.theta) * reduced.eta1 - np.sin(reduced.theta) * reduced.eta2,
                        np.sin(reduced.theta) * reduced.eta1 + np.cos(reduced.theta) * reduced.eta2,
                        -reduced.eta2 / self.config.physical.d0,
                        float(eta_dot[0]),
                        float(eta_dot[1]),
                    ],
                    dtype=float,
                ),
                np.zeros(len(theta_group), dtype=float),
            ]
        )


from scout_model_caracciolo.reduction import reduced_dynamics



def _cfg(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Load the default Caracciolo configuration when absent."""
    return load_config() if config is None else config



def _normalize_group(group: str) -> str:
    """Normalize and validate the requested PC2 subgroup name."""
    key = str(group).strip().upper()
    if key not in PC2_GROUPS:
        raise ValueError(f'Unsupported Caracciolo PC2 parameter group: {group}')
    return key



def _step_cfg_dict(step_cfg: FiniteDifferenceConfig | None) -> dict[str, float]:
    """Serialize finite-difference settings into a plain dictionary."""
    return asdict(step_cfg or FiniteDifferenceConfig())



def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize numerical-rank tolerances into a plain dictionary."""
    return asdict(rank_cfg or RankToleranceConfig())



def _reduced_state(state: np.ndarray) -> np.ndarray:
    """Normalize inputs to the 5-state reduced Caracciolo representation."""
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] == 5:
        return arr.copy()
    if arr.shape[0] == 6:
        return arr[:5].copy()
    raise ValueError('Caracciolo PC2 reduced state must have 5 elements (or 6 for extended-state input)')



def _split_augmented_state(x_aug: np.ndarray, group: str) -> tuple[np.ndarray, np.ndarray]:
    """Split ``[x_red, theta_group]`` according to the selected PC2 subgroup."""
    key = _normalize_group(group)
    param_dim = len(pc2_parameter_names(key))
    arr = np.asarray(x_aug, dtype=float).reshape(-1)
    if arr.shape[0] != 5 + param_dim:
        raise ValueError(f'Expected augmented PC2 state with {5 + param_dim} elements for group {key}')
    return arr[:5].copy(), arr[5:].copy()



def _pc2_output_eval(output_set: str):
    """Return the reduced-state output map used by the PC2 milestone."""
    key = str(output_set).strip().upper()
    if key != PC2_OUTPUT_SET:
        raise NotImplementedError("Caracciolo PC2 is intentionally frozen on output_set='R1' for this milestone")
    return lambda x_aug: np.asarray(x_aug, dtype=float).reshape(-1)[:5]



def _terrain_parameters(terrain_parameters: dict[str, float] | None = None) -> dict[str, float]:
    """Return the terrain parameter dictionary, optionally overriding defaults."""
    terrain = pc2_true_terrain_parameters()
    if terrain_parameters is not None:
        terrain.update({key: float(value) for key, value in terrain_parameters.items()})
    return terrain



def _known_parameter_assumptions(group: str) -> list[str]:
    """List the fixed assumptions associated with one PC2 identification group."""
    key = _normalize_group(group)
    assumptions = list(BASE_KNOWN_PARAMETER_ASSUMPTIONS)
    if key == 'PC2A':
        assumptions.extend(['mu = 0.8', 'state-dependent terrain model'])
    elif key == 'PC2B':
        assumptions.extend(['f_r = 0.1', 'state-dependent terrain model'])
    else:
        assumptions.extend(['state-dependent terrain model'])
    return assumptions



def _parameter_rank_from_matrix(
    matrix: np.ndarray,
    *,
    state_dim: int = 5,
    normalization: str = 'rows',
    rank_cfg: RankToleranceConfig | None = None,
) -> int:
    """Estimate parameter-only rank beyond the physical-state contribution.

    The augmented observability matrix mixes sensitivity to reduced-state
    coordinates and sensitivity to appended terrain parameters. This helper
    subtracts the numerical rank already explained by the first five state
    columns and interprets the remainder as terrain-parameter information.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.size == 0:
        return 0
    full_rank = int(svd_rank(arr, normalization=normalization, rank_cfg=rank_cfg)['rank'])
    state_rank = int(svd_rank(arr[:, :state_dim], normalization=normalization, rank_cfg=rank_cfg)['rank'])
    return max(0, full_rank - state_rank)



def _rest_state() -> np.ndarray:
    """Canonical reduced rest state used in local PC2 prechecks."""
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)



def _straight_state() -> np.ndarray:
    """Canonical straight-motion reduced state used in local PC2 prechecks."""
    return np.array([0.0, 0.0, 0.0, 0.8, 0.0], dtype=float)



def _turn_state(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Canonical turning-motion reduced state used in local PC2 prechecks."""
    cfg = _cfg(config)
    return np.array([0.0, 0.0, 0.0, 0.8, -cfg.physical.d0 * 0.4], dtype=float)



def _terrain_disturbance(state: np.ndarray, *, terrain_parameters: dict[str, float] | None = None, config: CaraccioloConfig | None = None):
    """Evaluate the terrain disturbance used by the reduced PC2 model."""
    cfg = _cfg(config)
    x = _reduced_state(state)
    terrain = _terrain_parameters(terrain_parameters)
    return terrain_disturbance_from_state(
        x,
        mu=float(terrain['mu']),
        f_r=float(terrain['f_r']),
        gravity=float(terrain['gravity']),
        config=cfg,
    )



def _active_straight_torque(
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Representative active torque pair for straight-motion terrain probing."""
    cfg = _cfg(config)
    state = _straight_state()
    disturbance = _terrain_disturbance(state, terrain_parameters=terrain_parameters, config=cfg)
    return np.asarray(
        static_feedback_torques_explicit(state, np.array([0.30, 0.0], dtype=float), disturbance=disturbance, config=cfg),
        dtype=float,
    )



def _active_turn_torque(
    *,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Representative active torque pair for turning-motion terrain probing."""
    cfg = _cfg(config)
    state = _turn_state(cfg)
    disturbance = _terrain_disturbance(state, terrain_parameters=terrain_parameters, config=cfg)
    return np.asarray(
        static_feedback_torques_explicit(state, np.array([0.22, 0.35], dtype=float), disturbance=disturbance, config=cfg),
        dtype=float,
    )



def pc2_local_identifiability(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    group: str,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, object]:
    """Run the pointwise PC2 regressor-identifiability test at one state/input.

    This is the algebraic local view: build the terrain regressor sample,
    inspect its rank/singular values, and compute the least-squares estimate and
    uniqueness verdict.
    """
    key = _normalize_group(group)
    sample = pc2_local_regression_sample(
        _reduced_state(state),
        np.asarray(tau, dtype=float).reshape(-1),
        group=key,
        terrain_parameters=terrain_parameters,
        config=config,
    )
    metrics = pc2_regressor_metrics(sample.phi, rank_cfg=rank_cfg)
    estimate = pc2_least_squares_identification(sample.phi, sample.y)
    return {
        'phi': sample.phi,
        'y': sample.y,
        'eta_dot': sample.eta_dot,
        'rank': int(metrics['rank']),
        'metrics': metrics,
        'estimate': estimate,
        'estimate_is_unique': bool(metrics['theta_ls_is_unique']),
        'signals': sample.signals,
        'phi_full': sample.phi_full,
        'y_full': sample.y_full,
    }



def pc2_augmented_structural_identifiability(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    group: str,
    output_set: str = PC2_OUTPUT_SET,
    max_depth: int = 1,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Run structural PC2 identifiability on the augmented reduced model.

    The question is posed as observability of the augmented state

        [X, Y, theta, eta1, eta2, theta_group]

    under the reduced-state output ``R1``. The report compares nonlinear and
    linearized observability ranks and estimates how much of that rank comes
    specifically from terrain-parameter directions.
    """
    key = _normalize_group(group)
    cfg = _cfg(config)
    aug_model = PC2AugmentedReducedModel(key, cfg, terrain_parameters=terrain_parameters)
    x_aug = np.concatenate([_reduced_state(state), pc2_true_theta(key)], dtype=float)
    output_eval = _pc2_output_eval(output_set)

    nonlinear = local_observability_codistribution_from_output_caracciolo(
        aug_model,
        x_aug,
        output_eval,
        label_prefix=f'{str(output_set).lower()}_{key.lower()}',
        max_depth=max_depth,
        include_input_lie=True,
        step_cfg=step_cfg,
        rank_cfg=rank_cfg,
    )
    linearized = linearized_observability_from_output_caracciolo(
        aug_model,
        x_aug,
        output_eval,
        step_cfg=step_cfg,
        rank_cfg=rank_cfg,
    )

    nonlinear_parameter_rank = _parameter_rank_from_matrix(nonlinear['matrix'], state_dim=5, normalization='rows', rank_cfg=rank_cfg)
    linearized_parameter_rank = _parameter_rank_from_matrix(linearized['matrix'], state_dim=5, normalization='rows', rank_cfg=rank_cfg)
    nonlinear_state_rank = int(svd_rank(nonlinear['matrix'][:, :5], normalization='rows', rank_cfg=rank_cfg)['rank']) if nonlinear['matrix'].size else 0
    linearized_state_rank = int(svd_rank(linearized['matrix'][:, :5], normalization='rows', rank_cfg=rank_cfg)['rank']) if linearized['matrix'].size else 0

    return {
        'output_set': str(output_set).strip().upper(),
        'parameter_group_name': key,
        'parameter_group': list(pc2_parameter_names(key)),
        'augmented_state': x_aug,
        'nonlinear_rank': int(nonlinear['rank']),
        'nonlinear_state_rank': nonlinear_state_rank,
        'nonlinear_parameter_rank': nonlinear_parameter_rank,
        'nonlinear_metrics': nonlinear['metrics'],
        'nonlinear_basis_labels': nonlinear['basis_labels'],
        'nonlinear_rank_is_lower_bound': bool(nonlinear['rank_is_lower_bound']),
        'nonlinear_terminated_by': nonlinear['terminated_by'],
        'linearized_rank': int(linearized['rank']),
        'linearized_state_rank': linearized_state_rank,
        'linearized_parameter_rank': linearized_parameter_rank,
        'linearized_metrics': linearized['metrics'],
        'linearized_raw_metrics': linearized['raw_metrics'],
        'linearized_rank_method': linearized['rank_method'],
        'linearized_krylov_steps': linearized['krylov_steps'],
    }



def pc2_local_precheck_report(
    *,
    group: str,
    output_set: str = PC2_OUTPUT_SET,
    max_depth: int = 1,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Assemble the milestone PC2 local sanity-check report.

    The report juxtaposes:
    - augmented-state structural identifiability ranks;
    - local terrain-regressor diagnostics at canonical regimes;
    - an accumulated active-window check built from the locally informative
      operating points for the chosen terrain subgroup.
    """
    key = _normalize_group(group)
    cfg = _cfg(config)
    terrain = _terrain_parameters(terrain_parameters)
    rest = _rest_state()
    straight = _straight_state()
    turn = _turn_state(cfg)
    straight_active_tau = _active_straight_torque(terrain_parameters=terrain, config=cfg)
    turn_active_tau = _active_turn_torque(terrain_parameters=terrain, config=cfg)

    cases = {
        'rest_passive': (rest, np.zeros(2, dtype=float)),
        'straight_passive': (straight, np.zeros(2, dtype=float)),
        'straight_active': (straight, straight_active_tau),
        'turn_passive': (turn, np.zeros(2, dtype=float)),
        'turn_active': (turn, turn_active_tau),
    }

    report: dict[str, object] = {
        'analysis_scope': 'pc2_local_precheck: reduced-model augmented-state structural identifiability plus local terrain-regressor diagnostics',
        'model_name': 'caracciolo',
        'model_variant': 'reduced_torque_level_5state',
        'parameter_group_name': key,
        'parameter_group': list(pc2_parameter_names(key)),
        'output_set': str(output_set).strip().upper(),
        'max_depth': int(max_depth),
        'finite_difference': _step_cfg_dict(step_cfg),
        'rank_tolerance': _rank_cfg_dict(rank_cfg),
        'known_parameter_assumptions': _known_parameter_assumptions(key),
        'terrain_truth': terrain,
        'identification_mode': 'model_based_direct_state_measurement',
        'methodological_position': 'reduced_torque_level_pc2_local_precheck',
        'local_regressor_note': (
            'The local terrain regressor diagnostic is a pointwise reduced-model test. Final milestone closure still depends on mode-aware trajectory excitation and estimator validation.'
        ),
        'interpretation_note': (
            'This report is a local sanity check only. A nonzero local parameter rank or a locally unique least-squares estimate is not, by itself, the final identification claim.'
        ),
        'local_vs_trajectory_note': (
            'Mode-aware trajectory excitation remains necessary because the terrain terms are state-dependent and piecewise. Local augmented observability does not guarantee finite-horizon practical convergence.'
        ),
        'structural_parameter_rank_note': (
            'The augmented-state structural parameter rank is computed with admissible torque directions included through input Lie derivatives. It should not be confused with practical excitation on a finite rollout.'
        ),
        'observability_alignment_note': (
            'PC2 local precheck is posed on the reduced torque-level model with direct reduced-state output R1. '
            'It is intentionally separate from the full-plant Y3/Z observability milestone.'
        ),
    }

    local_samples: dict[str, dict[str, object]] = {}
    for name, (state, tau) in cases.items():
        structural = pc2_augmented_structural_identifiability(
            state,
            tau,
            group=key,
            output_set=output_set,
            max_depth=max_depth,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
            terrain_parameters=terrain,
            config=cfg,
        )
        local = pc2_local_identifiability(
            state,
            tau,
            group=key,
            terrain_parameters=terrain,
            config=cfg,
            rank_cfg=rank_cfg,
        )
        report[name] = {
            'state': np.asarray(state, dtype=float),
            'input': np.asarray(tau, dtype=float),
            'structural_nonlinear_rank': structural['nonlinear_rank'],
            'structural_nonlinear_state_rank': structural['nonlinear_state_rank'],
            'structural_nonlinear_parameter_rank': structural['nonlinear_parameter_rank'],
            'structural_nonlinear_metrics': structural['nonlinear_metrics'],
            'structural_nonlinear_basis_labels': structural['nonlinear_basis_labels'],
            'structural_nonlinear_rank_is_lower_bound': structural['nonlinear_rank_is_lower_bound'],
            'structural_nonlinear_terminated_by': structural['nonlinear_terminated_by'],
            'structural_linearized_rank': structural['linearized_rank'],
            'structural_linearized_state_rank': structural['linearized_state_rank'],
            'structural_linearized_parameter_rank': structural['linearized_parameter_rank'],
            'structural_linearized_metrics': structural['linearized_metrics'],
            'structural_linearized_raw_metrics': structural['linearized_raw_metrics'],
            'structural_linearized_rank_method': structural['linearized_rank_method'],
            'regressor_rank': local['rank'],
            'regressor_metrics': local['metrics'],
            'theta_ls': np.asarray(local['estimate']['theta'], dtype=float),
            'theta_ls_is_unique': bool(local['estimate_is_unique']),
            'theta_ls_note': (
                'Least-squares estimate is unique for the local terrain regressor.'
                if local['estimate_is_unique']
                else 'Least-squares estimate is not unique because the local terrain regressor is rank-deficient.'
            ),
            'singular_values': np.asarray(local['estimate']['singular_values'], dtype=float),
            'eta_dot': np.asarray(local['eta_dot'], dtype=float),
            'phi_full': np.asarray(local['phi_full'], dtype=float),
            'y_full': np.asarray(local['y_full'], dtype=float),
        }
        local_samples[name] = local

    if key == 'PC2A':
        # Rolling-resistance identification is primarily excited by straight
        # motion, so only the straight active case is accumulated here.
        active_phi = [np.asarray(local_samples['straight_active']['phi'], dtype=float)]
        active_y = [np.asarray(local_samples['straight_active']['y'], dtype=float)]
        active_cases = ['straight_active']
    elif key == 'PC2B':
        # Friction-related excitation is mainly exposed in turning motion.
        active_phi = [np.asarray(local_samples['turn_active']['phi'], dtype=float)]
        active_y = [np.asarray(local_samples['turn_active']['y'], dtype=float)]
        active_cases = ['turn_active']
    else:
        # The joint two-parameter problem needs both straight and turning active
        # regimes to expose the two independent terrain directions.
        active_phi = [
            np.asarray(local_samples['straight_active']['phi'], dtype=float),
            np.asarray(local_samples['turn_active']['phi'], dtype=float),
        ]
        active_y = [
            np.asarray(local_samples['straight_active']['y'], dtype=float),
            np.asarray(local_samples['turn_active']['y'], dtype=float),
        ]
        active_cases = ['straight_active', 'turn_active']

    active_window = accumulate_pc2_regressor(active_phi, active_y, group=key, rank_cfg=rank_cfg)
    report['active_window'] = {
        'analysis_scope': 'terrain-regressor accumulation over the locally informative active operating-point window',
        'active_cases': active_cases,
        'rank': int(active_window['rank']),
        'regressor_rank': int(active_window['rank']),
        'metrics': active_window['metrics'],
        'theta_ls': np.asarray(active_window['estimate']['theta'], dtype=float),
        'theta_ls_is_unique': bool(active_window['estimate_is_unique']),
        'theta_ls_note': (
            'Least-squares estimate is unique for the accumulated local terrain regressor.'
            if active_window['estimate_is_unique']
            else 'Least-squares estimate is not unique because the accumulated local terrain regressor is rank-deficient.'
        ),
        'singular_values': np.asarray(active_window['estimate']['singular_values'], dtype=float),
    }
    return report



def _scenario_summary(references: dict[str, np.ndarray]) -> dict[str, object]:
    """Summarize the commanded common/differential torque content of a scenario."""
    s_tau = np.asarray(references['s_tau'], dtype=float)
    d_tau = np.asarray(references['d_tau'], dtype=float)
    sign_changes = int(np.sum(np.abs(np.diff(np.signbit(d_tau).astype(int))) > 0)) if d_tau.size > 1 else 0
    return {
        's_tau_min': float(np.min(s_tau)) if s_tau.size else 0.0,
        's_tau_max': float(np.max(s_tau)) if s_tau.size else 0.0,
        'd_tau_min': float(np.min(d_tau)) if d_tau.size else 0.0,
        'd_tau_max': float(np.max(d_tau)) if d_tau.size else 0.0,
        'tau1_abs_max': float(np.max(np.abs(references['tau1']))) if references['tau1'].size else 0.0,
        'tau2_abs_max': float(np.max(np.abs(references['tau2']))) if references['tau2'].size else 0.0,
        'd_tau_sign_changes': sign_changes,
    }



def _rollout_boundedness_summary(
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    torque_limit: float,
) -> dict[str, object]:
    """Check whether a simulated rollout stays within simple safety envelopes."""
    x = np.asarray(states, dtype=float)
    tau = np.asarray(inputs, dtype=float)
    all_finite = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(tau)))
    eta1_abs_max = float(np.max(np.abs(x[:, 3]))) if x.size else 0.0
    eta2_abs_max = float(np.max(np.abs(x[:, 4]))) if x.size else 0.0
    theta_abs_max = float(np.max(np.abs(x[:, 2]))) if x.size else 0.0
    pose_radius_max = float(np.max(np.linalg.norm(x[:, 0:2], axis=1))) if x.size else 0.0
    torque_abs_max = float(np.max(np.abs(tau))) if tau.size else 0.0

    eta1_bound = 3.0
    eta2_bound = 2.2
    theta_bound = float(8.0 * np.pi)
    torque_bound = float(torque_limit) + 1.0e-9

    return {
        'all_finite': all_finite,
        'eta1_abs_max': eta1_abs_max,
        'eta2_abs_max': eta2_abs_max,
        'theta_abs_max': theta_abs_max,
        'pose_radius_max': pose_radius_max,
        'torque_abs_max': torque_abs_max,
        'eta1_bound': eta1_bound,
        'eta2_bound': eta2_bound,
        'theta_bound': theta_bound,
        'torque_bound': torque_bound,
        'is_bounded': bool(
            all_finite
            and eta1_abs_max <= eta1_bound
            and eta2_abs_max <= eta2_bound
            and theta_abs_max <= theta_bound
            and torque_abs_max <= torque_bound
        ),
    }



def pc2_excitation_report_from_samples(
    times: np.ndarray,
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    group: str,
    scenario_name: str,
    references: dict[str, np.ndarray] | None = None,
    output_set: str = PC2_OUTPUT_SET,
    window_kind: str = 'both',
    window_duration: float | None = 1.5,
    rank_cfg: RankToleranceConfig | None = None,
    boundedness_summary: dict[str, object] | None = None,
    controller_summary: dict[str, object] | None = None,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Build a PC2 excitation report from already simulated sample histories.

    This is the finite-horizon regressor view. Sample histories are converted
    into interval-integral terrain-regression rows, then filtered through the
    mode-aware validity logic before cumulative/sliding excitation metrics are
    computed.
    """
    key = _normalize_group(group)
    cfg = _cfg(config)
    terrain = _terrain_parameters(terrain_parameters)
    sample_times = np.asarray(times, dtype=float).reshape(-1)
    state_history = np.asarray(states, dtype=float)
    torque_history = np.asarray(inputs, dtype=float)
    measurement_history = build_caracciolo_pc2_measurement_history(
        sample_times,
        state_history,
        torque_history,
        output_set=output_set,
        parameter_group=key,
    )
    regression_bundle = pc2_window_regression_rows(
        measurement_history,
        torque_history,
        group=key,
        terrain_parameters=terrain,
        config=cfg,
    )
    # PC2 keeps track of all intervals, including those rejected by the
    # mode-aware validity logic, so later plots/reports can show exactly when
    # informative terrain windows are available.
    full_times, accepted_mask = _full_timeline_from_validity_history(regression_bundle['row_validity_history'])
    windowed = accumulate_pc2_regressor_windowed(
        regression_bundle['phi_rows'],
        regression_bundle['y_rows'],
        regression_bundle['row_times'],
        group=key,
        window_kind=window_kind,
        window_duration=window_duration,
        rank_cfg=rank_cfg,
    )
    windowed = {
        name: _expand_window_report_to_full_timeline(report, full_times=full_times, accepted_mask=accepted_mask)
        for name, report in windowed.items()
    }
    report: dict[str, object] = {
        'analysis_scope': 'pc2_excitation_from_reduced_torque_level_samples_with_interval_integral_mode_aware_terrain_regression',
        'model_name': 'caracciolo',
        'model_variant': 'reduced_torque_level_5state',
        'scenario_name': str(scenario_name),
        'parameter_group_name': key,
        'parameter_group': list(pc2_parameter_names(key)),
        'output_set': str(output_set).strip().upper(),
        'identification_mode': 'model_based_direct_state_measurement',
        'known_parameter_assumptions': _known_parameter_assumptions(key),
        'measurement_summary': measurement_history['measurement_summary'],
        'reconstruction_diagnostics': measurement_history['reconstruction_diagnostics'],
        'trajectory_info': {
            'num_samples': int(sample_times.size),
            'num_regression_rows': int(len(regression_bundle['phi_rows'])),
            'duration': float(sample_times[-1] - sample_times[0]) if sample_times.size else 0.0,
            'dt_nominal': float(np.median(np.diff(sample_times))) if sample_times.size > 1 else 0.0,
        },
        'window_kind': str(window_kind),
        'window_duration': None if window_duration is None else float(window_duration),
        'rank_tolerance': _rank_cfg_dict(rank_cfg),
        'terrain_truth': terrain,
        'regressor_note': (
            'The PC2 terrain regression is built on the reduced torque-level Caracciolo model using interval-integral rows and mode-aware filtering. It avoids raw numerical differentiation and accepts only windows whose contact-sign structure is informative for the selected terrain group.'
        ),
        'methodological_position_note': (
            'This report evaluates excitation quality only. Final identification success is claimed only when boundedness, informative windows and terrain-parameter estimate quality are simultaneously satisfied.'
        ),
        'observability_alignment_note': (
            'The excitation screen assumes direct reduced-state sensing R1, so it is not an output-only observability result on the extended 6-state plant.'
        ),
        'simulation_regime_note': (
            'These samples are generated on the nominal reduced model with exact terrain truth and without injected measurement noise. '
            'They are valid for structural excitation screening, not for robustness claims.'
        ),
        'row_validity_summary': regression_bundle['row_validity_summary'],
    }
    if references is not None:
        report['reference_summary'] = _scenario_summary(references)
    if boundedness_summary is not None:
        report['boundedness'] = boundedness_summary
    if controller_summary is not None:
        report['controller_summary'] = controller_summary
    if 'cumulative' in windowed:
        report['cumulative'] = windowed['cumulative']
    if 'sliding' in windowed:
        report['sliding'] = windowed['sliding']
    return report



def _window_is_exciting(window_report: dict[str, object], *, param_dim: int) -> bool:
    """Apply the milestone heuristic deciding whether one window is informative."""
    metrics = window_report['final_metrics']
    tol = float(metrics['rank_tolerance'])
    return bool(
        int(window_report['final_rank']) == int(param_dim)
        and bool(window_report['final_theta_ls_is_unique'])
        and float(metrics['sigma_min']) > 10.0 * tol
        and float(metrics['lambda_min']) > 100.0 * (tol ** 2)
    )



def _has_sufficient_valid_windows(scenario_report: dict[str, object], *, param_dim: int) -> bool:
    """Require enough accepted mode-valid intervals for the chosen group size."""
    summary = scenario_report.get('row_validity_summary', {})
    accepted = int(summary.get('accepted_intervals', 0))
    return bool(accepted >= max(1, param_dim))



def _scenario_is_excitation_candidate(scenario_report: dict[str, object], *, param_dim: int) -> bool:
    """Return whether a scenario is bounded and exciting for PC2."""
    cumulative = scenario_report.get('cumulative')
    sliding = scenario_report.get('sliding')
    boundedness = scenario_report.get('boundedness')
    if isinstance(boundedness, dict) and not bool(boundedness.get('is_bounded', False)):
        return False
    if not _has_sufficient_valid_windows(scenario_report, param_dim=param_dim):
        return False
    if not isinstance(cumulative, dict) or not _window_is_exciting(cumulative, param_dim=param_dim):
        return False
    if isinstance(sliding, dict) and not _window_is_exciting(sliding, param_dim=param_dim):
        return False
    return True



def pc2_excitation_report(
    *,
    group: str,
    scenario_set: tuple[str, ...] | list[str] | None = None,
    output_set: str = PC2_OUTPUT_SET,
    dt: float = 0.05,
    sim_duration: float | None = None,
    window_kind: str = 'both',
    window_duration: float = 1.5,
    max_depth: int = 1,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Run the full PC2 excitation screening over a scenario family.

    Each scenario is rolled out on the nominal reduced model, converted into
    mode-aware terrain-regression rows, screened for boundedness and window
    validity, and finally scored by cumulative/sliding excitation metrics.
    """
    key = _normalize_group(group)
    cfg = _cfg(config)
    terrain = _terrain_parameters(terrain_parameters)
    scenario_names = tuple(scenario_set) if scenario_set is not None else DEFAULT_PC2_SCENARIO_SETS[key]
    local_precheck = pc2_local_precheck_report(
        group=key,
        output_set=output_set,
        max_depth=max_depth,
        step_cfg=step_cfg,
        rank_cfg=rank_cfg,
        terrain_parameters=terrain,
        config=cfg,
    )

    scenarios_report: dict[str, object] = {}
    excitation_candidates: list[str] = []
    command_mode = None
    param_dim = len(pc2_parameter_names(key))
    for name in scenario_names:
        scenario = build_pc2_excitation_scenario(name, duration=sim_duration)
        rollout = rollout_pc2_excitation_scenario(
            scenario,
            dt=dt,
            sim_duration=sim_duration,
            terrain_parameters=terrain,
            config=cfg,
        )
        boundedness_summary = _rollout_boundedness_summary(
            rollout.states,
            rollout.inputs,
            torque_limit=float(rollout.controller_summary['torque_limit']),
        )
        scenario_report = pc2_excitation_report_from_samples(
            rollout.times,
            rollout.states,
            rollout.inputs,
            group=key,
            scenario_name=scenario.name,
            references=rollout.references,
            output_set=output_set,
            window_kind=window_kind,
            window_duration=window_duration,
            rank_cfg=rank_cfg,
            boundedness_summary=boundedness_summary,
            controller_summary=rollout.controller_summary,
            terrain_parameters=terrain,
            config=cfg,
        )
        scenarios_report[scenario.name] = scenario_report
        command_mode = rollout.controller_summary.get('command_mode', command_mode)
        if _scenario_is_excitation_candidate(scenario_report, param_dim=param_dim):
            excitation_candidates.append(scenario.name)

    best_sigma = -np.inf
    best_sigma_scenario = None
    best_lambda = -np.inf
    best_lambda_scenario = None
    for name, scenario_report in scenarios_report.items():
        cumulative = scenario_report.get('cumulative')
        if not isinstance(cumulative, dict):
            continue
        sigma = float(cumulative['final_metrics']['sigma_min'])
        lam = float(cumulative['final_metrics']['lambda_min'])
        if sigma > best_sigma:
            best_sigma = sigma
            best_sigma_scenario = name
        if lam > best_lambda:
            best_lambda = lam
            best_lambda_scenario = name

    return {
        'analysis_scope': 'reduced-model PC2 excitation study with torque-level parameter-blind inputs and interval-integral mode-aware terrain regressors',
        'model_name': 'caracciolo',
        'model_variant': 'reduced_torque_level_5state',
        'parameter_group_name': key,
        'parameter_group': list(pc2_parameter_names(key)),
        'output_set': str(output_set).strip().upper(),
        'identification_mode': 'model_based_direct_state_measurement',
        'terrain_truth': terrain,
        'methodological_position_note': (
            'Final identification success is claimed only when boundedness, excitation quality, valid terrain windows and terrain-parameter estimate quality are simultaneously satisfied on the reduced torque-level Caracciolo model.'
        ),
        'scenario_set': list(scenario_names),
        'dt': float(dt),
        'sim_duration_override': None if sim_duration is None else float(sim_duration),
        'window_kind': str(window_kind),
        'window_duration': float(window_duration),
        'max_depth': int(max_depth),
        'finite_difference': _step_cfg_dict(step_cfg),
        'rank_tolerance': _rank_cfg_dict(rank_cfg),
        'excitation_command_mode': command_mode,
        'excitation_interpretation_note': (
            'These candidates certify excitation quality only. They do not certify terrain-parameter estimate quality by themselves; that verdict belongs to estimator validation.'
        ),
        'local_precheck': local_precheck,
        'scenarios': scenarios_report,
        'excitation_candidates': excitation_candidates,
        'best_sigma_min_scenario': best_sigma_scenario,
        'best_lambda_min_scenario': best_lambda_scenario,
        'known_parameter_assumptions': _known_parameter_assumptions(key),
    }



def _cumulative_least_squares_progression(phi_rows: list[np.ndarray], y_rows: list[np.ndarray], *, param_dim: int) -> np.ndarray:
    """Track how the PC2 least-squares estimate evolves as rows accumulate."""
    progression: list[np.ndarray] = []
    theta = np.zeros(param_dim, dtype=float)
    for stop in range(1, len(phi_rows) + 1):
        phi = np.vstack([np.asarray(item, dtype=float) for item in phi_rows[:stop]])
        y = np.concatenate([np.asarray(item, dtype=float).reshape(-1) for item in y_rows[:stop]])
        estimate = pc2_least_squares_identification(phi, y)
        theta = np.maximum(np.asarray(estimate['theta'], dtype=float), 0.0)
        progression.append(theta.copy())
    return np.asarray(progression, dtype=float)


def _full_timeline_from_validity_history(row_validity_history: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    """Extract the full interval timeline and validity mask from PC2 rows."""
    if not row_validity_history:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=bool)
    times = np.array([float(item['time_mid']) for item in row_validity_history], dtype=float)
    accepted = np.array([bool(item['is_valid']) for item in row_validity_history], dtype=bool)
    return times, accepted


def _expand_scalar_progression(
    accepted_values: list[float] | np.ndarray,
    full_times: np.ndarray,
    accepted_mask: np.ndarray,
    *,
    default: float,
) -> list[float]:
    """Lift a progression defined only on accepted windows to the full timeline.

    Rejected intervals inherit the most recent accepted value so plots and
    reports remain aligned with the complete mode-validity history.
    """
    accepted_arr = np.asarray(accepted_values, dtype=float).reshape(-1)
    expanded: list[float] = []
    cursor = 0
    current = float(default)
    for is_valid in np.asarray(accepted_mask, dtype=bool):
        if is_valid and cursor < accepted_arr.size:
            current = float(accepted_arr[cursor])
            cursor += 1
        expanded.append(current)
    if len(expanded) != int(full_times.size):
        raise RuntimeError('Expanded scalar progression must match the full interval timeline')
    return expanded


def _expand_vector_progression(
    accepted_values: np.ndarray,
    full_times: np.ndarray,
    accepted_mask: np.ndarray,
    *,
    param_dim: int,
    default: np.ndarray | None = None,
) -> np.ndarray:
    """Vector-valued counterpart of `_expand_scalar_progression()`."""
    accepted_arr = np.asarray(accepted_values, dtype=float)
    if accepted_arr.size == 0:
        accepted_arr = np.zeros((0, param_dim), dtype=float)
    elif accepted_arr.ndim == 1:
        accepted_arr = accepted_arr.reshape(-1, param_dim)
    if accepted_arr.shape[1] != param_dim:
        raise ValueError('Accepted vector progression has the wrong parameter dimension')

    current = np.zeros(param_dim, dtype=float) if default is None else np.asarray(default, dtype=float).reshape(param_dim)
    expanded: list[np.ndarray] = []
    cursor = 0
    for is_valid in np.asarray(accepted_mask, dtype=bool):
        if is_valid and cursor < accepted_arr.shape[0]:
            current = accepted_arr[cursor].copy()
            cursor += 1
        expanded.append(current.copy())
    if len(expanded) != int(full_times.size):
        raise RuntimeError('Expanded vector progression must match the full interval timeline')
    return np.asarray(expanded, dtype=float)


def _expand_window_report_to_full_timeline(
    window_report: dict[str, object] | None,
    *,
    full_times: np.ndarray,
    accepted_mask: np.ndarray,
) -> dict[str, object] | None:
    """Expand rank/metric progressions so they cover valid and invalid intervals."""
    if not isinstance(window_report, dict):
        return window_report
    expanded = dict(window_report)
    expanded['times'] = full_times.tolist()
    expanded['accepted_mask'] = np.asarray(accepted_mask, dtype=bool).tolist()
    expanded['rank_progression'] = _expand_scalar_progression(
        window_report.get('rank_progression', []),
        full_times,
        accepted_mask,
        default=0.0,
    )
    expanded['sigma_min_progression'] = _expand_scalar_progression(
        window_report.get('sigma_min_progression', []),
        full_times,
        accepted_mask,
        default=0.0,
    )
    expanded['lambda_min_progression'] = _expand_scalar_progression(
        window_report.get('lambda_min_progression', []),
        full_times,
        accepted_mask,
        default=0.0,
    )
    return expanded



def _scenario_is_identification_success(scenario_report: dict[str, object], *, param_dim: int) -> bool:
    """Apply the milestone rule for practical PC2 identification success."""
    cumulative = scenario_report.get('cumulative')
    sliding = scenario_report.get('sliding')
    boundedness = scenario_report.get('boundedness')
    if isinstance(boundedness, dict) and not bool(boundedness.get('is_bounded', False)):
        return False
    if not _has_sufficient_valid_windows(scenario_report, param_dim=param_dim):
        return False
    if not bool(scenario_report.get('converged_10pct', False)):
        return False
    if not isinstance(cumulative, dict):
        return False
    if int(cumulative['final_rank']) != int(param_dim) or not bool(cumulative['final_theta_ls_is_unique']):
        return False
    if isinstance(sliding, dict) and (int(sliding['final_rank']) != int(param_dim) or not bool(sliding['final_theta_ls_is_unique'])):
        return False
    return True



def pc2_estimator_validation_report(
    *,
    group: str,
    scenario_set: tuple[str, ...] | list[str] | None = None,
    output_set: str = PC2_OUTPUT_SET,
    dt: float = 0.05,
    sim_duration: float | None = None,
    window_duration: float = 1.5,
    rank_cfg: RankToleranceConfig | None = None,
    terrain_parameters: dict[str, float] | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Validate cumulative least-squares PC2 identification over canonical scenarios.

    This is the practical final layer of the PC2 workflow: after structural and
    excitation checks, the file tests whether the cumulative terrain-parameter
    estimate converges near the known nominal truth on noiseless reduced-model
    data.
    """
    key = _normalize_group(group)
    cfg = _cfg(config)
    terrain = _terrain_parameters(terrain_parameters)
    scenario_names = tuple(scenario_set) if scenario_set is not None else DEFAULT_PC2_SCENARIO_SETS[key]
    theta_true = pc2_true_theta(key)
    theta_init = np.zeros(len(theta_true), dtype=float)
    param_dim = len(theta_true)
    scenarios_report: dict[str, object] = {}

    for name in scenario_names:
        scenario = build_pc2_excitation_scenario(name, duration=sim_duration)
        rollout = rollout_pc2_excitation_scenario(
            scenario,
            dt=dt,
            sim_duration=sim_duration,
            terrain_parameters=terrain,
            config=cfg,
        )
        boundedness_summary = _rollout_boundedness_summary(
            rollout.states,
            rollout.inputs,
            torque_limit=float(rollout.controller_summary['torque_limit']),
        )
        measurement_history = build_caracciolo_pc2_measurement_history(
            rollout.times,
            rollout.states,
            rollout.inputs,
            output_set=output_set,
            parameter_group=key,
        )
        regression_bundle = pc2_window_regression_rows(
            measurement_history,
            rollout.inputs,
            group=key,
            terrain_parameters=terrain,
            config=cfg,
        )
        accepted_theta_progression = _cumulative_least_squares_progression(
            regression_bundle['phi_rows'],
            regression_bundle['y_rows'],
            param_dim=param_dim,
        )
        # Expand accepted-window estimates back to the full interval timeline so
        # convergence plots remain synchronized with the mode-validity history.
        full_times, accepted_mask = _full_timeline_from_validity_history(regression_bundle['row_validity_history'])
        theta_progression = _expand_vector_progression(
            accepted_theta_progression,
            full_times,
            accepted_mask,
            param_dim=param_dim,
            default=theta_init,
        )
        error_progression = theta_progression - theta_true.reshape(1, param_dim) if theta_progression.size else np.zeros((0, param_dim), dtype=float)
        windowed = accumulate_pc2_regressor_windowed(
            regression_bundle['phi_rows'],
            regression_bundle['y_rows'],
            regression_bundle['row_times'],
            group=key,
            window_kind='both',
            window_duration=window_duration,
            rank_cfg=rank_cfg,
        )
        windowed = {
            name: _expand_window_report_to_full_timeline(report, full_times=full_times, accepted_mask=accepted_mask)
            for name, report in windowed.items()
        }
        final_theta = theta_progression[-1] if theta_progression.size else np.zeros(param_dim, dtype=float)
        final_error = final_theta - theta_true
        scenarios_report[scenario.name] = {
            'trajectory_info': {
                'num_samples': int(rollout.times.size),
                'num_regression_rows': int(len(regression_bundle['phi_rows'])),
                'duration': float(rollout.times[-1] - rollout.times[0]) if rollout.times.size else 0.0,
                'dt_nominal': float(np.median(np.diff(rollout.times))) if rollout.times.size > 1 else 0.0,
            },
            'reference_summary': _scenario_summary(rollout.references),
            'boundedness': boundedness_summary,
            'measurement_summary': measurement_history['measurement_summary'],
            'reconstruction_diagnostics': measurement_history['reconstruction_diagnostics'],
            'controller_summary': rollout.controller_summary,
            'row_validity_summary': regression_bundle['row_validity_summary'],
            'theta_true': theta_true.copy(),
            'theta_init': theta_init.copy(),
            'theta_progression': theta_progression,
            'error_progression': error_progression,
            'final_theta': final_theta,
            'final_error': final_error,
            'final_error_norm': float(np.linalg.norm(final_error)),
            'converged_10pct': bool(np.all(np.abs(final_error) <= 0.10 * np.abs(theta_true))),
            'cumulative': windowed.get('cumulative'),
            'sliding': windowed.get('sliding'),
        }

    best_scenario = (
        min(scenarios_report.keys(), key=lambda item: float(scenarios_report[item]['final_error_norm']))
        if scenarios_report
        else None
    )
    identification_success_candidates = [
        name for name, scenario_report in scenarios_report.items() if _scenario_is_identification_success(scenario_report, param_dim=param_dim)
    ]
    return {
        'analysis_scope': 'reduced-model PC2 estimator validation with cumulative least-squares identification',
        'model_name': 'caracciolo',
        'model_variant': 'reduced_torque_level_5state',
        'parameter_group_name': key,
        'parameter_group': list(pc2_parameter_names(key)),
        'output_set': str(output_set).strip().upper(),
        'identification_mode': 'model_based_direct_state_measurement',
        'methodological_position_note': (
            'PC2 is posed on the reduced torque-level Caracciolo model with direct reduced-state measurement R1 and a mode-aware terrain regression. This is not an output-only identification result on the extended 6-state plant.'
        ),
        'validation_regime_note': (
            'Estimator validation is exact-model and noiseless: cumulative least-squares is run on interval-integral rows generated by the same reduced model and terrain law used for rollout.'
        ),
        'robustness_claim': False,
        'scenario_set': list(scenario_names),
        'dt': float(dt),
        'sim_duration_override': None if sim_duration is None else float(sim_duration),
        'window_duration': float(window_duration),
        'rank_tolerance': _rank_cfg_dict(rank_cfg),
        'theta_true': theta_true.copy(),
        'terrain_truth': terrain,
        'known_parameter_assumptions': _known_parameter_assumptions(key),
        'identification_success_candidates': identification_success_candidates,
        'scenarios': scenarios_report,
        'best_final_error_scenario': best_scenario,
    }


# Keep the public surface focused on the PC2-facing orchestration helpers.
__all__ = [
    'PC2AugmentedReducedModel',
    'pc2_augmented_structural_identifiability',
    'pc2_estimator_validation_report',
    'pc2_excitation_report',
    'pc2_excitation_report_from_samples',
    'pc2_local_identifiability',
    'pc2_local_precheck_report',
]
