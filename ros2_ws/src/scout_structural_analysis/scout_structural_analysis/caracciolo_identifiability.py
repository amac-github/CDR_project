# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""PC1 identifiability studies for the reduced torque-level Caracciolo model.

This file groups the milestone-1/PC1 workflow around the parameter pair

    theta_PC1 = [m, J_c]

where:
- ``m`` is the effective vehicle mass used by the reduced dynamics;
- ``J_c`` is the composite yaw/inertial parameter of the reduced model.

The module combines three complementary views:

1. local structural identifiability on an augmented-state model, interpreted as
   an observability problem;
2. local algebraic identifiability of the reduced torque-level regressor;
3. finite-horizon excitation and cumulative least-squares validation along
   canonical simulated scenarios.

The output hypothesis is intentionally frozen on ``R1``: direct measurement of
the reduced-state coordinates needed by the PC1 regression pipeline.
"""

from dataclasses import asdict, dataclass
import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.reduction import TerrainDisturbance, static_feedback_torques_explicit
from scout_structural_analysis.caracciolo_identification_rollout import rollout_pc1_excitation_scenario
from scout_structural_analysis.caracciolo_identification_scenarios import (
    DEFAULT_PC1_SCENARIO_SET,
    build_pc1_excitation_scenario,
)
from scout_structural_analysis.caracciolo_measurement_models import build_caracciolo_pc1_measurement_history
from scout_structural_analysis.caracciolo_pc1_regression import (
    accumulate_pc1_regressor,
    accumulate_pc1_regressor_windowed,
    pc1_least_squares_identification,
    pc1_local_regression_sample,
    pc1_regressor_metrics,
    pc1_true_theta,
    pc1_window_regression_rows,
)
from scout_structural_analysis.numerical_tools import FiniteDifferenceConfig, RankToleranceConfig, svd_rank
from scout_structural_analysis.observability_caracciolo import (
    linearized_observability_from_output_caracciolo,
    local_observability_codistribution_from_output_caracciolo,
)


PC1_OUTPUT_SET = "R1"
# In this milestone PC1 denotes the inertial parameter pair identified on the
# reduced torque-level Caracciolo model.
PC1_PARAMETER_GROUP = ["m", "J_c"]
# Assumptions held fixed while asking whether PC1 is structurally/practically
# identifiable from the reduced model and chosen measurements.
KNOWN_PARAMETER_ASSUMPTIONS = ["r", "t", "d0", "a", "b", "TerrainDisturbance = 0"]


@dataclass(frozen=True)
class _ArrayState:
    """Minimal wrapper mimicking the state interface expected by observability tools."""

    vector: np.ndarray

    def as_vector(self) -> np.ndarray:
        """Return a defensive copy of the stored state vector."""
        return np.asarray(self.vector, dtype=float).copy()


class PC1AugmentedReducedModel:
    """Seven-state augmented model used for structural PC1 identifiability.

    The physical reduced state is

        x_red = [X, Y, theta, eta1, eta2]

    and the two unknown parameters are appended as constant states:

        x_aug = [X, Y, theta, eta1, eta2, m, J_c].

    This lets the structural-analysis machinery treat parameter recovery as an
    observability problem on an autonomous augmented system.
    """

    def __init__(self, config: CaraccioloConfig | None = None) -> None:
        self.config = load_config() if config is None else config
        self.nominal_theta = pc1_true_theta(self.config)

    def state_dimension(self) -> int:
        """Return the augmented-state dimension."""
        return 7

    def input_dimension(self) -> int:
        """Return the torque-input dimension ``[tau_L, tau_R]``."""
        return 2

    def default_state(self) -> _ArrayState:
        """Return a nominal non-singular augmented state for local probes."""
        return _ArrayState(np.array([0.0, 0.0, 0.0, 0.6, 0.0, self.nominal_theta[0], self.nominal_theta[1]], dtype=float))

    def derivative(self, x_aug: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """Evaluate the augmented reduced dynamics under a wheel-torque input.

        The last two states are parameters, so their derivatives are set to
        zero. The first five coordinates follow the reduced Caracciolo dynamics
        rewritten directly in terms of ``m`` and ``J_c``.
        """
        x, mass, jc = _split_augmented_state(x_aug)
        command = np.asarray(tau, dtype=float).reshape(-1)
        if command.shape[0] != 2:
            raise ValueError("PC1 augmented model expects a 2-element torque input")
        theta = float(x[2])
        eta1 = float(x[3])
        eta2 = float(x[4])
        d0 = float(self.config.physical.d0)
        s_tau = float(command[0] + command[1])
        d_tau = float(command[1] - command[0])
        r = float(self.config.physical.wheel_radius)
        t = float(self.config.physical.track_half_width)
        mass_eff = float(max(mass, 1.0e-9))
        jc_eff = float(max(jc, mass_eff + 1.0e-9))
        eta1_dot = s_tau / (r * mass_eff) - (eta2 * eta2) / d0
        denominator = d0 * jc_eff
        eta2_dot = (((t / r) * d_tau) + mass_eff * eta1 * eta2) / max(denominator, 1.0e-9)
        return np.array(
            [
                np.cos(theta) * eta1 - np.sin(theta) * eta2,
                np.sin(theta) * eta1 + np.cos(theta) * eta2,
                -eta2 / d0,
                eta1_dot,
                eta2_dot,
                0.0,
                0.0,
            ],
            dtype=float,
        )



def _cfg(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Load the default Caracciolo configuration when one is not supplied."""
    return load_config() if config is None else config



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
    raise ValueError("Caracciolo PC1 reduced state must have 5 elements (or 6 for extended-state input)")



def _split_augmented_state(x_aug: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Split ``[x_red, m, J_c]`` into reduced state and scalar parameters."""
    arr = np.asarray(x_aug, dtype=float).reshape(-1)
    if arr.shape[0] != 7:
        raise ValueError("Expected augmented PC1 state with 7 elements")
    return arr[:5].copy(), float(arr[5]), float(arr[6])



def _pc1_output_eval(output_set: str):
    """Return the output map used by the PC1 augmented observability test."""
    key = str(output_set).strip().upper()
    if key != PC1_OUTPUT_SET:
        raise NotImplementedError("Caracciolo PC1 is intentionally frozen on output_set='R1' for this milestone")
    return lambda x_aug: np.asarray(x_aug, dtype=float).reshape(-1)[:5]



def _parameter_rank_from_matrix(
    matrix: np.ndarray,
    *,
    state_dim: int = 5,
    normalization: str = "rows",
    rank_cfg: RankToleranceConfig | None = None,
) -> int:
    """Estimate how many rank directions come from parameters beyond state rank.

    The observability matrix of the augmented system mixes sensitivity to the
    physical state and sensitivity to the appended parameters. This helper
    removes the contribution already explained by the first ``state_dim``
    columns and interprets the residual rank as parameter information.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.size == 0:
        return 0
    full_rank = int(svd_rank(arr, normalization=normalization, rank_cfg=rank_cfg)["rank"])
    state_rank = int(svd_rank(arr[:, :state_dim], normalization=normalization, rank_cfg=rank_cfg)["rank"])
    return max(0, full_rank - state_rank)



def _rest_state() -> np.ndarray:
    """Canonical reduced rest state used in the local precheck cases."""
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)



def _straight_state() -> np.ndarray:
    """Canonical straight-motion reduced state used in the local precheck."""
    return np.array([0.0, 0.0, 0.0, 0.8, 0.0], dtype=float)



def _turn_state(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Canonical turning-motion reduced state used in the local precheck."""
    cfg = _cfg(config)
    return np.array([0.0, 0.0, 0.0, 0.8, -cfg.physical.d0 * 0.4], dtype=float)



def _active_straight_torque(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Representative nonzero torque pair for straight-motion excitation."""
    cfg = _cfg(config)
    return static_feedback_torques_explicit(_straight_state(), np.array([0.30, 0.0], dtype=float), disturbance=TerrainDisturbance(), config=cfg)



def _active_turn_torque(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Representative nonzero torque pair for turning-motion excitation."""
    cfg = _cfg(config)
    return static_feedback_torques_explicit(_turn_state(cfg), np.array([0.22, 0.35], dtype=float), disturbance=TerrainDisturbance(), config=cfg)



def pc1_local_identifiability(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
) -> dict[str, object]:
    """Run the local algebraic PC1 identifiability test at one state/input pair.

    This is the pointwise regressor view:
    - build one local reduced-model regression sample ``phi theta = y``;
    - inspect regressor rank and singular values;
    - compute the least-squares estimate and whether it is unique.
    """
    sample = pc1_local_regression_sample(_reduced_state(state), np.asarray(tau, dtype=float).reshape(-1), config=config)
    metrics = pc1_regressor_metrics(sample.phi, rank_cfg=rank_cfg)
    estimate = pc1_least_squares_identification(sample.phi, sample.y)
    return {
        "phi": sample.phi,
        "y": sample.y,
        "eta_dot": sample.eta_dot,
        "rank": int(metrics["rank"]),
        "metrics": metrics,
        "estimate": estimate,
        "estimate_is_unique": bool(metrics["theta_ls_is_unique"]),
        "signals": sample.signals,
    }



def pc1_augmented_structural_identifiability(
    state: np.ndarray,
    tau: np.ndarray,
    *,
    output_set: str = PC1_OUTPUT_SET,
    max_depth: int = 1,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Run structural PC1 identifiability on the augmented reduced model.

    The question is posed as observability of the augmented state

        [X, Y, theta, eta1, eta2, m, J_c]

    under the reduced-state output ``R1``. The report compares:
    - nonlinear local observability codistribution rank;
    - linearized observability rank;
    - effective parameter rank beyond the physical-state subspace.
    """
    cfg = _cfg(config)
    aug_model = PC1AugmentedReducedModel(cfg)
    x_aug = np.concatenate([_reduced_state(state), pc1_true_theta(cfg)], dtype=float)
    output_eval = _pc1_output_eval(output_set)

    nonlinear = local_observability_codistribution_from_output_caracciolo(
        aug_model,
        x_aug,
        output_eval,
        label_prefix=f"{str(output_set).lower()}_pc1",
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

    nonlinear_parameter_rank = _parameter_rank_from_matrix(nonlinear["matrix"], state_dim=5, normalization="rows", rank_cfg=rank_cfg)
    linearized_parameter_rank = _parameter_rank_from_matrix(linearized["matrix"], state_dim=5, normalization="rows", rank_cfg=rank_cfg)
    nonlinear_state_rank = int(svd_rank(nonlinear["matrix"][:, :5], normalization="rows", rank_cfg=rank_cfg)["rank"]) if nonlinear["matrix"].size else 0
    linearized_state_rank = int(svd_rank(linearized["matrix"][:, :5], normalization="rows", rank_cfg=rank_cfg)["rank"]) if linearized["matrix"].size else 0

    return {
        "output_set": str(output_set).strip().upper(),
        "augmented_state": x_aug,
        "nonlinear_rank": int(nonlinear["rank"]),
        "nonlinear_state_rank": nonlinear_state_rank,
        "nonlinear_parameter_rank": nonlinear_parameter_rank,
        "nonlinear_metrics": nonlinear["metrics"],
        "nonlinear_basis_labels": nonlinear["basis_labels"],
        "nonlinear_rank_is_lower_bound": bool(nonlinear["rank_is_lower_bound"]),
        "nonlinear_terminated_by": nonlinear["terminated_by"],
        "linearized_rank": int(linearized["rank"]),
        "linearized_state_rank": linearized_state_rank,
        "linearized_parameter_rank": linearized_parameter_rank,
        "linearized_metrics": linearized["metrics"],
        "linearized_raw_metrics": linearized["raw_metrics"],
        "linearized_rank_method": linearized["rank_method"],
        "linearized_krylov_steps": linearized["krylov_steps"],
    }



def pc1_local_precheck_report(
    *,
    output_set: str = PC1_OUTPUT_SET,
    max_depth: int = 1,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Assemble the milestone PC1 local sanity-check report.

    The report juxtaposes:
    - augmented-state structural identifiability ranks;
    - local torque-level regressor diagnostics;
    - a tiny two-sample active window accumulation.

    It is intentionally a *precheck*: useful to reject obviously bad local
    regimes, but not sufficient to claim full practical identification.
    """
    cfg = _cfg(config)
    rest = _rest_state()
    straight = _straight_state()
    turn = _turn_state(cfg)
    straight_active_tau = _active_straight_torque(cfg)
    turn_active_tau = _active_turn_torque(cfg)

    cases = {
        "rest_passive": (rest, np.zeros(2, dtype=float)),
        "straight_passive": (straight, np.zeros(2, dtype=float)),
        "straight_active": (straight, straight_active_tau),
        "turn_passive": (turn, np.zeros(2, dtype=float)),
        "turn_active": (turn, turn_active_tau),
    }

    report: dict[str, object] = {
        "analysis_scope": "pc1_local_precheck: reduced-model augmented-state structural identifiability plus local torque-level regressor diagnostics",
        "model_name": "caracciolo",
        "model_variant": "reduced_torque_level_5state",
        "parameter_group": PC1_PARAMETER_GROUP,
        "output_set": str(output_set).strip().upper(),
        "max_depth": int(max_depth),
        "finite_difference": _step_cfg_dict(step_cfg),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "known_parameter_assumptions": KNOWN_PARAMETER_ASSUMPTIONS,
        "identification_mode": "model_based_direct_state_measurement",
        "methodological_position": "reduced_torque_level_pc1_local_precheck",
        "local_regressor_note": (
            "The local torque-level regressor diagnostic is a pointwise test on the reduced Caracciolo model. "
            "The final milestone verdict still depends on trajectory excitation and estimator validation."
        ),
        "interpretation_note": (
            "This report is a local sanity check only. A nonzero parameter rank or a locally unique least-squares estimate is not, by itself, the final identification claim."
        ),
        "local_vs_trajectory_note": (
            "Trajectory excitation and validation remain necessary because local observability of the augmented reduced model does not guarantee practical convergence under finite-horizon inputs."
        ),
        "structural_parameter_rank_note": (
            "The augmented-state structural parameter rank is computed with admissible torque directions included through input Lie derivatives. "
            "It should not be confused with zero-input practical excitation strength on a finite trajectory."
        ),
        "observability_alignment_note": (
            "PC1 local precheck is posed on the reduced torque-level model with direct reduced-state output R1. "
            "It is intentionally separate from the full-plant Y3/Z observability milestone."
        ),
    }

    local_samples: dict[str, dict[str, object]] = {}
    for name, (state, tau) in cases.items():
        structural = pc1_augmented_structural_identifiability(
            state,
            tau,
            output_set=output_set,
            max_depth=max_depth,
            step_cfg=step_cfg,
            rank_cfg=rank_cfg,
            config=cfg,
        )
        local = pc1_local_identifiability(state, tau, config=cfg, rank_cfg=rank_cfg)
        report[name] = {
            "state": np.asarray(state, dtype=float),
            "input": np.asarray(tau, dtype=float),
            "structural_nonlinear_rank": structural["nonlinear_rank"],
            "structural_nonlinear_state_rank": structural["nonlinear_state_rank"],
            "structural_nonlinear_parameter_rank": structural["nonlinear_parameter_rank"],
            "structural_nonlinear_metrics": structural["nonlinear_metrics"],
            "structural_nonlinear_basis_labels": structural["nonlinear_basis_labels"],
            "structural_nonlinear_rank_is_lower_bound": structural["nonlinear_rank_is_lower_bound"],
            "structural_nonlinear_terminated_by": structural["nonlinear_terminated_by"],
            "structural_linearized_rank": structural["linearized_rank"],
            "structural_linearized_state_rank": structural["linearized_state_rank"],
            "structural_linearized_parameter_rank": structural["linearized_parameter_rank"],
            "structural_linearized_metrics": structural["linearized_metrics"],
            "structural_linearized_raw_metrics": structural["linearized_raw_metrics"],
            "structural_linearized_rank_method": structural["linearized_rank_method"],
            "regressor_rank": local["rank"],
            "regressor_metrics": local["metrics"],
            "theta_ls": np.asarray(local["estimate"]["theta"], dtype=float),
            "theta_ls_is_unique": bool(local["estimate_is_unique"]),
            "theta_ls_note": (
                "Least-squares estimate is unique for the local torque-level regressor."
                if local["estimate_is_unique"]
                else "Least-squares estimate is not unique because the local torque-level regressor is rank-deficient."
            ),
            "singular_values": np.asarray(local["estimate"]["singular_values"], dtype=float),
            "eta_dot": np.asarray(local["eta_dot"], dtype=float),
        }
        local_samples[name] = local

    active_window = accumulate_pc1_regressor(
        [np.asarray(local_samples["straight_active"]["phi"], dtype=float), np.asarray(local_samples["turn_active"]["phi"], dtype=float)],
        [np.asarray(local_samples["straight_active"]["y"], dtype=float), np.asarray(local_samples["turn_active"]["y"], dtype=float)],
        rank_cfg=rank_cfg,
    )
    report["active_window"] = {
        "analysis_scope": "torque-level PC1 regressor accumulation over an active two-point window",
        "rank": int(active_window["rank"]),
        "regressor_rank": int(active_window["rank"]),
        "metrics": active_window["metrics"],
        "theta_ls": np.asarray(active_window["estimate"]["theta"], dtype=float),
        "theta_ls_is_unique": bool(active_window["estimate_is_unique"]),
        "theta_ls_note": (
            "Least-squares estimate is unique for the accumulated torque-level regressor."
            if active_window["estimate_is_unique"]
            else "Least-squares estimate is not unique because the accumulated torque-level regressor is rank-deficient."
        ),
        "singular_values": np.asarray(active_window["estimate"]["singular_values"], dtype=float),
    }
    return report



def _scenario_summary(references: dict[str, np.ndarray]) -> dict[str, object]:
    """Summarize the commanded torque channels of one excitation scenario."""
    s_tau = np.asarray(references["s_tau"], dtype=float)
    d_tau = np.asarray(references["d_tau"], dtype=float)
    sign_changes = int(np.sum(np.abs(np.diff(np.signbit(d_tau).astype(int))) > 0)) if d_tau.size > 1 else 0
    return {
        "s_tau_min": float(np.min(s_tau)) if s_tau.size else 0.0,
        "s_tau_max": float(np.max(s_tau)) if s_tau.size else 0.0,
        "d_tau_min": float(np.min(d_tau)) if d_tau.size else 0.0,
        "d_tau_max": float(np.max(d_tau)) if d_tau.size else 0.0,
        "tau1_abs_max": float(np.max(np.abs(references["tau1"]))) if references["tau1"].size else 0.0,
        "tau2_abs_max": float(np.max(np.abs(references["tau2"]))) if references["tau2"].size else 0.0,
        "d_tau_sign_changes": sign_changes,
    }



def _rollout_boundedness_summary(
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    torque_limit: float,
) -> dict[str, object]:
    """Check whether a simulated rollout stays inside simple safety envelopes."""
    x = np.asarray(states, dtype=float)
    tau = np.asarray(inputs, dtype=float)
    all_finite = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(tau)))
    eta1_abs_max = float(np.max(np.abs(x[:, 3]))) if x.size else 0.0
    eta2_abs_max = float(np.max(np.abs(x[:, 4]))) if x.size else 0.0
    theta_abs_max = float(np.max(np.abs(x[:, 2]))) if x.size else 0.0
    pose_radius_max = float(np.max(np.linalg.norm(x[:, 0:2], axis=1))) if x.size else 0.0
    torque_abs_max = float(np.max(np.abs(tau))) if tau.size else 0.0

    eta1_bound = 3.0
    eta2_bound = 2.0
    theta_bound = float(8.0 * np.pi)
    torque_bound = float(torque_limit) + 1.0e-9

    return {
        "all_finite": all_finite,
        "eta1_abs_max": eta1_abs_max,
        "eta2_abs_max": eta2_abs_max,
        "theta_abs_max": theta_abs_max,
        "pose_radius_max": pose_radius_max,
        "torque_abs_max": torque_abs_max,
        "eta1_bound": eta1_bound,
        "eta2_bound": eta2_bound,
        "theta_bound": theta_bound,
        "torque_bound": torque_bound,
        "is_bounded": bool(
            all_finite
            and eta1_abs_max <= eta1_bound
            and eta2_abs_max <= eta2_bound
            and theta_abs_max <= theta_bound
            and torque_abs_max <= torque_bound
        ),
    }



def pc1_excitation_report_from_samples(
    times: np.ndarray,
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    scenario_name: str,
    references: dict[str, np.ndarray] | None = None,
    output_set: str = PC1_OUTPUT_SET,
    window_kind: str = "both",
    window_duration: float | None = 2.0,
    rank_cfg: RankToleranceConfig | None = None,
    boundedness_summary: dict[str, object] | None = None,
    controller_summary: dict[str, object] | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Build a PC1 excitation report from already simulated sample histories.

    This is the finite-horizon regressor view: measurement histories and torque
    inputs are converted into interval-integral regression rows, then evaluated
    cumulatively and/or through a sliding window.
    """
    cfg = _cfg(config)
    sample_times = np.asarray(times, dtype=float).reshape(-1)
    state_history = np.asarray(states, dtype=float)
    torque_history = np.asarray(inputs, dtype=float)
    measurement_history = build_caracciolo_pc1_measurement_history(sample_times, state_history, torque_history, output_set=output_set)
    regression_bundle = pc1_window_regression_rows(measurement_history, torque_history, config=cfg)
    windowed = accumulate_pc1_regressor_windowed(
        regression_bundle["phi_rows"],
        regression_bundle["y_rows"],
        regression_bundle["row_times"],
        window_kind=window_kind,
        window_duration=window_duration,
        rank_cfg=rank_cfg,
    )
    report: dict[str, object] = {
        "analysis_scope": "pc1_excitation_from_reduced_torque_level_samples_with_interval_integral_regression",
        "model_name": "caracciolo",
        "model_variant": "reduced_torque_level_5state",
        "scenario_name": str(scenario_name),
        "parameter_group": PC1_PARAMETER_GROUP,
        "output_set": str(output_set).strip().upper(),
        "identification_mode": "model_based_direct_state_measurement",
        "regressor_note": (
            "The PC1 regression is built on the reduced torque-level Caracciolo model using interval-integral rows. "
            "It depends on wheel torques and measured reduced-state increments, not on raw numerical differentiation of eta1 or eta2."
        ),
        "known_parameter_assumptions": KNOWN_PARAMETER_ASSUMPTIONS,
        "internal_signal_dependencies": [],
        "trajectory_info": {
            "num_samples": int(sample_times.size),
            "num_regression_rows": int(len(regression_bundle["phi_rows"])),
            "duration": float(sample_times[-1] - sample_times[0]) if sample_times.size else 0.0,
            "dt_nominal": float(np.median(np.diff(sample_times))) if sample_times.size > 1 else 0.0,
        },
        "measurement_summary": measurement_history["measurement_summary"],
        "reconstruction_diagnostics": measurement_history["reconstruction_diagnostics"],
        "window_kind": str(window_kind),
        "window_duration": None if window_duration is None else float(window_duration),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "methodological_position_note": (
            "This report evaluates excitation quality for PC1 on the reduced torque-level Caracciolo model, with direct reduced-state measurement R1 and parameter-blind torque inputs."
        ),
        "observability_alignment_note": (
            "The excitation screen assumes direct reduced-state sensing R1, so it is not an output-only observability result on the extended 6-state plant."
        ),
        "simulation_regime_note": (
            "These samples are generated on the nominal reduced model without injected measurement noise. "
            "They are valid for structural excitation screening, not for robustness claims."
        ),
    }
    if references is not None:
        report["reference_summary"] = _scenario_summary(references)
    if boundedness_summary is not None:
        report["boundedness"] = boundedness_summary
    if controller_summary is not None:
        report["controller_summary"] = controller_summary
    if "cumulative" in windowed:
        report["cumulative"] = windowed["cumulative"]
    if "sliding" in windowed:
        report["sliding"] = windowed["sliding"]
    return report



def _window_is_exciting(window_report: dict[str, object]) -> bool:
    """Apply the milestone heuristic deciding whether one window is informative."""
    metrics = window_report["final_metrics"]
    tol = float(metrics["rank_tolerance"])
    return bool(
        int(window_report["final_rank"]) == 2
        and bool(window_report["final_theta_ls_is_unique"])
        and float(metrics["sigma_min"]) > 10.0 * tol
        and float(metrics["lambda_min"]) > 100.0 * (tol**2)
    )



def _scenario_is_excitation_candidate(scenario_report: dict[str, object]) -> bool:
    """Return whether a scenario is bounded and exciting under the chosen rules."""
    cumulative = scenario_report.get("cumulative")
    sliding = scenario_report.get("sliding")
    boundedness = scenario_report.get("boundedness")
    if isinstance(boundedness, dict) and not bool(boundedness.get("is_bounded", False)):
        return False
    if not isinstance(cumulative, dict) or not _window_is_exciting(cumulative):
        return False
    if isinstance(sliding, dict) and not _window_is_exciting(sliding):
        return False
    return True



def pc1_excitation_report(
    *,
    scenario_set: tuple[str, ...] | list[str] | None = None,
    output_set: str = PC1_OUTPUT_SET,
    dt: float = 0.05,
    sim_duration: float | None = None,
    window_kind: str = "both",
    window_duration: float = 2.0,
    max_depth: int = 1,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Run the full PC1 excitation screening over a scenario family.

    Each scenario is rolled out on the nominal reduced model, converted to
    interval-integral regression rows, screened for boundedness, and scored by
    cumulative/sliding excitation metrics.
    """
    cfg = _cfg(config)
    scenario_names = tuple(scenario_set) if scenario_set is not None else DEFAULT_PC1_SCENARIO_SET
    local_precheck = pc1_local_precheck_report(
        output_set=output_set,
        max_depth=max_depth,
        step_cfg=step_cfg,
        rank_cfg=rank_cfg,
        config=cfg,
    )

    scenarios_report: dict[str, object] = {}
    excitation_candidates: list[str] = []
    command_mode = None
    for name in scenario_names:
        scenario = build_pc1_excitation_scenario(name, duration=sim_duration)
        rollout = rollout_pc1_excitation_scenario(scenario, dt=dt, sim_duration=sim_duration, config=cfg)
        boundedness_summary = _rollout_boundedness_summary(
            rollout.states,
            rollout.inputs,
            torque_limit=float(rollout.controller_summary["torque_limit"]),
        )
        scenario_report = pc1_excitation_report_from_samples(
            rollout.times,
            rollout.states,
            rollout.inputs,
            scenario_name=scenario.name,
            references=rollout.references,
            output_set=output_set,
            window_kind=window_kind,
            window_duration=window_duration,
            rank_cfg=rank_cfg,
            boundedness_summary=boundedness_summary,
            controller_summary=rollout.controller_summary,
            config=cfg,
        )
        scenarios_report[scenario.name] = scenario_report
        command_mode = rollout.controller_summary.get("command_mode", command_mode)
        if _scenario_is_excitation_candidate(scenario_report):
            excitation_candidates.append(scenario.name)

    best_sigma = -np.inf
    best_sigma_scenario = None
    best_lambda = -np.inf
    best_lambda_scenario = None
    for name, scenario_report in scenarios_report.items():
        cumulative = scenario_report.get("cumulative")
        if not isinstance(cumulative, dict):
            continue
        sigma = float(cumulative["final_metrics"]["sigma_min"])
        lam = float(cumulative["final_metrics"]["lambda_min"])
        if sigma > best_sigma:
            best_sigma = sigma
            best_sigma_scenario = name
        if lam > best_lambda:
            best_lambda = lam
            best_lambda_scenario = name

    return {
        "analysis_scope": "reduced-model PC1 excitation study with torque-level parameter-blind inputs and interval-integral regressors",
        "model_name": "caracciolo",
        "model_variant": "reduced_torque_level_5state",
        "parameter_group": PC1_PARAMETER_GROUP,
        "output_set": str(output_set).strip().upper(),
        "identification_mode": "model_based_direct_state_measurement",
        "methodological_position_note": (
            "Final identification success is claimed only when boundedness, excitation quality and reduced-parameter convergence are simultaneously satisfied on the reduced torque-level Caracciolo model."
        ),
        "scenario_set": list(scenario_names),
        "dt": float(dt),
        "sim_duration_override": None if sim_duration is None else float(sim_duration),
        "window_kind": str(window_kind),
        "window_duration": float(window_duration),
        "max_depth": int(max_depth),
        "finite_difference": _step_cfg_dict(step_cfg),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "excitation_command_mode": command_mode,
        "excitation_interpretation_note": (
            "These candidates certify excitation quality only. They do not certify reduced-parameter estimate quality by themselves; that verdict belongs to estimator validation."
        ),
        "local_precheck": local_precheck,
        "scenarios": scenarios_report,
        "excitation_candidates": excitation_candidates,
        "best_sigma_min_scenario": best_sigma_scenario,
        "best_lambda_min_scenario": best_lambda_scenario,
        "known_parameter_assumptions": KNOWN_PARAMETER_ASSUMPTIONS,
    }



def _cumulative_least_squares_progression(
    phi_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
) -> np.ndarray:
    """Track how the PC1 least-squares estimate evolves as rows accumulate."""
    progression: list[np.ndarray] = []
    theta = np.zeros(2, dtype=float)
    for stop in range(1, len(phi_rows) + 1):
        phi = np.vstack([np.asarray(item, dtype=float) for item in phi_rows[:stop]])
        y = np.concatenate([np.asarray(item, dtype=float).reshape(-1) for item in y_rows[:stop]])
        estimate = pc1_least_squares_identification(phi, y)
        theta = np.maximum(np.asarray(estimate["theta"], dtype=float), 0.0)
        progression.append(theta.copy())
    return np.asarray(progression, dtype=float)



def _scenario_is_identification_success(scenario_report: dict[str, object]) -> bool:
    """Apply the milestone rule for practical PC1 identification success."""
    cumulative = scenario_report.get("cumulative")
    sliding = scenario_report.get("sliding")
    boundedness = scenario_report.get("boundedness")
    if isinstance(boundedness, dict) and not bool(boundedness.get("is_bounded", False)):
        return False
    if not bool(scenario_report.get("converged_10pct", False)):
        return False
    if not isinstance(cumulative, dict):
        return False
    if int(cumulative["final_rank"]) != 2 or not bool(cumulative["final_theta_ls_is_unique"]):
        return False
    if isinstance(sliding, dict) and (int(sliding["final_rank"]) != 2 or not bool(sliding["final_theta_ls_is_unique"])):
        return False
    return True



def pc1_estimator_validation_report(
    *,
    scenario_set: tuple[str, ...] | list[str] | None = None,
    output_set: str = PC1_OUTPUT_SET,
    dt: float = 0.05,
    sim_duration: float | None = None,
    window_duration: float = 2.0,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Validate cumulative least-squares identification over canonical scenarios.

    This is the final practical layer of the PC1 workflow: after structural and
    excitation checks, the file tests whether the cumulative estimate converges
    close to the known nominal parameter vector on noiseless reduced-model data.
    """
    cfg = _cfg(config)
    scenario_names = tuple(scenario_set) if scenario_set is not None else DEFAULT_PC1_SCENARIO_SET
    theta_true = pc1_true_theta(cfg)
    theta_init = np.zeros(2, dtype=float)
    scenarios_report: dict[str, object] = {}

    for name in scenario_names:
        scenario = build_pc1_excitation_scenario(name, duration=sim_duration)
        rollout = rollout_pc1_excitation_scenario(scenario, dt=dt, sim_duration=sim_duration, config=cfg)
        boundedness_summary = _rollout_boundedness_summary(
            rollout.states,
            rollout.inputs,
            torque_limit=float(rollout.controller_summary["torque_limit"]),
        )
        measurement_history = build_caracciolo_pc1_measurement_history(rollout.times, rollout.states, rollout.inputs, output_set=output_set)
        regression_bundle = pc1_window_regression_rows(measurement_history, rollout.inputs, config=cfg)
        theta_progression = _cumulative_least_squares_progression(regression_bundle["phi_rows"], regression_bundle["y_rows"])
        error_progression = theta_progression - theta_true.reshape(1, 2)
        windowed = accumulate_pc1_regressor_windowed(
            regression_bundle["phi_rows"],
            regression_bundle["y_rows"],
            regression_bundle["row_times"],
            window_kind="both",
            window_duration=window_duration,
            rank_cfg=rank_cfg,
        )
        final_theta = theta_progression[-1] if theta_progression.size else np.zeros(2, dtype=float)
        final_error = final_theta - theta_true
        scenarios_report[scenario.name] = {
            "trajectory_info": {
                "num_samples": int(rollout.times.size),
                "num_regression_rows": int(len(regression_bundle["phi_rows"])),
                "duration": float(rollout.times[-1] - rollout.times[0]) if rollout.times.size else 0.0,
                "dt_nominal": float(np.median(np.diff(rollout.times))) if rollout.times.size > 1 else 0.0,
            },
            "reference_summary": _scenario_summary(rollout.references),
            "boundedness": boundedness_summary,
            "measurement_summary": measurement_history["measurement_summary"],
            "reconstruction_diagnostics": measurement_history["reconstruction_diagnostics"],
            "controller_summary": rollout.controller_summary,
            "theta_true": theta_true.copy(),
            "theta_init": theta_init.copy(),
            "theta_progression": theta_progression,
            "error_progression": error_progression,
            "final_theta": final_theta,
            "final_error": final_error,
            "final_error_norm": float(np.linalg.norm(final_error)),
            "converged_10pct": bool(
                abs(final_error[0]) <= 0.10 * abs(theta_true[0])
                and abs(final_error[1]) <= 0.10 * abs(theta_true[1])
            ),
            "cumulative": windowed.get("cumulative"),
            "sliding": windowed.get("sliding"),
        }

    best_scenario = (
        min(scenarios_report.keys(), key=lambda key: float(scenarios_report[key]["final_error_norm"]))
        if scenarios_report
        else None
    )
    identification_success_candidates = [
        name for name, scenario_report in scenarios_report.items() if _scenario_is_identification_success(scenario_report)
    ]
    return {
        "analysis_scope": "reduced-model PC1 estimator validation with cumulative least-squares identification",
        "model_name": "caracciolo",
        "model_variant": "reduced_torque_level_5state",
        "parameter_group": PC1_PARAMETER_GROUP,
        "output_set": str(output_set).strip().upper(),
        "identification_mode": "model_based_direct_state_measurement",
        "methodological_position_note": (
            "PC1 is posed on the reduced torque-level Caracciolo model with direct reduced-state measurement R1; this is not an output-only identification result on the extended 6-state plant."
        ),
        "validation_regime_note": (
            "Estimator validation is exact-model and noiseless: cumulative least-squares is run on interval-integral rows generated by the same reduced model used for rollout."
        ),
        "robustness_claim": False,
        "scenario_set": list(scenario_names),
        "dt": float(dt),
        "sim_duration_override": None if sim_duration is None else float(sim_duration),
        "window_duration": float(window_duration),
        "rank_tolerance": _rank_cfg_dict(rank_cfg),
        "theta_true": theta_true.copy(),
        "known_parameter_assumptions": KNOWN_PARAMETER_ASSUMPTIONS,
        "identification_success_candidates": identification_success_candidates,
        "scenarios": scenarios_report,
        "best_final_error_scenario": best_scenario,
    }


# Keep the public surface focused on the PC1-facing orchestration helpers.
__all__ = [
    "PC1AugmentedReducedModel",
    "pc1_augmented_structural_identifiability",
    "pc1_estimator_validation_report",
    "pc1_excitation_report",
    "pc1_excitation_report_from_samples",
    "pc1_local_identifiability",
    "pc1_local_precheck_report",
]
