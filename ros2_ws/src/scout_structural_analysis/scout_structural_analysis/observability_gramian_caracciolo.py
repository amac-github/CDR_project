# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Observability-Gramian diagnostics for the Caracciolo plant.

This module complements the codistribution and linearized observability tests
with Gramian-based diagnostics. The key idea is different:

- codistribution rank asks whether output derivatives generate enough
  independent directions;
- the observability matrix checks the local linearized rank at one point;
- the observability Gramian measures how strongly those directions are excited
  over a finite horizon.

For that reason, this file is especially useful for conditioning, anisotropy
and weak-direction analysis.
"""

from dataclasses import asdict

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.plant import CaraccioloPlant
from scout_structural_analysis.anisotropy_metrics import matrix_metrics
from scout_structural_analysis.caracciolo_operating_points import caracciolo_operating_points, zero_input
from scout_structural_analysis.caracciolo_outputs import (
    caracciolo_output_map,
    caracciolo_output_names,
    caracciolo_supported_output_sets,
)
from scout_structural_analysis.numerical_tools import (
    FiniteDifferenceConfig,
    RankToleranceConfig,
    finite_difference_jacobian_x,
    svd_rank,
)
from scout_structural_analysis.observability_caracciolo import (
    linearized_observability_caracciolo,
    local_observability_codistribution_caracciolo,
)


def _step_cfg_dict(step_cfg: FiniteDifferenceConfig | None) -> dict[str, float]:
    """Serialize finite-difference configuration for report metadata."""
    return asdict(step_cfg or FiniteDifferenceConfig())


def _rank_cfg_dict(rank_cfg: RankToleranceConfig | None) -> dict[str, float]:
    """Serialize rank-tolerance configuration for report metadata."""
    return asdict(rank_cfg or RankToleranceConfig())


def _gramian_metrics(gramian: np.ndarray, *, rank_cfg: RankToleranceConfig | None = None) -> dict[str, object]:
    """Summarize rank and spectrum-related diagnostics of one Gramian matrix."""
    gramian = np.asarray(gramian, dtype=float)
    eigvals = np.linalg.eigvalsh(gramian) if gramian.size else np.zeros(0, dtype=float)
    rank_info = svd_rank(gramian, normalization="none", rank_cfg=rank_cfg)
    return {
        "rank": int(rank_info["rank"]),
        "metrics": matrix_metrics(gramian, normalization="none", rank_cfg=rank_cfg),
        "trace": float(np.trace(gramian)),
        "determinant": float(np.linalg.det(gramian)) if gramian.size else 0.0,
        "lambda_min": float(max(np.min(eigvals), 0.0)) if eigvals.size else 0.0,
        "eigenvalues": eigvals.tolist(),
    }


def _output_jacobian(
    model: CaraccioloPlant,
    state: np.ndarray,
    *,
    output_set: str,
    config: CaraccioloConfig | None = None,
    step_cfg: FiniteDifferenceConfig | None = None,
) -> np.ndarray:
    """Approximate the output Jacobian `C = dh/dx` for one Caracciolo output set."""
    cfg = load_config() if config is None else config
    h_map = caracciolo_output_map(output_set)
    x = np.asarray(state, dtype=float).reshape(-1)

    def wrapped(x_eval: np.ndarray, _u_dummy: np.ndarray) -> np.ndarray:
        del _u_dummy
        return np.asarray(h_map(x_eval, config=cfg), dtype=float)

    return finite_difference_jacobian_x(wrapped, x, np.zeros(1, dtype=float), step_cfg=step_cfg)


def frozen_time_observability_gramian_caracciolo(
    model: CaraccioloPlant,
    state: np.ndarray,
    *,
    output_set: str = "Z",
    horizon: float = 2.0,
    dt: float = 0.05,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Build a frozen-time finite-horizon observability Gramian.

    The plant is linearized at one operating point `(x, u=0)`, then the
    discrete-time approximation

        x_{k+1} = (I + A dt) x_k

    is used to accumulate the finite-horizon Gramian:

        W_o = sum_k Phi_k^T C^T C Phi_k dt

    This is not a nonlinear observability proof; it is a local energetic
    diagnostic around one frozen operating point.
    """
    cfg = load_config() if config is None else config
    x = np.asarray(state, dtype=float).reshape(-1)
    u = zero_input()
    A = finite_difference_jacobian_x(model.derivative, x, u, step_cfg=step_cfg)
    C = _output_jacobian(model, x, output_set=output_set, config=cfg, step_cfg=step_cfg)
    n = A.shape[0]
    steps = max(1, int(np.ceil(float(horizon) / max(float(dt), 1.0e-9))))
    F = np.eye(n, dtype=float) + A * float(dt)
    phi = np.eye(n, dtype=float)
    gramian = np.zeros((n, n), dtype=float)
    for _ in range(steps):
        # Propagate the local sensitivity through the frozen linearized
        # transition map and accumulate the output energy seen through `C`.
        gramian += phi.T @ C.T @ C @ phi * float(dt)
        phi = F @ phi
    metrics = _gramian_metrics(gramian, rank_cfg=rank_cfg)
    return {
        "A": A,
        "C": C,
        "gramian": gramian,
        "horizon": float(horizon),
        "dt": float(dt),
        "steps": int(steps),
        "rank": int(metrics["rank"]),
        "metrics": metrics["metrics"],
        "trace": float(metrics["trace"]),
        "determinant": float(metrics["determinant"]),
        "lambda_min": float(metrics["lambda_min"]),
        "eigenvalues": list(metrics["eigenvalues"]),
    }


def trajectory_observability_gramian_caracciolo(
    model: CaraccioloPlant,
    state_history: np.ndarray,
    time: np.ndarray,
    *,
    output_set: str = "Z",
    control_history: np.ndarray | None = None,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Build a finite-horizon observability Gramian along a sampled trajectory.

    Unlike the frozen-time version, here `(A_k, C_k)` are recomputed at each
    sample of the provided state/control history, so the Gramian reflects the
    time-varying local sensing geometry along the whole trajectory.
    """
    cfg = load_config() if config is None else config
    states = np.asarray(state_history, dtype=float)
    timeline = np.asarray(time, dtype=float).reshape(-1)
    if states.ndim != 2 or states.shape[0] != timeline.shape[0]:
        raise ValueError("state_history must be a 2D array aligned with time")
    controls = np.zeros((states.shape[0], 2), dtype=float)
    if control_history is not None:
        arr = np.asarray(control_history, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        # Only the first two control channels are meaningful for the
        # Caracciolo plant in this structural-analysis context.
        n = min(arr.shape[0], states.shape[0])
        controls[:n, : min(arr.shape[1], 2)] = arr[:n, : min(arr.shape[1], 2)]

    n_state = states.shape[1]
    gramian = np.zeros((n_state, n_state), dtype=float)
    phi = np.eye(n_state, dtype=float)
    A_samples: list[np.ndarray] = []
    C_samples: list[np.ndarray] = []
    for idx in range(states.shape[0]):
        x = states[idx]
        u = controls[idx]
        if idx + 1 < timeline.shape[0]:
            dt = float(max(timeline[idx + 1] - timeline[idx], 1.0e-9))
        elif timeline.shape[0] > 1:
            dt = float(max(timeline[-1] - timeline[-2], 1.0e-9))
        else:
            dt = 0.05
        A = finite_difference_jacobian_x(model.derivative, x, u, step_cfg=step_cfg)
        C = _output_jacobian(model, x, output_set=output_set, config=cfg, step_cfg=step_cfg)
        # Discrete-time accumulation along the time-varying linearization.
        gramian += phi.T @ C.T @ C @ phi * dt
        phi = (np.eye(n_state, dtype=float) + A * dt) @ phi
        A_samples.append(A)
        C_samples.append(C)

    metrics = _gramian_metrics(gramian, rank_cfg=rank_cfg)
    return {
        "gramian": gramian,
        "rank": int(metrics["rank"]),
        "metrics": metrics["metrics"],
        "trace": float(metrics["trace"]),
        "determinant": float(metrics["determinant"]),
        "lambda_min": float(metrics["lambda_min"]),
        "eigenvalues": list(metrics["eigenvalues"]),
        "time_span": float(timeline[-1] - timeline[0]) if timeline.size > 1 else 0.0,
        "num_samples": int(states.shape[0]),
        "A_mean": np.mean(np.stack(A_samples, axis=0), axis=0),
        "C_mean": np.mean(np.stack(C_samples, axis=0), axis=0),
    }


def caracciolo_operating_point_observability_gramian_report(
    *,
    output_sets: tuple[str, ...] = ("Y1", "Y2", "Y3", "Z"),
    horizon: float = 2.0,
    dt: float = 0.05,
    step_cfg: FiniteDifferenceConfig | None = None,
    rank_cfg: RankToleranceConfig | None = None,
    config: CaraccioloConfig | None = None,
) -> dict[str, object]:
    """Compare nonlinear, linearized and Gramian observability across points.

    For each operating point and output set, the report places side by side:

    - codistribution rank;
    - linearized observability rank;
    - frozen-time Gramian rank/conditioning indicators.
    """
    cfg = load_config() if config is None else config
    model = CaraccioloPlant(cfg)
    requested = tuple(str(output).strip().upper() for output in output_sets)
    supported = set(caracciolo_supported_output_sets())
    unsupported = [item for item in requested if item not in supported]
    if unsupported:
        raise KeyError(f"Unsupported Caracciolo output sets for observability Gramian: {unsupported}")

    report: dict[str, object] = {
        "__meta__": {
            "analysis_scope": "Caracciolo operating-point observability Gramian report",
            "model_name": "caracciolo",
            "output_sets": list(requested),
            "horizon": float(horizon),
            "dt": float(dt),
            "finite_difference": _step_cfg_dict(step_cfg),
            "rank_tolerance": _rank_cfg_dict(rank_cfg),
            "note": "The frozen-time Gramian complements the local codistribution and linearized observability matrix at each operating point.",
        }
    }

    for point_name, state in caracciolo_operating_points(config=cfg).items():
        point: dict[str, object] = {"state": np.asarray(state, dtype=float)}
        for output_key in requested:
            # The three views are intentionally kept together because rank alone
            # does not tell how strong or weak the observable directions are.
            nonlinear = local_observability_codistribution_caracciolo(
                model,
                state,
                output_set=output_key,
                max_depth=2,
                include_input_lie=True,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
                config=cfg,
            )
            linearized = linearized_observability_caracciolo(
                model,
                state,
                output_set=output_key,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
                config=cfg,
            )
            gramian = frozen_time_observability_gramian_caracciolo(
                model,
                state,
                output_set=output_key,
                horizon=horizon,
                dt=dt,
                step_cfg=step_cfg,
                rank_cfg=rank_cfg,
                config=cfg,
            )
            point[output_key] = {
                "output_names": list(caracciolo_output_names(output_key)),
                "nonlinear_rank": int(nonlinear["rank"]),
                "linearized_rank": int(linearized["rank"]),
                "gramian_rank": int(gramian["rank"]),
                "nonlinear_metrics": nonlinear["metrics"],
                "linearized_metrics": linearized["metrics"],
                "gramian_metrics": gramian["metrics"],
                "gramian_trace": float(gramian["trace"]),
                "gramian_lambda_min": float(gramian["lambda_min"]),
                "gramian_determinant": float(gramian["determinant"]),
            }
        report[point_name] = point
    return report


# Public surface for the Caracciolo observability-Gramian helpers.
__all__ = [
    "caracciolo_operating_point_observability_gramian_report",
    "frozen_time_observability_gramian_caracciolo",
    "trajectory_observability_gramian_caracciolo",
]
