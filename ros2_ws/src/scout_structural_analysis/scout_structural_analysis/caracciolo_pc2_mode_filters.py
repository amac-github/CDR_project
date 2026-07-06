# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Mode-aware validity filters for PC2 terrain-regression windows.

PC2 terrain identification is not meaningful on every short time interval. Some
intervals are weakly informative or mix sign patterns that do not separate the
terrain effects cleanly. This file extracts simple kinematic/contact features
from consecutive reduced states and decides whether an interval should be kept
for:

- ``PC2A``: rolling-resistance identification;
- ``PC2B``: friction-related identification;
- ``PC2``: joint terrain-parameter identification.
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.reduction import wheel_contact_velocities


@dataclass(frozen=True)
class PC2ModeThresholds:
    """Numerical thresholds defining when a window is informative enough."""

    eta1_abs_min: float = 0.20
    eta2_turn_abs_min: float = 0.005
    contact_velocity_abs_min: float = 1.0e-3


def _cfg(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Load the default Caracciolo configuration when absent."""
    return load_config() if config is None else config


def _thresholds(thresholds: PC2ModeThresholds | None) -> PC2ModeThresholds:
    """Return explicit thresholds, falling back to defaults when needed."""
    return thresholds if thresholds is not None else PC2ModeThresholds()


def _state(state: np.ndarray) -> np.ndarray:
    """Validate and normalize a reduced Caracciolo state."""
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] != 5:
        raise ValueError('Caracciolo PC2 reduced state must have 5 elements')
    return arr


def _contact_sign(value: float, *, abs_min: float) -> int:
    """Quantize a contact velocity into ``{-1, 0, +1}`` with a dead zone."""
    return 0 if abs(float(value)) < abs_min else int(np.sign(float(value)))


def pc2_window_features(
    state0: np.ndarray,
    state1: np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    thresholds: PC2ModeThresholds | None = None,
) -> dict[str, Any]:
    """Extract sign-pattern and motion features from one short state interval.

    The returned features are intentionally simple and interpretable:
    - longitudinal contact signs on the left/right front wheels;
    - lateral contact signs on representative front/rear wheels;
    - average magnitudes of ``eta1`` and ``eta2``;
    - Boolean summaries describing straight-like or turning-like motion.
    """
    cfg = _cfg(config)
    thr = _thresholds(thresholds)
    s0 = _state(state0)
    s1 = _state(state1)

    x_i0, y_i0 = wheel_contact_velocities(s0, cfg)
    x_i1, y_i1 = wheel_contact_velocities(s1, cfg)

    sx1_0 = _contact_sign(x_i0[0], abs_min=thr.contact_velocity_abs_min)
    sx2_0 = _contact_sign(x_i0[1], abs_min=thr.contact_velocity_abs_min)
    sy1_0 = _contact_sign(y_i0[0], abs_min=thr.contact_velocity_abs_min)
    sy3_0 = _contact_sign(y_i0[2], abs_min=thr.contact_velocity_abs_min)

    sx1_1 = _contact_sign(x_i1[0], abs_min=thr.contact_velocity_abs_min)
    sx2_1 = _contact_sign(x_i1[1], abs_min=thr.contact_velocity_abs_min)
    sy1_1 = _contact_sign(y_i1[0], abs_min=thr.contact_velocity_abs_min)
    sy3_1 = _contact_sign(y_i1[2], abs_min=thr.contact_velocity_abs_min)

    # Rolling-resistance excitation is linked to coherent longitudinal motion on
    # both sides of the vehicle.
    same_longitudinal = (
        sx1_0 != 0 and sx2_0 != 0 and sx1_1 != 0 and sx2_1 != 0 and sx1_0 == sx2_0 and sx1_1 == sx2_1
    )
    stable_longitudinal = sx1_0 == sx1_1 and sx2_0 == sx2_1 and sx1_0 != 0 and sx2_0 != 0
    # Friction-sensitive turning excitation is linked to opposite lateral signs
    # on representative wheels and to persistence of that pattern across the interval.
    opposite_lateral = (
        sy1_0 != 0 and sy3_0 != 0 and sy1_1 != 0 and sy3_1 != 0 and sy1_0 == -sy3_0 and sy1_1 == -sy3_1
    )
    stable_lateral = sy1_0 == sy1_1 and sy3_0 == sy3_1 and sy1_0 != 0 and sy3_0 != 0

    eta1_abs_avg = 0.5 * (abs(float(s0[3])) + abs(float(s1[3])))
    eta2_abs_avg = 0.5 * (abs(float(s0[4])) + abs(float(s1[4])))

    return {
        'state0': s0,
        'state1': s1,
        'eta1_abs_avg': float(eta1_abs_avg),
        'eta2_abs_avg': float(eta2_abs_avg),
        'thresholds': asdict(thr),
        'sx1': [int(sx1_0), int(sx1_1)],
        'sx2': [int(sx2_0), int(sx2_1)],
        'sy1': [int(sy1_0), int(sy1_1)],
        'sy3': [int(sy3_0), int(sy3_1)],
        'same_longitudinal_sign': bool(same_longitudinal),
        'stable_longitudinal_sign': bool(stable_longitudinal),
        'opposite_lateral_sign': bool(opposite_lateral),
        'stable_lateral_sign': bool(stable_lateral),
        'straight_like': bool(eta2_abs_avg <= thr.eta2_turn_abs_min),
        'turning_like': bool(eta2_abs_avg >= thr.eta2_turn_abs_min),
    }


def _normalize_group(group: str) -> str:
    """Normalize and validate the requested PC2 subgroup name."""
    key = str(group).strip().upper()
    if key not in {'PC2A', 'PC2B', 'PC2'}:
        raise ValueError(f'Unsupported Caracciolo PC2 parameter group: {group}')
    return key


def pc2a_valid_window(features: dict[str, Any], *, thresholds: PC2ModeThresholds | None = None) -> bool:
    """Return whether a window is informative for ``PC2A`` (rolling resistance).

    The heuristic asks for:
    - enough forward motion magnitude;
    - coherent and stable longitudinal contact signs;
    - straight-like motion, so turning-dependent terrain effects stay weak.
    """
    thr = _thresholds(thresholds)
    return bool(
        float(features['eta1_abs_avg']) >= thr.eta1_abs_min
        and bool(features['same_longitudinal_sign'])
        and bool(features['stable_longitudinal_sign'])
        and bool(features['straight_like'])
    )


def pc2b_valid_window(features: dict[str, Any], *, thresholds: PC2ModeThresholds | None = None) -> bool:
    """Return whether a window is informative for ``PC2B`` (friction channel).

    The heuristic asks for:
    - enough forward motion magnitude;
    - opposite and stable lateral contact signs;
    - turning-like motion, so the lateral/friction contribution is expressed.
    """
    thr = _thresholds(thresholds)
    return bool(
        float(features['eta1_abs_avg']) >= thr.eta1_abs_min
        and bool(features['opposite_lateral_sign'])
        and bool(features['stable_lateral_sign'])
        and bool(features['turning_like'])
    )


def pc2_joint_valid_window(features: dict[str, Any], *, thresholds: PC2ModeThresholds | None = None) -> bool:
    """Return whether a window is informative for the joint ``PC2`` problem.

    The joint case is stricter because one interval must be informative enough
    to separate both rolling-resistance and friction effects simultaneously.
    """
    thr = _thresholds(thresholds)
    return bool(
        float(features['eta1_abs_avg']) >= thr.eta1_abs_min
        and bool(features['same_longitudinal_sign'])
        and bool(features['stable_longitudinal_sign'])
        and bool(features['opposite_lateral_sign'])
        and bool(features['stable_lateral_sign'])
        and bool(features['turning_like'])
    )


def pc2_valid_window(
    group: str,
    features: dict[str, Any],
    *,
    thresholds: PC2ModeThresholds | None = None,
) -> bool:
    """Dispatch the window-validity test to the selected PC2 subgroup."""
    key = _normalize_group(group)
    if key == 'PC2A':
        return pc2a_valid_window(features, thresholds=thresholds)
    if key == 'PC2B':
        return pc2b_valid_window(features, thresholds=thresholds)
    return pc2_joint_valid_window(features, thresholds=thresholds)


def pc2_window_validity_summary(
    feature_history: list[dict[str, Any]],
    group: str,
    *,
    thresholds: PC2ModeThresholds | None = None,
) -> dict[str, Any]:
    """Summarize how many intervals pass the PC2 mode-aware validity filter."""
    key = _normalize_group(group)
    total = int(len(feature_history))
    accepted = int(sum(1 for item in feature_history if pc2_valid_window(key, item, thresholds=thresholds)))
    rejected = total - accepted
    return {
        'parameter_group_name': key,
        'total_intervals': total,
        'accepted_intervals': accepted,
        'rejected_intervals': rejected,
        'accepted_fraction': float(accepted / total) if total > 0 else 0.0,
        'thresholds': asdict(_thresholds(thresholds)),
    }


# Keep the public surface focused on the PC2 mode-filtering helpers.
__all__ = [
    'PC2ModeThresholds',
    'pc2_window_features',
    'pc2a_valid_window',
    'pc2b_valid_window',
    'pc2_joint_valid_window',
    'pc2_valid_window',
    'pc2_window_validity_summary',
]
