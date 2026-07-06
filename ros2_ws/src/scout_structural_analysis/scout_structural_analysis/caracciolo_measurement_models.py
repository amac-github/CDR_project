# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Measurement-history builders for Caracciolo identification studies.

The identification reports work on sampled histories of:
- reduced state outputs;
- wheel-torque inputs;
- metadata describing what is assumed to be directly measured.

In the current milestone the sensing hypothesis is intentionally simple:

    R1 = [X, Y, theta, eta1, eta2]

is treated as directly available. This file packages that assumption into a
uniform dictionary format consumed by the PC1 and PC2 regression builders.
"""

from typing import Any

import numpy as np


# Reduced-output sets currently recognized by the identification pipeline.
OUTPUT_NAMES: dict[str, tuple[str, ...]] = {
    'R1': ('X', 'Y', 'theta', 'eta1', 'eta2'),
    'R2': ('X', 'Y', 'theta'),
}



def _normalize_output_set(output_set: str) -> str:
    """Normalize and validate the requested reduced-output set name."""
    key = str(output_set).strip().upper()
    if key not in OUTPUT_NAMES:
        raise KeyError(f'Unsupported Caracciolo output set: {output_set}')
    return key



def caracciolo_pc1_output_names(output_set: str) -> tuple[str, ...]:
    """Return the output-channel names associated with one PC1 output set."""
    return OUTPUT_NAMES[_normalize_output_set(output_set)]



def caracciolo_pc2_output_names(output_set: str) -> tuple[str, ...]:
    """Return the output-channel names associated with one PC2 output set."""
    return OUTPUT_NAMES[_normalize_output_set(output_set)]



def extract_reduced_output_history(output_set: str, states: np.ndarray) -> np.ndarray:
    """Extract the measured reduced output history from full reduced-state logs.

    In the current milestone:
    - ``R1`` returns the full 5-state reduced history;
    - ``R2`` returns pose only.
    """
    key = _normalize_output_set(output_set)
    x = np.asarray(states, dtype=float)
    if x.ndim != 2 or x.shape[1] != 5:
        raise ValueError('states must have shape (N, 5)')
    if key == 'R1':
        return x.copy()
    if key == 'R2':
        return x[:, 0:3].copy()
    raise KeyError(f'Unsupported Caracciolo output set: {output_set}')



def _build_measurement_history(
    times: np.ndarray,
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    output_set: str,
    parameter_group_name: str,
    parameter_names: list[str],
    regression_form: str,
    additional_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the common measurement-history structure used by PC1 and PC2.

    The returned dictionary intentionally separates:
    - raw sampled outputs and inputs;
    - semantic metadata describing the sensing assumption;
    - reconstruction diagnostics, which are trivial in this milestone because
      ``R1`` is assumed to be measured directly.
    """
    key = _normalize_output_set(output_set)
    t = np.asarray(times, dtype=float).reshape(-1)
    x = np.asarray(states, dtype=float)
    tau = np.asarray(inputs, dtype=float)
    if x.ndim != 2 or x.shape[1] != 5:
        raise ValueError('states must have shape (N, 5)')
    if tau.ndim != 2 or tau.shape[1] != 2:
        raise ValueError('inputs must have shape (N, 2)')
    if x.shape[0] != t.size or tau.shape[0] != t.size:
        raise ValueError('times, states and inputs must have the same number of samples')

    # Identification reports in this milestone are frozen on direct reduced-state
    # sensing. Pose-only output sets are kept in the naming layer for future
    # extensions, but are not admitted yet by the regression pipeline.
    if key != 'R1':
        raise NotImplementedError(
            "Caracciolo identification milestones are intentionally frozen on output_set='R1'; pose-only output sets are a later extension."
        )

    outputs = extract_reduced_output_history(key, x)
    pose = outputs[:, 0:3]
    pseudovelocity = outputs[:, 3:5]
    # The summary block is designed for report readability: it records what was
    # measured directly, what would need reconstruction in a more realistic
    # sensing regime, and which regression family consumes these signals.
    summary = {
        'output_set': key,
        'output_names': list(OUTPUT_NAMES[key]),
        'direct_channels': ['pose', 'pseudovelocity'],
        'reconstructed_channels': [],
        'pseudovelocity_source': 'measured',
        'input_channel': 'wheel_torque',
        'regression_form': regression_form,
        'parameter_group_name': str(parameter_group_name),
        'parameter_group': list(parameter_names),
        'mode_filtering_required': bool(parameter_group_name.startswith('PC2')),
        'sensing_regime': 'direct_reduced_state',
        'observability_alignment_note': (
            "This identification milestone assumes direct reduced-state sensing R1=[X,Y,theta,eta1,eta2]. "
            "It is not the same sensing problem as the full-plant Y3/Z observability milestone."
        ),
    }
    if additional_summary:
        summary.update(additional_summary)
    # Under the exact-measurement assumption there is no reconstruction error,
    # but the diagnostic block keeps the same shape expected by downstream reports.
    diagnostics = {
        'pseudovelocity_rms_error': 0.0,
        'pose_rms_error': 0.0,
        'reconstruction_required': False,
        'exact_measurement_assumption': True,
    }
    return {
        'times': t,
        'outputs': outputs,
        'pose': pose,
        'pseudovelocity': pseudovelocity,
        'inputs': tau,
        'measurement_summary': summary,
        'reconstruction_diagnostics': diagnostics,
    }



def build_caracciolo_pc1_measurement_history(
    times: np.ndarray,
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    output_set: str = 'R1',
) -> dict[str, Any]:
    """Build the measurement-history package used by PC1 identification."""
    return _build_measurement_history(
        times,
        states,
        inputs,
        output_set=output_set,
        parameter_group_name='PC1',
        parameter_names=['m', 'J_c'],
        regression_form='interval_integral',
    )



def build_caracciolo_pc2_measurement_history(
    times: np.ndarray,
    states: np.ndarray,
    inputs: np.ndarray,
    *,
    output_set: str = 'R1',
    parameter_group: str = 'PC2',
) -> dict[str, Any]:
    """Build the measurement-history package used by PC2 identification.

    Compared with PC1, the summary records that downstream regression will also
    apply terrain-mode validity filtering before accepting interval rows.
    """
    key = str(parameter_group).strip().upper()
    if key == 'PC2A':
        parameter_names = ['f_r']
    elif key == 'PC2B':
        parameter_names = ['mu']
    elif key == 'PC2':
        parameter_names = ['f_r', 'mu']
    else:
        raise ValueError(f'Unsupported Caracciolo PC2 parameter group: {parameter_group}')

    return _build_measurement_history(
        times,
        states,
        inputs,
        output_set=output_set,
        parameter_group_name=key,
        parameter_names=parameter_names,
        regression_form='interval_integral_mode_aware',
        additional_summary={
            'terrain_mode_fields': ['eta1', 'eta2', 'contact_signs'],
            'validity_filter_summary': 'windows are filtered by straight/turning contact-sign consistency before regression rows are accepted',
        },
    )


# Keep the public surface focused on the milestone measurement-history helpers.
__all__ = [
    'build_caracciolo_pc1_measurement_history',
    'build_caracciolo_pc2_measurement_history',
    'caracciolo_pc1_output_names',
    'caracciolo_pc2_output_names',
    'extract_reduced_output_history',
]
