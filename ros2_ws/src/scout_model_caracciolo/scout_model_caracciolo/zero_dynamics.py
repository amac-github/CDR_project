# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Zero-dynamics interpretation helpers for the Caracciolo look-ahead output.

This module does not integrate an internal dynamics model directly. Instead it
packages the structural information needed to answer a conceptual question:

    what happens to the Caracciolo FL picture on the formal zero-output
    manifold of the look-ahead coordinates?

The key point explored here is that, although the model can be input-state
linearizable away from singular points, the formal zero-output manifold itself
forces `eta1 = 0`, which is exactly where the decoupling map becomes singular.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.relative_degree import (
    LOOKAHEAD_CHAIN_LABELS,
    lookahead_chain_coordinates,
    lookahead_normal_form_report,
    lookahead_relative_degree_report,
)
from scout_model_caracciolo.state import CaraccioloState
from scout_model_caracciolo.validity import evaluate_validity


def _state(state: CaraccioloState | np.ndarray) -> CaraccioloState:
    """Normalize an input into the full Caracciolo state."""
    return state if isinstance(state, CaraccioloState) else CaraccioloState.from_vector(state)


def _config(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Return an explicit configuration, loading defaults if needed."""
    return load_config() if config is None else config


def lookahead_zero_manifold_sample(
    *,
    theta: float = 0.0,
    eta2: float = 0.0,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Construct a formal sample on the zero-output manifold.

    For the Caracciolo look-ahead output

        z = [X + d0 cos(theta), Y + d0 sin(theta)]

    setting

        X = -d0 cos(theta),  Y = -d0 sin(theta),  eta1 = 0,  xi = 0

    makes the full look-ahead chain vanish formally. The remaining free
    coordinates here are:

    - `theta`, which rotates the whole configuration;
    - `eta2`, kept as a free yaw-related pseudo-velocity coordinate.
    """
    cfg = _config(config)
    d0 = float(cfg.physical.d0)
    return CaraccioloState(
        X=-d0 * float(np.cos(theta)),
        Y=-d0 * float(np.sin(theta)),
        theta=float(theta),
        eta1=0.0,
        eta2=float(eta2),
        xi=0.0,
    ).as_vector()


def lookahead_zero_dynamics_summary(
    state: CaraccioloState | np.ndarray,
    *,
    config: CaraccioloConfig | None = None,
    step_cfg: object | None = None,
    rank_cfg: object | None = None,
) -> dict[str, object]:
    """Summarize the zero-dynamics picture around a given operating point.

    The returned dictionary mixes three levels of information:

    - local relative-degree / normal-form reports at the current state;
    - the formal zero-output manifold sample associated with the same
      `theta`/`eta2`;
    - a high-level verdict explaining whether the FL chart is regular at the
      current point and what happens on the formal zero manifold.
    """
    cfg = _config(config)
    car_state = _state(state)
    # Analyze the current operating point in the same FL chart used elsewhere
    # in the Caracciolo branch.
    relative_degree = lookahead_relative_degree_report(car_state, config=cfg, step_cfg=step_cfg, rank_cfg=rank_cfg)
    normal_form = lookahead_normal_form_report(car_state, config=cfg, step_cfg=step_cfg, rank_cfg=rank_cfg)

    # Build the corresponding formal zero-output manifold point and inspect it
    # separately. This is the conceptual core of the module.
    manifold_state = lookahead_zero_manifold_sample(theta=car_state.theta, eta2=car_state.eta2, config=cfg)
    manifold_chain = lookahead_chain_coordinates(manifold_state, config=cfg)
    manifold_validity = evaluate_validity(manifold_state, config=cfg)
    current_chain = lookahead_chain_coordinates(car_state, config=cfg)
    if bool(relative_degree["input_state_linearizable"]):
        # This is the subtle Caracciolo conclusion: the local FL chart can be
        # perfectly regular at the current operating point, while the formal
        # zero manifold itself lies on eta1 = 0 and therefore on the decoupling
        # singularity.
        verdict = "full_relative_degree_but_formal_zero_manifold_hits_decoupling_singularity"
        note = (
            "Away from eta1 = 0 the Caracciolo FL chart is input-state linearizable with zero internal dimension, "
            "but the formal zero-output manifold itself forces eta1 = 0 and therefore falls on the decoupling singularity."
        )
    else:
        # If the current point is already singular, then the zero-dynamics
        # discussion can only be read as a geometric statement about the formal
        # manifold, not as a valid local FL chart around the current state.
        verdict = "relative_degree_not_defined_at_current_state"
        note = (
            "At the current point the exact FL chart is already singular, so zero-dynamics arguments must be read only as geometry of the formal manifold."
        )
    return {
        "state": car_state.as_vector(),
        "output_set": "Z",
        "relative_degree": relative_degree,
        "normal_form": normal_form,
        "current_chain_coordinates": current_chain,
        "current_chain_norm": float(np.linalg.norm(current_chain)),
        "formal_zero_manifold_state": manifold_state,
        "formal_zero_manifold_chain": manifold_chain,
        "formal_zero_manifold_chain_norm": float(np.linalg.norm(manifold_chain)),
        "formal_zero_manifold_validity": {
            "valid": bool(manifold_validity.valid),
            "eta1_abs": float(manifold_validity.eta1_abs),
            "decoupling_determinant": float(manifold_validity.determinant),
            "decoupling_condition_number": float(manifold_validity.condition_number),
            "reasons": list(manifold_validity.reasons),
        },
        # For this output choice the internal dimension is zero whenever the
        # relative degree is fully defined; otherwise it is intentionally left
        # as `None` to mark that the FL chart itself is not valid there.
        "zero_dynamics_dimension": (
            int(normal_form["internal_dimension"])
            if bool(relative_degree["relative_degree_defined"])
            else None
        ),
        # The report keeps these fields explicit to match the normal-form
        # terminology even though, in the regular Caracciolo look-ahead case,
        # there are no nontrivial internal coordinates.
        "internal_coordinates": np.zeros(0, dtype=float),
        "internal_coordinate_labels": [],
        "verdict": verdict,
        "note": note,
        "chain_labels": list(LOOKAHEAD_CHAIN_LABELS),
    }


__all__ = [
    "lookahead_zero_dynamics_summary",
    "lookahead_zero_manifold_sample",
]
