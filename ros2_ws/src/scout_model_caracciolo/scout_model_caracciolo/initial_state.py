# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Map common planar scenario initial conditions into Caracciolo coordinates."""

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
# Raccoglie in forma esplicita i dati iniziali comuni ai diversi modelli Caracciolo: posa, velocità del corpo e
# grandezze derivate dal riferimento. Serve come rappresentazione intermedia prima di costruire lo stato ridotto o
# quello esteso.
class CaraccioloInitialStateData:
    name: str
    pose: np.ndarray
    eta1: float
    eta2: float
    xi: float
    requested_body: np.ndarray


# Recupera da una struttura di riferimento una grandezza vettoriale opzionale, verificandone dimensione e tipo e
# usando un valore di default quando non è disponibile. Evita quindi duplicazioni nella lettura robusta delle
# condizioni iniziali.
def _resolve_vector(
    *,
    mode: str,
    base: np.ndarray,
    value: np.ndarray,
    field: str,
) -> np.ndarray:
    mode_key = str(mode).strip().lower()
    if mode_key == "absolute":
        return value.copy()
    if mode_key == "reference_offset":
        return base + value
    raise ValueError(f"unsupported common initial-condition mode for {field}: {mode!r}")


# Estrae dal riferimento iniziale tutte le grandezze necessarie a inizializzare coerentemente i modelli Caracciolo.
# Costruisce una `CaraccioloInitialStateData` comune, così bridge ridotto ed esteso partono dalle stesse condizioni
# fisiche e differiscono solo nella successiva conversione nel proprio stato.
def common_initial_state_from_reference(
    reference: Any,
    path_data: Mapping[str, Any],
    *,
    d0: float,
) -> CaraccioloInitialStateData | None:
    """Resolve shared scenario metadata into the constrained Caracciolo state."""
    if float(path_data.get("initial_condition_enabled", 0.0)) <= 0.5:
        return None

    pose = _resolve_vector(
        mode=str(path_data["initial_condition_pose_mode"]),
        base=np.array([reference.x, reference.y, reference.yaw], dtype=float),
        value=np.array(
            [
                path_data["initial_condition_x"],
                path_data["initial_condition_y"],
                path_data["initial_condition_yaw"],
            ],
            dtype=float,
        ),
        field="pose",
    )
    pose[2] = float(np.arctan2(np.sin(pose[2]), np.cos(pose[2])))

    body = _resolve_vector(
        mode=str(path_data["initial_condition_body_mode"]),
        base=np.array([reference.v_x, 0.0, reference.omega_z], dtype=float),
        value=np.array(
            [
                path_data["initial_condition_v_x"],
                path_data["initial_condition_v_y"],
                path_data["initial_condition_omega_z"],
            ],
            dtype=float,
        ),
        field="body",
    )
    acceleration = _resolve_vector(
        mode=str(path_data["initial_condition_acceleration_mode"]),
        base=np.array([reference.a_x, reference.alpha_z], dtype=float),
        value=np.array(
            [
                path_data["initial_condition_a_x"],
                path_data["initial_condition_alpha_z"],
            ],
            dtype=float,
        ),
        field="acceleration",
    )

    # Under the operational Caracciolo constraint the lateral body speed is not
    # independent: v_y = eta2 = -d0 * omega_z.  Requiring consistency prevents
    # a supposedly common initial condition from representing different
    # physical motions in the two model branches.
    implied_v_y = -float(d0) * float(body[2])
    if abs(float(body[1]) - implied_v_y) > 1.0e-8:
        raise ValueError(
            "common initial condition is incompatible with the Caracciolo "
            f"operational constraint: requested v_y={body[1]:.6g}, but "
            f"-d0*omega_z={implied_v_y:.6g}"
        )

    return CaraccioloInitialStateData(
        name=str(path_data.get("initial_condition_name", "common_initial_condition")),
        pose=pose,
        eta1=float(body[0]),
        eta2=implied_v_y,
        xi=float(acceleration[0]),
        requested_body=body,
    )


__all__ = ["CaraccioloInitialStateData", "common_initial_state_from_reference"]
