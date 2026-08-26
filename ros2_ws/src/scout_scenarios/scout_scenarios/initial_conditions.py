# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Common planar initial-condition schema for Scout closed-loop scenarios.

The scenario files describe one physical initial condition once.  The
Caracciolo and Trojnacki bridges then map that same pose and body motion into
their own state coordinates.  This prevents controllers, plant variants, and
nominal/mismatch runs from silently starting from different states.
"""

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


# Raccoglie posa e velocità iniziali comuni ai diversi modelli, così i confronti tra controllori partono dalla
# stessa condizione fisica.
@dataclass(frozen=True)
class CommonInitialCondition:
    """Model-independent planar initial condition.

    ``pose_mode`` may be ``"absolute"`` or ``"reference_offset"``.  Body and
    acceleration values use the same convention through ``body_mode`` and
    ``acceleration_mode``.
    """

    name: str
    pose_mode: str
    x: float
    y: float
    yaw: float
    body_mode: str
    v_x: float
    v_y: float
    omega_z: float
    acceleration_mode: str
    a_x: float
    alpha_z: float

    # Legge la modalità con cui interpretare una sezione della condizione iniziale, distinguendo valori assoluti da
    # offset rispetto al riferimento.
    @staticmethod
    def _mode(value: Any, *, field: str) -> str:
        mode = str(value).strip().lower()
        if mode not in {"absolute", "reference_offset"}:
            raise ValueError(f"initial_condition.{field} must be 'absolute' or 'reference_offset'")
        return mode

    # Costruisce la condizione iniziale a partire dal dizionario YAML, validando componenti di posa e velocità e
    # applicando le convenzioni dichiarate.
    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "CommonInitialCondition | None":
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise TypeError("scenario parameter 'initial_condition' must be a mapping")

        pose = raw.get("pose", {})
        body = raw.get("body", {})
        acceleration = raw.get("acceleration", {})
        if not isinstance(pose, Mapping) or not isinstance(body, Mapping) or not isinstance(acceleration, Mapping):
            raise TypeError("initial_condition pose/body/acceleration entries must be mappings")

        return cls(
            name=str(raw.get("name", "common_initial_condition")).strip() or "common_initial_condition",
            pose_mode=cls._mode(pose.get("mode", "reference_offset"), field="pose.mode"),
            x=float(pose.get("x", 0.0)),
            y=float(pose.get("y", 0.0)),
            yaw=float(pose.get("yaw", 0.0)),
            body_mode=cls._mode(body.get("mode", "absolute"), field="body.mode"),
            v_x=float(body.get("v_x", 0.0)),
            v_y=float(body.get("v_y", 0.0)),
            omega_z=float(body.get("omega_z", 0.0)),
            acceleration_mode=cls._mode(
                acceleration.get("mode", "absolute"),
                field="acceleration.mode",
            ),
            a_x=float(acceleration.get("a_x", 0.0)),
            alpha_z=float(acceleration.get("alpha_z", 0.0)),
        )

    # Converte la condizione iniziale nel formato di metadati usato dai generatori di path e dai model bridge.
    def as_path_data(self) -> dict[str, Any]:
        """Flatten the schema into reference metadata understood by both bridges."""
        return {
            "initial_condition_enabled": 1.0,
            "initial_condition_name": self.name,
            "initial_condition_pose_mode": self.pose_mode,
            "initial_condition_x": self.x,
            "initial_condition_y": self.y,
            "initial_condition_yaw": self.yaw,
            "initial_condition_body_mode": self.body_mode,
            "initial_condition_v_x": self.v_x,
            "initial_condition_v_y": self.v_y,
            "initial_condition_omega_z": self.omega_z,
            "initial_condition_acceleration_mode": self.acceleration_mode,
            "initial_condition_a_x": self.a_x,
            "initial_condition_alpha_z": self.alpha_z,
            "initial_condition_common_across_models": 1.0,
        }


# Restituisce i metadati della condizione iniziale risolta, pronti per essere inseriti nel campione di riferimento
# dello scenario.
def initial_condition_path_data(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return flattened common-initial-condition metadata for one scenario."""
    condition = CommonInitialCondition.from_mapping(params.get("initial_condition"))
    return {} if condition is None else condition.as_path_data()


# Combina riferimento iniziale e configurazione YAML per ottenere posa e velocità iniziali effettive, applicando
# correttamente valori assoluti o offset.
def resolve_common_initial_condition(reference: Any, path_data: Mapping[str, Any]) -> dict[str, Any] | None:
    """Resolve flattened metadata to an absolute pose/body/acceleration state."""
    enabled = float(path_data.get("initial_condition_enabled", 0.0)) > 0.5
    if not enabled:
        return None

    pose_mode = str(path_data["initial_condition_pose_mode"])
    body_mode = str(path_data["initial_condition_body_mode"])
    acceleration_mode = str(path_data["initial_condition_acceleration_mode"])

    pose_base = np.array([float(reference.x), float(reference.y), float(reference.yaw)], dtype=float)
    pose_value = np.array(
        [
            float(path_data["initial_condition_x"]),
            float(path_data["initial_condition_y"]),
            float(path_data["initial_condition_yaw"]),
        ],
        dtype=float,
    )
    pose = pose_value if pose_mode == "absolute" else pose_base + pose_value
    pose[2] = float(np.arctan2(np.sin(pose[2]), np.cos(pose[2])))

    body_base = np.array(
        [float(reference.v_x), 0.0, float(reference.omega_z)],
        dtype=float,
    )
    body_value = np.array(
        [
            float(path_data["initial_condition_v_x"]),
            float(path_data["initial_condition_v_y"]),
            float(path_data["initial_condition_omega_z"]),
        ],
        dtype=float,
    )
    body = body_value if body_mode == "absolute" else body_base + body_value

    accel_base = np.array([float(reference.a_x), float(reference.alpha_z)], dtype=float)
    accel_value = np.array(
        [
            float(path_data["initial_condition_a_x"]),
            float(path_data["initial_condition_alpha_z"]),
        ],
        dtype=float,
    )
    acceleration = accel_value if acceleration_mode == "absolute" else accel_base + accel_value

    return {
        "name": str(path_data.get("initial_condition_name", "common_initial_condition")),
        "pose": pose,
        "body": body,
        "acceleration": acceleration,
        "common_across_models": bool(float(path_data.get("initial_condition_common_across_models", 0.0)) > 0.5),
    }


__all__ = [
    "CommonInitialCondition",
    "initial_condition_path_data",
    "resolve_common_initial_condition",
]
