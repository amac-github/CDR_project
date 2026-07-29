# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Parameters of the 14-state Trojnacki plant."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Geometry:
    wheelbase: float
    track_width: float
    wheel_radius: np.ndarray
    wheel_width: float
    wheel_positions: np.ndarray


@dataclass(frozen=True)
class Body:
    mass: float
    yaw_inertia: float
    center_of_mass_height: float
    gravity: float


@dataclass(frozen=True)
class Wheel:
    spin_inertia: float
    rolling_resistance: float
    radial_stiffness: float
    contact_yaw_friction: float


@dataclass(frozen=True)
class Tire:
    longitudinal_stiffness: float
    lateral_stiffness: float
    friction: float
    friction_speed_slope: float


@dataclass(frozen=True)
class Drive:
    resistance: float
    inductance: float
    back_emf: float
    torque_constant: float
    gear_ratio: float
    efficiency: float

    @property
    def torque_gain(self) -> float:
        return self.efficiency * self.gear_ratio * self.torque_constant


@dataclass(frozen=True)
class Numerics:
    contact_iterations: int
    contact_tolerance: float
    contact_relaxation: float
    speed_floor: float
    slip_force_fade: float
    smooth_sign_gain: float


@dataclass(frozen=True)
class TrojnackiParameters:
    geometry: Geometry
    body: Body
    wheel: Wheel
    tire: Tire
    drive: Drive
    numerics: Numerics

    def with_electrical_parameters(self, *, resistance: float, back_emf: float) -> "TrojnackiParameters":
        return replace(self, drive=replace(self.drive, resistance=float(resistance), back_emf=float(back_emf)))


def _default_path() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("scout_model_trojnacki")) / "config" / "trojnacki_parameters.yaml"
    except Exception:
        return Path(__file__).resolve().parents[1] / "config" / "trojnacki_parameters.yaml"


def load_parameters(path: str | Path | None = None) -> TrojnackiParameters:
    """Load the compact YAML file installed with the ROS 2 package."""
    raw = yaml.safe_load(Path(path or _default_path()).read_text(encoding="utf-8"))
    geometry = raw["geometry"]
    radius = float(geometry["wheel_radius"])
    return TrojnackiParameters(
        geometry=Geometry(
            wheelbase=float(geometry["wheelbase"]),
            track_width=float(geometry["track_width"]),
            wheel_radius=np.full(4, radius),
            wheel_width=float(geometry["wheel_width"]),
            wheel_positions=np.asarray(geometry["wheel_positions"], dtype=float),
        ),
        body=Body(**{key: float(value) for key, value in raw["body"].items()}),
        wheel=Wheel(**{key: float(value) for key, value in raw["wheel"].items()}),
        tire=Tire(**{key: float(value) for key, value in raw["tire"].items()}),
        drive=Drive(**{key: float(value) for key, value in raw["drive"].items()}),
        numerics=Numerics(
            contact_iterations=int(raw["numerics"]["contact_iterations"]),
            contact_tolerance=float(raw["numerics"]["contact_tolerance"]),
            contact_relaxation=float(raw["numerics"]["contact_relaxation"]),
            speed_floor=float(raw["numerics"]["speed_floor"]),
            slip_force_fade=float(raw["numerics"]["slip_force_fade"]),
            smooth_sign_gain=float(raw["numerics"]["smooth_sign_gain"]),
        ),
    )
