# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Small helpers for the nominal and mismatched Caracciolo plants."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scout_model_caracciolo.config import CaraccioloConfig

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:  # The source-tree fallback is useful before a colcon build.
    get_package_share_directory = None


# Descrive un profilo di parametri dell'esperimento, separando i valori conosciuti dal controllore da quelli
# applicati al plant per rappresentare nominale o mismatch.
@dataclass(frozen=True)
class ParameterProfile:
    """Physical changes applied only to the simulated plant."""

    mass_scale: float = 1.0
    inertia_scale: float = 1.0
    terrain_mu: float = 0.0
    terrain_f_r: float = 0.0


# Restituisce la directory installata che contiene i file YAML degli scenari, usata dalla campagna per risolvere i
# nomi dei task.
def scenario_config_dir() -> Path:
    """Return the directory containing the five presentation scenarios."""

    if get_package_share_directory is not None:
        try:
            path = Path(get_package_share_directory("scout_scenarios")) / "config"
            if (path / "presentation_posture.yaml").exists():
                return path
        except Exception:
            pass

    path = Path(__file__).resolve().parents[2] / "scout_scenarios" / "config"
    if (path / "presentation_posture.yaml").exists():
        return path
    raise FileNotFoundError("Cartella config di scout_scenarios non trovata.")


# Converte il profilo nominale/mismatch nei keyword argument passati ai model bridge, mantenendo esplicita la
# separazione tra configurazione controller e plant.
def model_kwargs_from_parameter_profile(
    profile: ParameterProfile,
    nominal: CaraccioloConfig,
) -> dict[str, Any]:
    """Build the plant parameters for one nominal or mismatch simulation."""

    vehicle = replace(
        nominal.vehicle,
        mass=float(nominal.vehicle.mass) * float(profile.mass_scale),
        inertia_z=float(nominal.vehicle.inertia_z) * float(profile.inertia_scale),
    )
    plant = replace(
        nominal,
        vehicle=vehicle,
        physical=replace(
            nominal.physical,
            mass=float(vehicle.mass),
            inertia_z=float(vehicle.inertia_z),
        ),
    )
    return {
        "config": nominal,
        "plant_config": plant,
        "terrain_mu": float(profile.terrain_mu),
        "terrain_f_r": float(profile.terrain_f_r),
    }
