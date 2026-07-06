# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Preset realism profiles for Caracciolo real-rover experiments.

These profiles keep the reduced-model controller design fixed while injecting
simulation-side nonidealities such as actuator lag, sensing delay, saturation,
measurement noise, and parameter mismatch.  The report scripts use them as
named scenario families so every figure can be traced back to a reproducible
realism setting.
"""

from dataclasses import dataclass
from typing import Any

from scout_experiments.caracciolo_report_common import ParameterProfile, model_kwargs_from_parameter_profile
from scout_model_caracciolo.config import CaraccioloConfig


@dataclass(frozen=True)
class CaraccioloRealRoverProfile:
    """Bundle of practical nonidealities applied around the nominal plant."""

    key: str
    title: str
    note: str
    torque_limit: float
    virtual_input_limit: tuple[float, float]
    actuator_time_constant: float
    command_delay: float
    sensor_delay: float
    state_noise_std: tuple[float, float, float, float, float, float]
    random_seed: int = 0


def default_real_rover_profiles() -> dict[str, CaraccioloRealRoverProfile]:
    """Return the catalog of named real-rover realism presets."""
    common_noise = (0.004, 0.004, 0.007, 0.030, 0.040, 0.120)
    return {
        "real_rover_nominal": CaraccioloRealRoverProfile(
            key="real_rover_nominal",
            title="Real rover nominal",
            note="Nominal reduced parameters with actuator and sensor realism enabled.",
            torque_limit=14.0,
            virtual_input_limit=(18.0, 18.0),
            actuator_time_constant=0.040,
            command_delay=0.020,
            sensor_delay=0.015,
            state_noise_std=common_noise,
            random_seed=7,
        ),
        "real_rover_mass_inertia": CaraccioloRealRoverProfile(
            key="real_rover_mass_inertia",
            title="Real rover inertial mismatch",
            note="Realism layer plus inertial mismatch on the reduced Caracciolo plant.",
            torque_limit=14.0,
            virtual_input_limit=(18.0, 18.0),
            actuator_time_constant=0.040,
            command_delay=0.020,
            sensor_delay=0.015,
            state_noise_std=common_noise,
            random_seed=11,
        ),
        "real_rover_terrain": CaraccioloRealRoverProfile(
            key="real_rover_terrain",
            title="Real rover terrain mismatch",
            note="Realism layer plus terrain mismatch on the reduced Caracciolo plant.",
            torque_limit=14.0,
            virtual_input_limit=(18.0, 18.0),
            actuator_time_constant=0.040,
            command_delay=0.020,
            sensor_delay=0.015,
            state_noise_std=common_noise,
            random_seed=13,
        ),
        "real_rover_combined": CaraccioloRealRoverProfile(
            key="real_rover_combined",
            title="Real rover combined mismatch",
            note="Realism layer plus simultaneous inertial and terrain mismatch.",
            torque_limit=14.0,
            virtual_input_limit=(18.0, 18.0),
            actuator_time_constant=0.040,
            command_delay=0.020,
            sensor_delay=0.015,
            state_noise_std=common_noise,
            random_seed=17,
        ),
    }


def real_rover_parameter_profile(profile_key: str) -> ParameterProfile:
    """Map a realism preset to the underlying physical mismatch profile."""
    profiles = {
        "real_rover_nominal": ParameterProfile(),
        "real_rover_mass_inertia": ParameterProfile(mass_scale=1.30, inertia_scale=1.60),
        "real_rover_terrain": ParameterProfile(terrain_mu=0.15, terrain_f_r=0.03),
        "real_rover_combined": ParameterProfile(mass_scale=1.30, inertia_scale=1.60, terrain_mu=0.15, terrain_f_r=0.03),
    }
    if profile_key not in profiles:
        raise KeyError(f"unknown real-rover profile {profile_key!r}")
    return profiles[profile_key]


def real_rover_model_kwargs(
    profile_key: str,
    nominal_config: CaraccioloConfig,
) -> dict[str, Any]:
    """Build model-construction kwargs for a named real-rover experiment preset."""
    profiles = default_real_rover_profiles()
    if profile_key not in profiles:
        raise KeyError(f"unknown real-rover profile {profile_key!r}")
    profile = profiles[profile_key]
    parameter_profile = real_rover_parameter_profile(profile_key)
    kwargs = model_kwargs_from_parameter_profile(parameter_profile, nominal_config)
    kwargs.update(
        {
            "realism_profile_key": profile.key,
            "realism_profile_title": profile.title,
            "realism_note": profile.note,
            "torque_limit": profile.torque_limit,
            "virtual_input_limit": profile.virtual_input_limit,
            "actuator_time_constant": profile.actuator_time_constant,
            "command_delay": profile.command_delay,
            "sensor_delay": profile.sensor_delay,
            "state_noise_std": profile.state_noise_std,
            "random_seed": profile.random_seed,
        }
    )
    return kwargs
