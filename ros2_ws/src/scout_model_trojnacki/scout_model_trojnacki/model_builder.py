# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Build the Trojnacki rover model from the package parameter YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from scout_model_trojnacki.drive_unit import DriveUnit
from scout_model_trojnacki.dugoff import Dugoff
from scout_model_trojnacki.dynamics import RoverDynamics
from scout_model_trojnacki.kinematics import Kinematics
from scout_model_trojnacki.platform_dynamics import PlatformDynamics
from scout_model_trojnacki.wheel_dynamics import WheelDynamics


PACKAGE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = PACKAGE_DIR.parent
DEFAULT_CONFIG_FILENAME = "trojnacki_parameters.yaml"


def default_parameter_path() -> Path:
    """
    Resolve the default Trojnacki parameter file.

    Preference order:
    1. source-tree package config directory
    2. installed ROS share directory, if available
    """
    source_path = PACKAGE_ROOT / "config" / DEFAULT_CONFIG_FILENAME
    if source_path.is_file():
        return source_path

    try:
        from ament_index_python.packages import get_package_share_directory
    except ImportError:
        pass
    else:
        share_path = Path(get_package_share_directory("scout_model_trojnacki")) / "config" / DEFAULT_CONFIG_FILENAME
        if share_path.is_file():
            return share_path

    raise FileNotFoundError(
        "Could not locate the default Trojnacki parameter file. "
        f"Expected {source_path} or an installed share/config copy."
    )


def load_parameter_dict(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML parameter file and return its top-level mapping."""
    path = Path(config_path) if config_path is not None else default_parameter_path()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Parameter file must decode to a mapping, got {type(data).__name__}")
    return data


def _require_section(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Fetch a named subsection and fail early if it is missing or malformed."""
    value = mapping.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected mapping section '{key}' in Trojnacki parameter file")
    return value


def _lookup_dotted_path(parameters: Mapping[str, Any], dotted_path: str) -> Any:
    """Resolve a reference like ``constructor_map.platform.g`` inside the YAML tree."""
    current: Any = parameters
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ValueError(f"Unknown parameter reference '{dotted_path}'")
        current = current[part]
    return current


def _resolve_constructor_value(parameters: Mapping[str, Any], value: Any) -> Any:
    """Replace dotted-string references with the concrete value they point to."""
    if (
        isinstance(value, str)
        and "." in value
        and all(part and (part[0].isalpha() or part[0] == "_") for part in value.split("."))
    ):
        return _lookup_dotted_path(parameters, value)
    return value


def _as_float_list(values: Any, name: str) -> list[float]:
    """Normalize YAML list-like values into a Python ``list[float]``."""
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    return [float(item) for item in values]


def build_model_from_dict(
    parameters: Mapping[str, Any],
    **rover_dynamics_kwargs: Any,
) -> RoverDynamics:
    """
    Instantiate every Trojnacki subsystem from a decoded parameter dictionary.

    The YAML is split into two conceptual layers:
    - ``constructor_map`` contains the arguments used to build each subsystem
    - ``runtime`` contains keyword arguments forwarded to ``RoverDynamics``
    """
    constructor_map = _require_section(parameters, "constructor_map")
    runtime_map = parameters.get("runtime", {})
    if runtime_map is None:
        runtime_map = {}
    if not isinstance(runtime_map, Mapping):
        raise ValueError("Expected mapping section 'runtime' in Trojnacki parameter file")

    # Each subsection mirrors one concrete class constructor.
    kinematics_map = _require_section(constructor_map, "kinematics")
    dugoff_map = _require_section(constructor_map, "dugoff")
    platform_map = _require_section(constructor_map, "platform")
    wheel_map = _require_section(constructor_map, "wheel")
    drive_map = _require_section(constructor_map, "drive")

    # Resolve YAML references first, then cast into the numeric types expected
    # by the subsystem constructors.
    kinematics = Kinematics(
        L=float(_resolve_constructor_value(parameters, kinematics_map["L"])),
        W=float(_resolve_constructor_value(parameters, kinematics_map["W"])),
        wheel_positions_R=np.asarray(
            _resolve_constructor_value(parameters, kinematics_map["wheel_positions_R"]),
            dtype=float,
        ),
        wheel_radii=_as_float_list(
            _resolve_constructor_value(parameters, kinematics_map["wheel_radii"]),
            "constructor_map.kinematics.wheel_radii",
        ),
    )
    dugoff = Dugoff(
        C_a=float(_resolve_constructor_value(parameters, dugoff_map["C_a"])),
        C_b=float(_resolve_constructor_value(parameters, dugoff_map["C_b"])),
        mu_0=float(_resolve_constructor_value(parameters, dugoff_map["mu_0"])),
        A_s=float(_resolve_constructor_value(parameters, dugoff_map["A_s"])),
    )
    platform = PlatformDynamics(
        m_R=float(_resolve_constructor_value(parameters, platform_map["m_R"])),
        I_R=np.asarray(_resolve_constructor_value(parameters, platform_map["I_R"]), dtype=float),
        L=float(_resolve_constructor_value(parameters, platform_map["L"])),
        W=float(_resolve_constructor_value(parameters, platform_map["W"])),
        r=float(_resolve_constructor_value(parameters, platform_map["r"])),
        x_CM=float(_resolve_constructor_value(parameters, platform_map["x_CM"])),
        y_CM=float(_resolve_constructor_value(parameters, platform_map["y_CM"])),
        z_CM=float(_resolve_constructor_value(parameters, platform_map["z_CM"])),
        k_r=float(_resolve_constructor_value(parameters, platform_map["k_r"])),
        g=float(_resolve_constructor_value(parameters, platform_map["g"])),
    )
    wheel = WheelDynamics(
        r_i=_as_float_list(
            _resolve_constructor_value(parameters, wheel_map["r_i"]),
            "constructor_map.wheel.r_i",
        ),
        b=float(_resolve_constructor_value(parameters, wheel_map["b"])),
        I_Wy=float(_resolve_constructor_value(parameters, wheel_map["I_Wy"])),
        f_r=float(_resolve_constructor_value(parameters, wheel_map["f_r"])),
        mu_k=float(_resolve_constructor_value(parameters, wheel_map["mu_k"])),
    )
    drive = DriveUnit(
        R_a=float(_resolve_constructor_value(parameters, drive_map["R_a"])),
        L_a=float(_resolve_constructor_value(parameters, drive_map["L_a"])),
        k_b=float(_resolve_constructor_value(parameters, drive_map["k_b"])),
        k_t=float(_resolve_constructor_value(parameters, drive_map["k_t"])),
        n=float(_resolve_constructor_value(parameters, drive_map["n"])),
        eta_d=float(_resolve_constructor_value(parameters, drive_map["eta_d"])),
    )

    # Runtime options are not constructor arguments of the submodels; they
    # configure the top-level RoverDynamics wrapper itself.
    runtime_kwargs = {
        str(key): _resolve_constructor_value(parameters, value)
        for key, value in runtime_map.items()
    }
    # Explicit keyword arguments passed by the caller take precedence over YAML.
    runtime_kwargs.update(rover_dynamics_kwargs)

    return RoverDynamics(
        kinematics=kinematics,
        dugoff=dugoff,
        platform=platform,
        wheel=wheel,
        drive=drive,
        **runtime_kwargs,
    )


def build_model(
    config_path: str | Path | None = None,
    **rover_dynamics_kwargs: Any,
) -> RoverDynamics:
    """Convenience entry point: load YAML, then delegate to ``build_model_from_dict``."""
    parameters = load_parameter_dict(config_path)
    return build_model_from_dict(parameters, **rover_dynamics_kwargs)
