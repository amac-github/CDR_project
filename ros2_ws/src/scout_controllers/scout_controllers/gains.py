# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Helpers for loading and validating controller gain profiles.

This module provides a thin abstraction over the YAML gain files used by the
controllers package. Its responsibilities are:

- find the default gains file path in source-tree or installed-package form;
- load one named controller/profile mapping from a YAML file;
- validate required scalar or vector gains with clear error messages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:  # pragma: no cover
    # Keep local/source-tree usage working even when ROS package discovery is
    # not available in the current Python environment.
    get_package_share_directory = None


def _default_gains_path(filename: str) -> str:
    """Return the default path for a gains YAML file.

    Search order:

    1. source-tree `config/` directory;
    2. installed ROS 2 package share directory.
    """
    source_path = Path(__file__).resolve().parents[1] / "config" / filename
    if source_path.exists():
        return str(source_path)
    if get_package_share_directory is not None:
        return str(Path(get_package_share_directory("scout_controllers")) / "config" / filename)
    return str(source_path)


def default_caracciolo_gains_file() -> str:
    """Return the default Caracciolo gains YAML path."""
    return _default_gains_path("controller_gains_caracciolo.yaml")


def load_gains_profile(
    path: str | Path | None,
    controller_type: str,
    profile: str | None = None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Load one gains profile from a YAML file.

    The selected key is:

    - `profile`, if provided and non-empty;
    - otherwise `controller_type`.

    In non-strict mode the function returns `{}` for missing files or missing
    profiles, which lets higher-level code decide how to handle defaults.
    """
    if path is None or str(path).strip() == "":
        if strict:
            raise FileNotFoundError(f"missing gains file for controller '{controller_type}'")
        return {}
    config_path = Path(path)
    if not config_path.exists():
        if strict:
            raise FileNotFoundError(f"gains file '{config_path}' does not exist")
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"gains file '{config_path}' must contain a YAML mapping at the root")
    profile_name = (profile or "").strip()
    # `profile` lets callers reuse one file while selecting alternative tuning
    # blocks; if omitted, the controller type itself is used as the lookup key.
    key = profile_name if profile_name else controller_type
    if key not in data:
        if strict:
            raise KeyError(f"gains profile '{key}' not found in '{config_path}'")
        return {}
    gains = data[key]
    if not isinstance(gains, dict):
        raise ValueError(f"gains profile '{key}' in '{config_path}' must be a mapping")
    return dict(gains)


def require_gain(gains: dict[str, Any], key: str, controller_name: str) -> float:
    """Fetch one required scalar gain and coerce it to float."""
    if key not in gains:
        raise KeyError(f"missing required gain '{key}' for controller '{controller_name}'")
    try:
        return float(gains[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric gain '{key}' for controller '{controller_name}'") from exc


def require_gain_vector(
    gains: dict[str, Any],
    key: str,
    controller_name: str,
    *,
    length: int,
) -> tuple[float, ...]:
    """Fetch one required fixed-length gain vector and coerce it to floats."""
    if key not in gains:
        raise KeyError(f"missing required gain '{key}' for controller '{controller_name}'")
    value = gains[key]
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"gain '{key}' for controller '{controller_name}' must contain exactly {length} values")
    return tuple(float(item) for item in value)
