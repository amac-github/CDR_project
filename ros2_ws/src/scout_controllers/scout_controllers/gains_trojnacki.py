# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Trojnacki-specific convenience wrappers for controller gain profiles.

This module does not implement a separate gains system. It simply binds the
generic helpers from `scout_controllers.gains` to the default Trojnacki YAML
file and exposes a small branch-specific API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scout_controllers.gains import _default_gains_path, load_gains_profile


def default_trojnacki_gains_file() -> str:
    """Return the default Trojnacki gains YAML path."""
    return _default_gains_path("controller_gains_trojnacki.yaml")


def load_trojnacki_gains_profile(
    path: str | Path | None,
    controller_name: str,
    profile: str | None = None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Load one Trojnacki gains profile from YAML.

    This is a branch-specific thin wrapper over `load_gains_profile(...)`.
    """
    return load_gains_profile(path, controller_name, profile, strict=strict)


# Keep the public surface explicit for callers that import from the module.
__all__ = [
    "default_trojnacki_gains_file",
    "load_trojnacki_gains_profile",
]
