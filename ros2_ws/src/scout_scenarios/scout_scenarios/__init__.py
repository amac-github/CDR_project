# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from importlib import import_module

_LAZY_ATTRS = {
    "ScenarioConfigCaracciolo": ("scout_scenarios.trajectory_generator_caracciolo", "ScenarioConfigCaracciolo"),
    "TrajectoryGeneratorCaracciolo": (
        "scout_scenarios.trajectory_generator_caracciolo",
        "TrajectoryGeneratorCaracciolo",
    ),
}


def __getattr__(name: str):
    if name not in _LAZY_ATTRS:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    module_name, attr_name = _LAZY_ATTRS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ScenarioConfigCaracciolo",
    "TrajectoryGeneratorCaracciolo",
]
