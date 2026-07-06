# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Lazy public API for the scout_experiments package.

The package exposes only the two closed-loop simulator entry points at import
time.  The concrete simulator modules are imported lazily so that lightweight
tasks such as report parsing do not pay the cost of importing every controller,
model, plotting dependency, and scenario helper up front.
"""

from importlib import import_module

_LAZY_ATTRS = {
    "ClosedLoopSimulatorCaracciolo": ("scout_experiments.simulation_engine_caracciolo", "ClosedLoopSimulatorCaracciolo"),
    "SimulationResultCaracciolo": ("scout_experiments.simulation_engine_caracciolo", "SimulationResultCaracciolo"),
    "ClosedLoopSimulatorTrojnacki": ("scout_experiments.simulation_engine_trojnacki", "ClosedLoopSimulatorTrojnacki"),
    "SimulationResultTrojnacki": ("scout_experiments.simulation_engine_trojnacki", "SimulationResultTrojnacki"),
}


def __getattr__(name: str):
    """Resolve exported simulator symbols lazily on first access."""
    if name not in _LAZY_ATTRS:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    module_name, attr_name = _LAZY_ATTRS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazily exported names to completion and introspection tools."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ClosedLoopSimulatorCaracciolo",
    "ClosedLoopSimulatorTrojnacki",
    "SimulationResultCaracciolo",
    "SimulationResultTrojnacki",
]
