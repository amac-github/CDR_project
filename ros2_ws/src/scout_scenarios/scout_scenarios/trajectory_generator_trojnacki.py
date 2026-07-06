# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Trojnacki-facing scenario generator aliases.

The Trojnacki branch reuses the common generator as-is. This wrapper exists so
callers can import a model-specific generator name while still sharing the same
implementation.
"""

from scout_scenarios.trajectory_generator_common import ScenarioConfig, TrajectoryGenerator as _CommonTrajectoryGenerator


class TrajectoryGeneratorTrojnacki(_CommonTrajectoryGenerator):
    """Trojnacki-specific alias over the common scenario generator."""


# Public aliases keep the package API symmetric across model branches.
TrajectoryGenerator = TrajectoryGeneratorTrojnacki
ScenarioConfigTrojnacki = ScenarioConfig

__all__ = [
    "ScenarioConfig",
    "ScenarioConfigTrojnacki",
    "TrajectoryGenerator",
    "TrajectoryGeneratorTrojnacki",
]
