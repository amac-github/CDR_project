# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Caracciolo uses the common presentation scenario generator unchanged."""

from scout_scenarios.trajectory_generator_common import ScenarioConfig, TrajectoryGenerator

TrajectoryGeneratorCaracciolo = TrajectoryGenerator
ScenarioConfigCaracciolo = ScenarioConfig

__all__ = [
    "ScenarioConfig",
    "ScenarioConfigCaracciolo",
    "TrajectoryGenerator",
    "TrajectoryGeneratorCaracciolo",
]
