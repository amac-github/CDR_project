# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

from importlib import import_module

from scout_controllers.common_math import normalize_angle
from scout_controllers.control_types import ControlStep, ReferenceSample

_LAZY_ATTRS = {
    "AdaptiveBacksteppingCaraccioloController": (
        "scout_controllers.controllers_caracciolo",
        "AdaptiveBacksteppingCaraccioloController",
    ),
    "AdaptiveIdentificationBacksteppingCaraccioloController": (
        "scout_controllers.controllers_caracciolo",
        "AdaptiveIdentificationBacksteppingCaraccioloController",
    ),
    "AdaptiveTrackingBacksteppingCaraccioloController": (
        "scout_controllers.controllers_caracciolo",
        "AdaptiveTrackingBacksteppingCaraccioloController",
    ),
    "BacksteppingCaraccioloController": ("scout_controllers.controllers_caracciolo", "BacksteppingCaraccioloController"),
    "CaraccioloExtendedFLModelBridge": (
        "scout_model_caracciolo.extended_fl_model_bridge",
        "CaraccioloExtendedFLModelBridge",
    ),
    "CaraccioloReducedTorqueModelBridge": (
        "scout_model_caracciolo.reduced_torque_model_bridge",
        "CaraccioloReducedTorqueModelBridge",
    ),
    "ComputedTorqueCaraccioloController": ("scout_controllers.controllers_caracciolo", "ComputedTorqueCaraccioloController"),
    "FeedbackLinearizationCaraccioloController": (
        "scout_controllers.controllers_caracciolo",
        "FeedbackLinearizationCaraccioloController",
    ),
    "JointPDCaraccioloController": ("scout_controllers.controllers_caracciolo", "JointPDCaraccioloController"),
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
    "AdaptiveBacksteppingCaraccioloController",
    "AdaptiveIdentificationBacksteppingCaraccioloController",
    "AdaptiveTrackingBacksteppingCaraccioloController",
    "BacksteppingCaraccioloController",
    "CaraccioloExtendedFLModelBridge",
    "CaraccioloReducedTorqueModelBridge",
    "ComputedTorqueCaraccioloController",
    "ControlStep",
    "FeedbackLinearizationCaraccioloController",
    "JointPDCaraccioloController",
    "normalize_angle",
    "ReferenceSample",
]
