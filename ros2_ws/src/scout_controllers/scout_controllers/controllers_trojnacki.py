# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Public controller registry for the Trojnacki branch.

This module provides a stable import surface for the main Trojnacki controller
classes and the string-to-class registry used by configuration/runtime code to
instantiate a controller from its profile name.
"""

from scout_controllers.controllers.adaptive_backstepping_trojnacki import AdaptiveBacksteppingTrojnackiController
from scout_controllers.controllers.backstepping_trojnacki import BacksteppingTrojnackiController
from scout_controllers.controllers.computed_torque_trojnacki import ComputedTorqueTrojnackiController
from scout_controllers.controllers.joint_pd_trojnacki import JointPDTrojnackiController

# The keys of this registry intentionally match the controller/profile names
# used in the Trojnacki gains YAML and in runtime selection code.
CONTROLLERS_TROJNACKI = {
    "joint_pd_trojnacki": JointPDTrojnackiController,
    "computed_torque_trojnacki": ComputedTorqueTrojnackiController,
    "backstepping_trojnacki": BacksteppingTrojnackiController,
    # Canonical adaptive Trojnacki branch, currently realized on the
    # wheel-drive electrical parameter layer.
    "adaptive_backstepping_trojnacki": AdaptiveBacksteppingTrojnackiController,
}

# Keep the public surface explicit so wildcard imports expose only the intended
# controller classes and the registry itself.
__all__ = [
    "AdaptiveBacksteppingTrojnackiController",
    "BacksteppingTrojnackiController",
    "ComputedTorqueTrojnackiController",
    "CONTROLLERS_TROJNACKI",
    "JointPDTrojnackiController",
]
