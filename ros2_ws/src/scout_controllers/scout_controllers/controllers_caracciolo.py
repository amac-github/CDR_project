# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Public controller registry for the Caracciolo branch.

This module plays two roles:

- it re-exports the main controller classes so other packages can import them
  from one stable location
- it defines the string-to-class lookup table used by launch/config/runtime
  code to instantiate a controller from a profile name
"""

from scout_controllers.controllers.adaptive_caracciolo import (
    AdaptiveBacksteppingCaraccioloController,
    AdaptiveIdentificationBacksteppingCaraccioloController,
    AdaptiveTrackingBacksteppingCaraccioloController,
)
from scout_controllers.controllers.backstepping_caracciolo import BacksteppingCaraccioloController
from scout_controllers.controllers.computed_torque_caracciolo import ComputedTorqueCaraccioloController
from scout_controllers.controllers.feedback_linearization_caracciolo import FeedbackLinearizationCaraccioloController
from scout_controllers.controllers.joint_pd_caracciolo import JointPDCaraccioloController

# The keys of this registry intentionally match the controller/profile names
# used in the YAML gains files and in experiment/runtime configuration.
CONTROLLERS_CARACCIOLO = {
    "joint_pd_caracciolo": JointPDCaraccioloController,
    "computed_torque_caracciolo": ComputedTorqueCaraccioloController,
    "backstepping_caracciolo": BacksteppingCaraccioloController,
    # Backward-compatible alias for the default adaptive tracking branch.
    "adaptive_backstepping_caracciolo": AdaptiveBacksteppingCaraccioloController,
    # Explicit tracking-oriented adaptive variant with practical regularization.
    "adaptive_backstepping_caracciolo_tracking": AdaptiveTrackingBacksteppingCaraccioloController,
    # Identification-oriented adaptive variant for staged excitation campaigns.
    "adaptive_backstepping_caracciolo_identification": AdaptiveIdentificationBacksteppingCaraccioloController,
    # Exact/dynamically-extended feedback-linearization branch.
    "feedback_linearization_caracciolo": FeedbackLinearizationCaraccioloController,
}

# Keep the public surface explicit so wildcard imports expose only the intended
# controller classes and the registry itself.
__all__ = [
    "AdaptiveBacksteppingCaraccioloController",
    "AdaptiveIdentificationBacksteppingCaraccioloController",
    "AdaptiveTrackingBacksteppingCaraccioloController",
    "BacksteppingCaraccioloController",
    "ComputedTorqueCaraccioloController",
    "CONTROLLERS_CARACCIOLO",
    "FeedbackLinearizationCaraccioloController",
    "JointPDCaraccioloController",
]
