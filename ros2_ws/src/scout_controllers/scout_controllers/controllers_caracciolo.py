# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Controller registry used by the Caracciolo presentation campaign."""

from scout_controllers.controllers.adaptive_caracciolo import AdaptiveBacksteppingCaraccioloController
from scout_controllers.controllers.backstepping_caracciolo import BacksteppingCaraccioloController
from scout_controllers.controllers.computed_torque_caracciolo import ComputedTorqueCaraccioloController
from scout_controllers.controllers.feedback_linearization_caracciolo import FeedbackLinearizationCaraccioloController
from scout_controllers.controllers.joint_pd_caracciolo import JointPDCaraccioloController


CONTROLLERS_CARACCIOLO = {
    "joint_pd_caracciolo": JointPDCaraccioloController,
    "computed_torque_caracciolo": ComputedTorqueCaraccioloController,
    "backstepping_caracciolo": BacksteppingCaraccioloController,
    "adaptive_backstepping_caracciolo": AdaptiveBacksteppingCaraccioloController,
    "feedback_linearization_caracciolo": FeedbackLinearizationCaraccioloController,
}
