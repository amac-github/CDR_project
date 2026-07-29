# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Controllers for the unicycle, Caracciolo, and Trojnacki models."""

# Factory for controllers that operate on the wheel-ground Trojnacki plant.
from .trojnacki_physical import create_physical_controller
