# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

# Per-wheel measured or estimated quantities.
# Wheel order is [front_left, front_right, back_left, back_right].
# Units: omega [rad/s], current [A], torque [N m].
float64[4] omega
float64[4] current
float64[4] torque
