# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

# Per-wheel contact quantities.
# Wheel order is [front_left, front_right, back_left, back_right].
# Units:
# - slip_ratio is dimensionless
# - slip_angle is [rad]
# - f_long, f_lat, f_normal are [N]
float64[4] slip_ratio
float64[4] slip_angle
float64[4] f_long
float64[4] f_lat
float64[4] f_normal
