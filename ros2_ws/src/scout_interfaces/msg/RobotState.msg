# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

# Rover pose in the world/inertial frame.
float64 x
float64 y
float64 yaw

# Body-frame velocities.
# v_x is forward speed [m/s], v_y is lateral speed [m/s],
# omega_z is yaw rate [rad/s].
float64 v_x
float64 v_y
float64 omega_z

# Wheel angular velocities [rad/s].
# Wheel order is [front_left, front_right, back_left, back_right].
float64[4] wheel_omega

# Drive currents [A] in the same wheel order.
float64[4] wheel_current
