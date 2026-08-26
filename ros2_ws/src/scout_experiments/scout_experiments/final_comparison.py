# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Final comparison of the Unicycle and Caracciolo computed-torque controllers on the physical Trojnacki plant.

Both controllers use the same Scout Mini physical parameters, reference,
Trojnacki plant and DC-drive model. The comparison includes trajectory
tracking and circular path following.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from uniciclo.controllers import (
    ControllerLimits,
    DynamicGains,
    KinematicGains,
    dynamic_torque,
    outer_command,
)
from uniciclo.math_utils import wrap_angle
from uniciclo.model import Command, PathFrame, PlantParameters, ReducedReference, dynamic_derivative

from scout_controllers.controllers.computed_torque_caracciolo import ComputedTorqueCaraccioloController
from scout_controllers.gains import default_caracciolo_gains_file, load_gains_profile
from scout_model_caracciolo.config import CaraccioloPhysicalConfig, load_config
from scout_model_caracciolo.reduced_torque_model_bridge import CaraccioloReducedTorqueModelBridge
from scout_model_caracciolo.state import CaraccioloReducedState
from scout_model_trojnacki import TrojnackiPlant

Array = np.ndarray
ControllerName = Literal["uniciclo", "caracciolo"]
TaskName = Literal["trajectory", "path"]


@dataclass(frozen=True)
class CommonPhysicalParameters:
    mass: float
    yaw_inertia: float
    wheelbase: float
    track_width: float
    wheel_radius: float
    torque_gain: float
    resistance: float
    inductance: float
    back_emf_gear: float
    voltage_limit: float = 24.0


@dataclass(frozen=True)
class CommonReference:
    q: Array
    q_jerk: Array
    v: float
    omega: float
    a: float
    alpha: float


@dataclass
class RunLog:
    controller: str
    task: str
    time: Array
    pose: Array
    body: Array
    reference_pose: Array
    voltage: Array


@dataclass(frozen=True)
class TaskDefinition:
    name: TaskName
    duration: float
    initial_pose: tuple[float, float, float]


TASKS: dict[TaskName, TaskDefinition] = {
    "trajectory": TaskDefinition("trajectory", 30.0, (-0.20, -0.10, 0.40)),
    "path": TaskDefinition("path", 32.0, (-0.10, -0.10, 0.10)),
}

ZERO_POSE = np.zeros(3)
FIG8_A = 1.3
FIG8_B = 0.8
FIG8_RATE = 0.25
FIG8_RAMP = 4.0
FIG8_INITIAL_RATE_FRACTION = 0.20
PATH_RADIUS = 1.5
PATH_CENTER = np.array([0.0, 1.5])
PATH_DIRECTION = 1.0
PATH_SPEED = 0.30
PATH_RAMP = 4.0
PATH_INITIAL_RATE_FRACTION = 0.20


def common_physical_parameters(plant: TrojnackiPlant) -> CommonPhysicalParameters:
    p = plant.params
    return CommonPhysicalParameters(
        mass=float(p.body.mass),
        yaw_inertia=float(p.body.yaw_inertia),
        wheelbase=float(p.geometry.wheelbase),
        track_width=float(p.geometry.track_width),
        wheel_radius=float(np.mean(p.geometry.wheel_radius)),
        torque_gain=float(p.drive.torque_gain),
        resistance=float(p.drive.resistance),
        inductance=float(p.drive.inductance),
        back_emf_gear=float(p.drive.back_emf * p.drive.gear_ratio),
    )


def caracciolo_model(common: CommonPhysicalParameters) -> CaraccioloReducedTorqueModelBridge:
    base = load_config()
    vehicle = replace(
        base.vehicle,
        mass=common.mass,
        inertia_z=common.yaw_inertia,
        wheelbase=common.wheelbase,
        track_width=common.track_width,
        wheel_radius=common.wheel_radius,
    )
    physical = CaraccioloPhysicalConfig(
        mass=vehicle.mass,
        inertia_z=vehicle.inertia_z,
        a=0.5 * vehicle.wheelbase,
        b=0.5 * vehicle.wheelbase,
        track_half_width=0.5 * vehicle.track_width,
        wheel_radius=vehicle.wheel_radius,
        d0=base.modeling.d0,
    )
    config = replace(base, vehicle=vehicle, physical=physical)
    config.validate()
    return CaraccioloReducedTorqueModelBridge(config)


def unicycle_model_parameters(common: CommonPhysicalParameters) -> PlantParameters:
    base = PlantParameters()
    return replace(base, mass=common.mass, inertia=common.yaw_inertia)


def smooth_rate(t: float, nominal: float, ramp: float, initial_fraction: float) -> tuple[float, float, float]:
    if t >= ramp:
        return float(nominal), 0.0, 0.0
    u = float(np.clip(t / max(ramp, 1.0e-9), 0.0, 1.0))
    h = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    h1 = 30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4
    h2 = 60.0 * u - 180.0 * u**2 + 120.0 * u**3
    fraction = initial_fraction + (1.0 - initial_fraction) * h
    rate = nominal * fraction
    rate_dot = nominal * (1.0 - initial_fraction) * h1 / ramp
    rate_ddot = nominal * (1.0 - initial_fraction) * h2 / ramp**2
    return float(rate), float(rate_dot), float(rate_ddot)


def integrate_progress(t: float, nominal: float, ramp: float, initial_fraction: float) -> float:
    if t >= ramp:
        # Integral of the quintic smoothstep on [0,1] is 1/2.
        ramp_area = nominal * ramp * (initial_fraction + 0.5 * (1.0 - initial_fraction))
        return float(ramp_area + nominal * (t - ramp))
    u = float(np.clip(t / max(ramp, 1.0e-9), 0.0, 1.0))
    integral_h = 2.5 * u**4 - 3.0 * u**5 + u**6
    return float(nominal * ramp * (initial_fraction * u + (1.0 - initial_fraction) * integral_h))


def trajectory_reference(t: float) -> CommonReference:
    rate, rate_dot, rate_ddot = smooth_rate(t, FIG8_RATE, FIG8_RAMP, FIG8_INITIAL_RATE_FRACTION)
    s = integrate_progress(t, FIG8_RATE, FIG8_RAMP, FIG8_INITIAL_RATE_FRACTION)
    x = FIG8_A * math.sin(s)
    y = 0.5 * FIG8_B * math.sin(2.0 * s)
    p1 = np.array([FIG8_A * math.cos(s), FIG8_B * math.cos(2.0 * s)])
    p2 = np.array([-FIG8_A * math.sin(s), -2.0 * FIG8_B * math.sin(2.0 * s)])
    p3 = np.array([-FIG8_A * math.cos(s), -4.0 * FIG8_B * math.cos(2.0 * s)])
    velocity = p1 * rate
    acceleration = p2 * rate**2 + p1 * rate_dot
    jerk = p3 * rate**3 + 3.0 * p2 * rate * rate_dot + p1 * rate_ddot
    speed_sq = max(float(velocity @ velocity), 1.0e-12)
    speed = math.sqrt(speed_sq)
    yaw = math.atan2(float(velocity[1]), float(velocity[0]))
    cross_va = float(velocity[0] * acceleration[1] - velocity[1] * acceleration[0])
    omega = cross_va / speed_sq
    cross_vj = float(velocity[0] * jerk[1] - velocity[1] * jerk[0])
    speed_sq_dot = 2.0 * float(velocity @ acceleration)
    alpha = (cross_vj * speed_sq - cross_va * speed_sq_dot) / max(speed_sq**2, 1.0e-12)
    tangential_acceleration = float(velocity @ acceleration) / max(speed, 1.0e-9)
    q = np.array([x, y, yaw])
    # The Trojnacki computed-torque law requires q jerk.  The planar jerk is
    # analytic; yaw jerk is evaluated with a small centred difference of the
    # analytic alpha only in the reference generator, never inside a controller.
    eps = 1.0e-4
    if t >= eps:
        yaw_jerk = (trajectory_reference_alpha_only(t + eps) - trajectory_reference_alpha_only(t - eps)) / (2.0 * eps)
    else:
        yaw_jerk = (trajectory_reference_alpha_only(t + eps) - alpha) / eps
    q_jerk = np.array([jerk[0], jerk[1], yaw_jerk])
    return CommonReference(q, q_jerk, speed, omega, tangential_acceleration, alpha)


def trajectory_reference_alpha_only(t: float) -> float:
    rate, rate_dot, rate_ddot = smooth_rate(t, FIG8_RATE, FIG8_RAMP, FIG8_INITIAL_RATE_FRACTION)
    s = integrate_progress(t, FIG8_RATE, FIG8_RAMP, FIG8_INITIAL_RATE_FRACTION)
    p1 = np.array([FIG8_A * math.cos(s), FIG8_B * math.cos(2.0 * s)])
    p2 = np.array([-FIG8_A * math.sin(s), -2.0 * FIG8_B * math.sin(2.0 * s)])
    p3 = np.array([-FIG8_A * math.cos(s), -4.0 * FIG8_B * math.cos(2.0 * s)])
    v = p1 * rate
    a = p2 * rate**2 + p1 * rate_dot
    j = p3 * rate**3 + 3.0 * p2 * rate * rate_dot + p1 * rate_ddot
    speed_sq = max(float(v @ v), 1.0e-12)
    cross_va = float(v[0] * a[1] - v[1] * a[0])
    cross_vj = float(v[0] * j[1] - v[1] * j[0])
    speed_sq_dot = 2.0 * float(v @ a)
    return float((cross_vj * speed_sq - cross_va * speed_sq_dot) / max(speed_sq**2, 1.0e-12))


def circle_path_frame(pose: Array) -> PathFrame:
    x, y, theta = map(float, pose[:3])
    dx = x - float(PATH_CENTER[0])
    dy = y - float(PATH_CENTER[1])
    distance = max(math.hypot(dx, dy), 1.0e-9)
    nx = dx / distance
    ny = dy / distance
    tx = -PATH_DIRECTION * ny
    ty = PATH_DIRECTION * nx
    tangent = math.atan2(ty, tx)
    return PathFrame(
        x=float(PATH_CENTER[0] + PATH_RADIUS * nx),
        y=float(PATH_CENTER[1] + PATH_RADIUS * ny),
        theta=tangent,
        curvature=PATH_DIRECTION / PATH_RADIUS,
        cross_track=distance - PATH_RADIUS,
        heading_error=wrap_angle(theta - tangent),
        normal_x=nx,
        normal_y=ny,
        tangent_x=tx,
        tangent_y=ty,
    )


def path_reference(t: float, pose: Array) -> CommonReference:
    frame = circle_path_frame(pose)
    speed, accel, jerk = smooth_rate(t, PATH_SPEED, PATH_RAMP, PATH_INITIAL_RATE_FRACTION)
    omega = speed / PATH_RADIUS * PATH_DIRECTION
    alpha = accel / PATH_RADIUS * PATH_DIRECTION
    yaw_jerk = jerk / PATH_RADIUS * PATH_DIRECTION
    c = math.cos(frame.theta)
    s = math.sin(frame.theta)
    q = np.array([frame.x, frame.y, frame.theta])
    q_jerk = np.array([
        jerk * c - 2.0 * accel * omega * s - speed * alpha * s - speed * omega**2 * c,
        jerk * s + 2.0 * accel * omega * c + speed * alpha * c - speed * omega**2 * s,
        yaw_jerk,
    ])
    return CommonReference(q, q_jerk, speed, omega, accel, alpha)


def common_reference(task: TaskName, t: float, pose: Array) -> CommonReference:
    return trajectory_reference(t) if task == "trajectory" else path_reference(t, pose)


def reduced_reference(ref: CommonReference) -> ReducedReference:
    return ReducedReference(ref.v, ref.omega, ref.a, ref.alpha, float(ref.q[0]), float(ref.q[1]), float(ref.q[2]))


def caracciolo_reference(model: CaraccioloReducedTorqueModelBridge, ref: CommonReference, task: TaskName, t: float):
    if task == "path":
        speed, accel, jerk = smooth_rate(t, PATH_SPEED, PATH_RAMP, PATH_INITIAL_RATE_FRACTION)
        path_data = {
            "path_kind": "circle",
            "tracking_kind": "path",
            "center_x": float(PATH_CENTER[0]),
            "center_y": float(PATH_CENTER[1]),
            "radius": PATH_RADIUS,
            "direction": PATH_DIRECTION,
            "phase": -0.5 * math.pi,
            "speed": PATH_SPEED,
            "lookahead_distance": 0.0,
            "progress": float((math.atan2(float(ref.q[1] - PATH_CENTER[1]), float(ref.q[0] - PATH_CENTER[0])) + 0.5 * math.pi) / PATH_DIRECTION),
            "progress_rate": speed / PATH_RADIUS,
            "progress_accel": accel / PATH_RADIUS,
            "progress_jerk": jerk / PATH_RADIUS,
            "projection_half_window": math.pi,
        }
        mode = "path"
    else:
        path_data = {
            "path_kind": "figure8",
            "tracking_kind": "trajectory",
            "a": FIG8_A,
            "b": FIG8_B,
            "x0": 0.0,
            "y0": 0.0,
            "phase": 0.0,
            "lookahead_distance": 0.0,
        }
        mode = "trajectory"

    return model.make_reference(
        time=t,
        reference_mode=mode,
        x=float(ref.q[0]),
        y=float(ref.q[1]),
        yaw=float(ref.q[2]),
        v_x=float(ref.v),
        omega_z=float(ref.omega),
        a_x=float(ref.a),
        alpha_z=float(ref.alpha),
        jerk_x=float(ref.q_jerk[0] * math.cos(ref.q[2]) + ref.q_jerk[1] * math.sin(ref.q[2])),
        path_data=path_data,
    )


class TrojnackiInverseDriveAdapter:
    """Convert desired wheel torque into motor voltage with Trojnacki's inverse DC-drive model."""

    def __init__(self, common: CommonPhysicalParameters):
        self.p = common
        self._previous_current_reference: Array | None = None

    def reset(self) -> None:
        self._previous_current_reference = None

    def voltage(
        self,
        wheel_torque: Array,
        wheel_speed_reference: Array,
        dt: float,
    ) -> tuple[Array, Array, Array]:
        tau_d = np.asarray(wheel_torque, dtype=float).reshape(4)
        omega_d = np.asarray(wheel_speed_reference, dtype=float).reshape(4)
        dt = max(float(dt), 1.0e-9)

        current_reference = tau_d / max(self.p.torque_gain, 1.0e-12)
        if self._previous_current_reference is None:
            current_reference_dot = np.zeros(4, dtype=float)
        else:
            current_reference_dot = (current_reference - self._previous_current_reference) / dt
        self._previous_current_reference = current_reference.copy()

        voltage_unsaturated = (
            self.p.inductance * current_reference_dot
            + self.p.back_emf_gear * omega_d
            + self.p.resistance * current_reference
        )
        voltage = np.clip(voltage_unsaturated, -self.p.voltage_limit, self.p.voltage_limit)
        return voltage, current_reference, current_reference_dot


def unicycle_two_wheel_matrices(common: CommonPhysicalParameters) -> tuple[Array, Array]:
    """Return the Unicycle body-to-wheel velocity map and its force-dual transpose."""
    r = float(common.wheel_radius)
    half_track = 0.5 * float(common.track_width)
    a_vr = np.array(
        [[1.0 / r, -half_track / r], [1.0 / r, half_track / r]],
        dtype=float,
    )
    return a_vr, a_vr.T


def unicycle_body_to_two_wheel_speed(v: float, omega: float, common: CommonPhysicalParameters) -> Array:
    """Map Unicycle body velocities to left/right wheel speeds."""
    a_vr, _ = unicycle_two_wheel_matrices(common)
    return a_vr @ np.array([float(v), float(omega)], dtype=float)


def symmetric_side_to_four_wheels(left: float, right: float) -> Array:
    """Symmetric minimum-norm allocation from two side efforts to four wheels.

    Trojnacki wheel order is [front-left, front-right, rear-left, rear-right].
    Equal front/rear sharing is not an extra control law: it is the unique
    minimum-Euclidean-norm allocation subject to preserving the total left and
    right side effort.
    """
    return np.array([0.5 * left, 0.5 * right, 0.5 * left, 0.5 * right], dtype=float)


def unicycle_generalized_to_wheel_torque(
    force: float,
    yaw_torque: float,
    common: CommonPhysicalParameters,
) -> Array:
    """Map Unicycle longitudinal force and yaw moment to the four wheel torques."""
    _, force_map = unicycle_two_wheel_matrices(common)
    side_torque = np.linalg.solve(force_map, np.array([float(force), float(yaw_torque)], dtype=float))
    return symmetric_side_to_four_wheels(float(side_torque[0]), float(side_torque[1]))


def unicycle_body_to_wheel_speed_reference(
    v: float,
    omega: float,
    common: CommonPhysicalParameters,
) -> Array:
    """Apply the left/right wheel-speed references to front and rear wheels."""
    left, right = unicycle_body_to_two_wheel_speed(v, omega, common)
    return np.array([left, right, left, right], dtype=float)


def caracciolo_to_wheel_torque(tau: Array) -> Array:
    """Allocate Caracciolo's two side-equivalent torques to four wheels.

    In this project's Caracciolo input map the first torque channel produces
    positive yaw and is the right-side equivalent torque; the second is the
    left-side equivalent torque.  Only the front/rear symmetric allocation is
    added here.
    """
    values = np.asarray(tau, dtype=float).reshape(2)
    total_right = float(values[0])
    total_left = float(values[1])
    return symmetric_side_to_four_wheels(total_left, total_right)


def physical_initial_state(plant: TrojnackiPlant, task: TaskName) -> Array:
    pose = np.array(TASKS[task].initial_pose, dtype=float)
    return plant.pack(pose, np.zeros(3), np.zeros(4), np.zeros(4))


def observe_unicycle(state: Array) -> Array:
    blocks = TrojnackiPlant.unpack(state)
    return np.array([blocks.pose[0], blocks.pose[1], blocks.pose[2], blocks.body_velocity[0], blocks.body_velocity[2]])


def observe_caracciolo(state: Array, d0: float) -> Array:
    blocks = TrojnackiPlant.unpack(state)
    # Projection onto the constrained reduced state.  Actual v_y is deliberately
    # not forced into the model; its incompatibility is logged as v_y+d0*omega.
    return CaraccioloReducedState(
        X=float(blocks.pose[0]),
        Y=float(blocks.pose[1]),
        theta=float(blocks.pose[2]),
        eta1=float(blocks.body_velocity[0]),
        eta2=-float(d0) * float(blocks.body_velocity[2]),
    ).as_vector()


def controller_setup(common: CommonPhysicalParameters):
    uni_model = unicycle_model_parameters(common)
    uni_limits = ControllerLimits(max_v=1.2, max_omega=2.4, max_force=120.0, max_yaw_torque=35.0)
    uni_kg = KinematicGains()
    uni_dg = DynamicGains()

    car_model = caracciolo_model(common)
    car_gains = load_gains_profile(
        default_caracciolo_gains_file(), "computed_torque_caracciolo", None, strict=True
    )
    car_controller = ComputedTorqueCaraccioloController(car_model, car_gains)
    return uni_model, uni_limits, uni_kg, uni_dg, car_model, car_controller


def simulate_shared_plant(controller_name: ControllerName, task: TaskName, *, dt: float) -> RunLog:
    physical = TrojnackiPlant()
    common = common_physical_parameters(physical)
    uni_model, uni_limits, uni_kg, uni_dg, car_model, car_controller = controller_setup(common)
    adapter = TrojnackiInverseDriveAdapter(common)
    state = physical_initial_state(physical, task)
    car_controller.reset()

    duration = TASKS[task].duration
    time = np.arange(0.0, duration + 0.5 * dt, dt)
    n = len(time)
    pose_log = np.zeros((n, 3))
    body_log = np.zeros((n, 3))
    ref_log = np.zeros((n, 3))
    voltage_log = np.zeros((n, 4))

    previous_virtual = Command(0.0, 0.0)
    filtered_acceleration = Command(0.0, 0.0)

    for k, t in enumerate(time):
        blocks = physical.unpack(state)
        pose_log[k] = blocks.pose
        body_log[k] = blocks.body_velocity
        ref = common_reference(task, float(t), blocks.pose)
        ref_log[k] = ref.q
        voltage = np.zeros(4)
        if controller_name == "uniciclo":
            ustate = observe_unicycle(state)
            rref = reduced_reference(ref)
            frame = circle_path_frame(blocks.pose) if task == "path" else None
            control_task = "trajectory_tracking" if task == "trajectory" else "path_following"
            outer_method = "clf"
            virtual = outer_command(
                control_task,
                outer_method,
                ustate,
                rref,
                ZERO_POSE,
                frame,
                circle_path_frame if task == "path" else None,
                PATH_SPEED,
                uni_limits,
                uni_kg,
            )
            if k == 0:
                raw_acc = Command(ref.a, ref.alpha)
            else:
                raw_acc = Command((virtual.first - previous_virtual.first) / dt, (virtual.second - previous_virtual.second) / dt)
            previous_virtual = virtual
            smoothing = 0.16
            filtered_acceleration = Command(
                (1.0 - smoothing) * filtered_acceleration.first + smoothing * raw_acc.first,
                (1.0 - smoothing) * filtered_acceleration.second + smoothing * raw_acc.second,
            )
            torque_result = dynamic_torque(
                controller="computed_torque",
                task=control_task,
                state=ustate,
                reference=rref,
                goal=ZERO_POSE,
                path_function=circle_path_frame if task == "path" else None,
                virtual_command=virtual,
                virtual_acceleration=filtered_acceleration,
                model=uni_model,
                plant=uni_model,
                gains=uni_dg,
                kinematic_gains=uni_kg,
                limits=uni_limits,
                estimates=None,
                dt=dt,
            )
            wheel_tau = unicycle_generalized_to_wheel_torque(
                torque_result.applied.first, torque_result.applied.second, common
            )
            wheel_speed_ref = unicycle_body_to_wheel_speed_reference(
                virtual.first, virtual.second, common
            )
            voltage, _, _ = adapter.voltage(wheel_tau, wheel_speed_ref, dt)

        elif controller_name == "caracciolo":
            cstate = observe_caracciolo(state, car_model.config.physical.d0)
            cref = caracciolo_reference(car_model, ref, task, float(t))
            step = car_controller.update(cstate, cref, dt, float(t))
            wheel_tau = caracciolo_to_wheel_torque(step.torque_cmd)
            wheel_speed_ref = np.asarray(step.wheel_omega_ref, dtype=float).reshape(4)
            voltage, _, _ = adapter.voltage(wheel_tau, wheel_speed_ref, dt)

        voltage_log[k] = voltage
        if k + 1 < n:
            state = physical.rk4(state, voltage, dt)
            if not np.isfinite(state).all():
                raise RuntimeError(f"Non-finite physical state: controller={controller_name}, task={task}, t={t}")

    return RunLog(
        controller=controller_name,
        task=task,
        time=time,
        pose=pose_log,
        body=body_log,
        reference_pose=ref_log,
        voltage=voltage_log,
    )


def wrapped_angle_error(a: Array, b: Array) -> Array:
    return (np.asarray(a)-np.asarray(b)+np.pi)%(2.0*np.pi)-np.pi


def metrics(log: RunLog) -> dict[str,float]:
    pos=np.linalg.norm(log.pose[:,:2]-log.reference_pose[:,:2],axis=1)
    yaw=np.abs(wrapped_angle_error(log.pose[:,2],log.reference_pose[:,2]))
    # Ignore the first two seconds when reporting steady tracking but retain final error separately.
    mask=log.time>=min(2.0,0.2*log.time[-1])
    signed_cross=None
    if log.task=="path":
        signed_cross=np.array([circle_path_frame(q).cross_track for q in log.pose])
        primary=np.abs(signed_cross)
    else:
        primary=pos
    values={
        "position_rmse_m":float(np.sqrt(np.mean(pos[mask]**2))),
        "primary_rmse_m":float(np.sqrt(np.mean(primary[mask]**2))),
        "final_position_error_m":float(pos[-1]),
        "yaw_rmse_rad":float(np.sqrt(np.mean(yaw[mask]**2))),
        "final_yaw_error_rad":float(yaw[-1]),
        "max_voltage_v":float(np.max(np.abs(log.voltage))) if log.voltage.size else 0.0,
        "voltage_saturation_fraction":float(np.mean(np.abs(log.voltage)>=23.999)) if log.voltage.size else 0.0,
    }
    if log.task=="path" and signed_cross is not None:
        steady=log.time>=min(8.0,0.25*log.time[-1])
        values["mean_signed_cross_track_m"]=float(np.mean(signed_cross[steady]))
        values["median_signed_cross_track_m"]=float(np.median(signed_cross[steady]))
        values["median_yaw_rate_rad_s"]=float(np.median(log.body[steady,2]))
        values["requested_path_yaw_rate_rad_s"]=float(PATH_SPEED/PATH_RADIUS*PATH_DIRECTION)
        values["yaw_rate_ratio_obtained_over_requested"]=float(values["median_yaw_rate_rad_s"]/values["requested_path_yaw_rate_rad_s"])
    return values


def plot_comparison(logs: dict[tuple[str, str], RunLog], out: Path) -> None:
    labels = {
        "uniciclo": "CT Uniciclo -> plant Trojnacki",
        "caracciolo": "CT Caracciolo -> plant Trojnacki",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for ax, task in zip(axes, ("trajectory", "path")):
        base = logs[("uniciclo", task)]
        if task == "path":
            phi = np.linspace(0.0, 2.0 * np.pi, 500)
            ax.plot(
                PATH_CENTER[0] + PATH_RADIUS * np.cos(phi),
                PATH_CENTER[1] + PATH_RADIUS * np.sin(phi),
                "--",
                lw=2.2,
                label="Riferimento",
            )
        else:
            ax.plot(base.reference_pose[:, 0], base.reference_pose[:, 1], "--", lw=2.2, label="Riferimento")

        for name in ("uniciclo", "caracciolo"):
            log = logs[(name, task)]
            ax.plot(log.pose[:, 0], log.pose[:, 1], lw=1.8, label=labels[name])

        ax.set_title("Trajectory tracking" if task == "trajectory" else "Path following")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _run_parallel_job(job: tuple[str, str, float]):
    controller, task, dt = job
    return controller, task, simulate_shared_plant(controller, task, dt=dt)


def generate(output_dir: str | Path, *, dt: float = 0.0025, workers: int = 6) -> dict[str, object]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logs: dict[tuple[str, str], RunLog] = {}
    jobs = [(controller, task, dt) for task in ("trajectory", "path") for controller in ("uniciclo", "caracciolo")]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_run_parallel_job, job): job for job in jobs}
        for future in as_completed(futures):
            controller, task, log = future.result()
            logs[(controller, task)] = log
            print(f"{controller:10s} {task}", flush=True)

    plot_comparison(logs, out / "final_comparison.png")
    report = {
        "plant": "Trojnacki physical plant",
        "controllers": ["computed torque Unicycle", "computed torque Caracciolo"],
        "metrics": {
            f"{controller}_{task}": metrics(logs[(controller, task)])
            for task in ("trajectory", "path")
            for controller in ("uniciclo", "caracciolo")
        },
    }
    (out / "final_comparison_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Confronto finale dei computed torque Uniciclo e Caracciolo sul plant Trojnacki.")
    parser.add_argument("--output-dir", default="results/figs")
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    generate(args.output_dir, dt=args.dt, workers=max(1, args.workers))


if __name__ == "__main__":
    main()
