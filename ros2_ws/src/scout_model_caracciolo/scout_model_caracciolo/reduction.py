# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Reduced constrained dynamics for the Caracciolo model.

This module contains the compact planar model that sits underneath both
Caracciolo branches:

- the exact reduced dynamics in pseudo-velocity coordinates;
- the kinematic admissibility map imposed by the nonholonomic constraint;
- the constrained mass/input/bias terms;
- explicit torque maps and linear regressors useful for control and
  identification;
- a simple reduced terrain-disturbance model.

Conceptually, this is the lowest-level "mechanics" layer of the Caracciolo
implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scout_model_caracciolo.config import CaraccioloConfig, load_config
from scout_model_caracciolo.state import CaraccioloReducedState, CaraccioloState


@dataclass(frozen=True)
class TerrainDisturbance:
    """Reduced disturbance expressed in the constrained body model.

    Components:

    - `R_x`: longitudinal resistive force;
    - `F_y`: lateral disturbance force;
    - `M_r`: yaw resisting moment.
    """

    R_x: float = 0.0
    F_y: float = 0.0
    M_r: float = 0.0

    def as_vector(self, theta: float) -> np.ndarray:
        """Rotate the reduced disturbance into world-frame generalized-force form."""
        return np.array(
            [
                self.R_x * np.cos(theta) - self.F_y * np.sin(theta),
                self.R_x * np.sin(theta) + self.F_y * np.cos(theta),
                self.M_r,
            ],
            dtype=float,
        )


def _config(config: CaraccioloConfig | None) -> CaraccioloConfig:
    """Return an explicit configuration, loading defaults if needed."""
    return load_config() if config is None else config


def _reduced_state(state: CaraccioloReducedState | CaraccioloState | np.ndarray) -> CaraccioloReducedState:
    """Normalize any accepted state representation into the reduced 5-state view."""
    if isinstance(state, CaraccioloReducedState):
        return state
    if isinstance(state, CaraccioloState):
        return state.reduced
    arr = np.asarray(state, dtype=float).reshape(-1)
    if arr.shape[0] == 5:
        return CaraccioloReducedState.from_vector(arr)
    if arr.shape[0] == 6:
        return CaraccioloState.from_vector(arr).reduced
    raise ValueError("state must be either a reduced 5-vector or an extended 6-vector")


def mass_matrix(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the full planar generalized mass matrix `M(q)`."""
    cfg = _config(config)
    return np.diag([cfg.physical.mass, cfg.physical.mass, cfg.physical.inertia_z]).astype(float)


def input_matrix(theta: float, config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the wheel-torque input matrix `E(q)`.

    This maps left/right wheel torques into planar generalized forces.
    """
    cfg = _config(config)
    r = cfg.physical.wheel_radius
    t = cfg.physical.track_half_width
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array(
        [
            [c / r, c / r],
            [s / r, s / r],
            [t / r, -t / r],
        ],
        dtype=float,
    )


def constraint_matrix(theta: float, config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the Pfaffian nonholonomic constraint row `A(q)`."""
    cfg = _config(config)
    return np.array([[-np.sin(theta), np.cos(theta), cfg.physical.d0]], dtype=float)


def admissibility_matrix(theta: float, config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the admissibility map `S(q)` from pseudo-velocities to `q_dot`.

    The reduced coordinates are `nu = [eta1, eta2]`, and admissible
    generalized velocities satisfy:

        q_dot = S(q) nu

    with `A(q) S(q) = 0`.
    """
    cfg = _config(config)
    c = np.cos(theta)
    s = np.sin(theta)
    d0 = cfg.physical.d0
    return np.array(
        [
            [c, -s],
            [s, c],
            [0.0, -1.0 / d0],
        ],
        dtype=float,
    )


def admissible_generalized_velocity(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the generalized velocity `q_dot` induced by `[eta1, eta2]`."""
    state = _reduced_state(state)
    return admissibility_matrix(state.theta, config) @ state.pseudovelocity


def admissibility_matrix_dot(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the time derivative `S_dot(q, q_dot)` of the admissibility map."""
    state = _reduced_state(state)
    theta = state.theta
    eta2 = state.eta2
    d0 = _config(config).physical.d0
    theta_dot = -eta2 / d0
    c = np.cos(theta)
    s = np.sin(theta)
    return theta_dot * np.array(
        [
            [-s, -c],
            [c, -s],
            [0.0, 0.0],
        ],
        dtype=float,
    )


def reduced_dynamics(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    tau: np.ndarray,
    disturbance: TerrainDisturbance | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Solve the constrained reduced dynamics for `nu_dot = [eta1_dot, eta2_dot]`.

    This is the compact equation:

        M_c nu_dot = B_c tau - h_c
    """
    state = _reduced_state(state)
    tau = np.asarray(tau, dtype=float).reshape(-1)
    if tau.shape[0] != 2:
        raise ValueError("tau must contain exactly two elements")
    Mc, Bc, h_c = constrained_dynamics_components(state, disturbance=disturbance, config=config)
    return np.linalg.solve(Mc, Bc @ tau - h_c)


def constrained_mass_matrix(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the constrained mass matrix `M_c = S^T M S`."""
    state = _reduced_state(state)
    cfg = _config(config)
    S = admissibility_matrix(state.theta, cfg)
    M = mass_matrix(cfg)
    return S.T @ M @ S


def constrained_input_matrix(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the constrained input matrix `B_c = S^T E`."""
    state = _reduced_state(state)
    cfg = _config(config)
    S = admissibility_matrix(state.theta, cfg)
    E = input_matrix(state.theta, cfg)
    return S.T @ E


def constrained_bias_vector(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    disturbance: TerrainDisturbance | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the constrained bias term `h_c`.

    This collects:

    - the geometric term `S^T M S_dot nu`;
    - the projected disturbance contribution `S^T c`.
    """
    state = _reduced_state(state)
    cfg = _config(config)
    disturbance = TerrainDisturbance() if disturbance is None else disturbance
    S = admissibility_matrix(state.theta, cfg)
    M = mass_matrix(cfg)
    S_dot = admissibility_matrix_dot(state, cfg)
    c_vec = disturbance.as_vector(state.theta)
    eta = state.pseudovelocity
    return S.T @ M @ S_dot @ eta + S.T @ c_vec


def constrained_dynamics_components(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    disturbance: TerrainDisturbance | None = None,
    config: CaraccioloConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the triplet `(M_c, B_c, h_c)` of the constrained model."""
    state = _reduced_state(state)
    disturbance = TerrainDisturbance() if disturbance is None else disturbance
    Mc = constrained_mass_matrix(state, config)
    Bc = constrained_input_matrix(state, config)
    h_c = constrained_bias_vector(state, disturbance=disturbance, config=config)
    return Mc, Bc, h_c


def reduced_inertial_parameter_vector(config: CaraccioloConfig | None = None) -> np.ndarray:
    """Return the minimal reduced inertial parameters `[m, J_c]`.

    The constrained Caracciolo dynamics can be written in terms of the two
    reduced inertial parameters

        pi = [m, J_c],   J_c = m + I_z / d0^2 .

    These are the natural parameters for computed-torque and adaptive designs
    on the reduced constrained model.
    """

    cfg = _config(config)
    d0 = float(cfg.physical.d0)
    return np.array(
        [
            float(cfg.physical.mass),
            float(cfg.physical.mass + cfg.physical.inertia_z / (d0 * d0)),
        ],
        dtype=float,
    )


def reduced_terrain_parameter_vector(
    *,
    mass: float,
    terrain_mu: float,
    terrain_f_r: float,
) -> np.ndarray:
    """Return the reduced terrain parameter vector `[k_mu, k_fr]`."""
    return np.array(
        [
            float(mass) * float(terrain_mu),
            float(mass) * float(terrain_f_r),
        ],
        dtype=float,
    )


def reduced_extended_parameter_vector(
    config: CaraccioloConfig | None = None,
    *,
    terrain_mu: float = 0.0,
    terrain_f_r: float = 0.0,
) -> np.ndarray:
    """Concatenate inertial and terrain reduced parameters into one vector."""
    cfg = _config(config)
    inertial = reduced_inertial_parameter_vector(cfg)
    terrain = reduced_terrain_parameter_vector(
        mass=cfg.physical.mass,
        terrain_mu=terrain_mu,
        terrain_f_r=terrain_f_r,
    )
    return np.concatenate([inertial, terrain], dtype=float)


def constrained_inertial_regressor(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the reduced constrained-force regressor `Y_c(state, u)`.

    With zero terrain disturbance, the constrained dynamics satisfy

        tau_c = Y_c(state, u) * [m, J_c]^T

    where `tau_c = B_c tau` and `u = nu_dot`.
    """

    state = _reduced_state(state)
    cfg = _config(config)
    u = np.asarray(u, dtype=float).reshape(-1)
    if u.shape[0] != 2:
        raise ValueError("u must contain exactly two elements")

    d0 = float(cfg.physical.d0)
    # The first row corresponds to the longitudinal constrained channel, the
    # second to the yaw-related reduced channel.
    return np.array(
        [
            [float(u[0]) + float(state.eta2 * state.eta2) / d0, 0.0],
            [-(float(state.eta1 * state.eta2) / d0), float(u[1])],
        ],
        dtype=float,
    )


def constrained_terrain_regressor(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
    *,
    gravity: float | None = None,
) -> np.ndarray:
    """Return the constrained-force terrain regressor for `[k_mu, k_fr]`.

    The terrain contribution is reparameterized as

        [k_mu, k_fr] = [m * terrain_mu, m * terrain_f_r]

    so the reduced constrained force remains linear in the estimated internal
    parameters even though the original terrain model is bilinear in
    `(m, terrain_mu)` and `(m, terrain_f_r)`.
    """

    state = _reduced_state(state)
    cfg = _config(config)
    g = float(cfg.terrain_nominal.gravity if gravity is None else gravity)
    if g <= 0.0:
        raise ValueError("gravity must be positive")

    x_i, y_i = wheel_contact_velocities(state, cfg)
    a = float(cfg.physical.a)
    b = float(cfg.physical.b)
    t = float(cfg.physical.track_half_width)
    d0 = float(cfg.physical.d0)

    sx1 = np.sign(x_i[0])
    sx2 = np.sign(x_i[1])
    sy1 = np.sign(y_i[0])
    sy3 = np.sign(y_i[2])

    coeff_rx_kfr = 0.5 * g * (sx1 + sx2)
    coeff_fy_kmu = g / (a + b) * (b * sy1 + a * sy3)
    coeff_mr_kmu = g * a * b / (a + b) * (sy1 - sy3)
    coeff_mr_kfr = 0.5 * g * t * (sx2 - sx1)

    # The terrain terms are projected directly into the two constrained
    # channels used by the reduced Caracciolo model.
    return np.array(
        [
            [0.0, coeff_rx_kfr],
            [coeff_fy_kmu - coeff_mr_kmu / d0, -coeff_mr_kfr / d0],
        ],
        dtype=float,
    )


def constrained_extended_regressor(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    config: CaraccioloConfig | None = None,
    *,
    gravity: float | None = None,
) -> np.ndarray:
    """Return the full reduced regressor `[Y_inertial | Y_terrain]`."""
    inertial = constrained_inertial_regressor(state, u, config=config)
    terrain = constrained_terrain_regressor(state, config=config, gravity=gravity)
    return np.concatenate([inertial, terrain], axis=1)


def constrained_force_from_reduced_parameters(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    parameters: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Evaluate the constrained generalized force `tau_c = Y_c * pi`."""

    regressor = constrained_inertial_regressor(state, u, config=config)
    params = np.asarray(parameters, dtype=float).reshape(-1)
    if params.shape[0] != 2:
        raise ValueError("parameters must contain exactly two elements [m, J_c]")
    return regressor @ params


def wheel_torques_from_reduced_parameters(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    parameters: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Map reduced constrained parameters `[m, J_c]` to wheel torques."""

    tau_c = constrained_force_from_reduced_parameters(state, u, parameters, config=config)
    Bc = constrained_input_matrix(state, config=config)
    return np.linalg.solve(Bc, tau_c)


def wheel_contact_velocities(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    config: CaraccioloConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return longitudinal/lateral contact-point velocities for the four wheels.

    The output ordering follows the rover convention:

    `[front_left, front_right, rear_left, rear_right]`
    """
    state = _reduced_state(state)
    cfg = _config(config)
    x_dot = state.eta1
    y_dot = state.eta2
    theta_dot = -state.eta2 / cfg.physical.d0
    a = cfg.physical.a
    b = cfg.physical.b
    t = cfg.physical.track_half_width

    x_i = np.array(
        [
            x_dot - t * theta_dot,
            x_dot + t * theta_dot,
            x_dot + t * theta_dot,
            x_dot - t * theta_dot,
        ],
        dtype=float,
    )
    # Front wheels use `+a * theta_dot`, rear wheels use `-b * theta_dot`
    # because their longitudinal positions relative to the chassis center differ
    # in sign.
    y_i = np.array(
        [
            y_dot + a * theta_dot,
            y_dot + a * theta_dot,
            y_dot - b * theta_dot,
            y_dot - b * theta_dot,
        ],
        dtype=float,
    )
    return x_i, y_i


def terrain_disturbance_from_state(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    mu: float,
    f_r: float,
    gravity: float | None = None,
    config: CaraccioloConfig | None = None,
) -> TerrainDisturbance:
    """Build the reduced terrain disturbance from wheel contact velocity signs.

    This is a deliberately compact model:

    - rolling resistance contributes a longitudinal resisting force `R_x`;
    - lateral Coulomb-like terms contribute `F_y`;
    - both effects generate a yaw moment `M_r`.
    """
    state = _reduced_state(state)
    cfg = _config(config)
    gravity_value = float(cfg.terrain_nominal.gravity if gravity is None else gravity)
    if mu < 0.0 or f_r < 0.0 or gravity_value <= 0.0:
        raise ValueError("mu, f_r and gravity must define a valid terrain model")

    x_i, y_i = wheel_contact_velocities(state, cfg)
    m = cfg.physical.mass
    a = cfg.physical.a
    b = cfg.physical.b
    t = cfg.physical.track_half_width

    sx1 = np.sign(x_i[0])
    sx2 = np.sign(x_i[1])
    sy1 = np.sign(y_i[0])
    sy3 = np.sign(y_i[2])

    # The disturbance model follows the reduced Caracciolo derivation and uses
    # only sign information from the contact velocities, not their magnitude.
    R_x = f_r * 0.5 * m * gravity_value * (sx1 + sx2)
    F_y = mu * m * gravity_value / (a + b) * (b * sy1 + a * sy3)
    M_r = (mu * a * b * m * gravity_value / (a + b)) * (sy1 - sy3) + (f_r * t * m * gravity_value / 2.0) * (sx2 - sx1)
    return TerrainDisturbance(R_x=float(R_x), F_y=float(F_y), M_r=float(M_r))


def static_feedback_torques_general(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    disturbance: TerrainDisturbance | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Compute wheel torques from the reduced model by solving the general equation.

    This is the matrix-based version:

        tau = B_c^{-1} (M_c u + h_c)
    """
    state = _reduced_state(state)
    u = np.asarray(u, dtype=float).reshape(-1)
    if u.shape[0] != 2:
        raise ValueError("u must contain exactly two elements")
    Mc, Bc, h_c = constrained_dynamics_components(state, disturbance=disturbance, config=config)
    return np.linalg.solve(Bc, Mc @ u + h_c)


def static_feedback_torques_explicit(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    disturbance: TerrainDisturbance | None = None,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Compute wheel torques from the explicit closed-form Caracciolo formula.

    This is the hand-simplified version of the same map implemented in
    `static_feedback_torques_general()`.
    """
    state = _reduced_state(state)
    cfg = _config(config)
    disturbance = TerrainDisturbance() if disturbance is None else disturbance
    u = np.asarray(u, dtype=float).reshape(-1)
    if u.shape[0] != 2:
        raise ValueError("u must contain exactly two elements")

    m = cfg.physical.mass
    I = cfg.physical.inertia_z
    d0 = cfg.physical.d0
    t = cfg.physical.track_half_width
    r = cfg.physical.wheel_radius
    eta1 = state.eta1
    eta2 = state.eta2
    u1 = float(u[0])
    u2 = float(u[1])
    R_x = disturbance.R_x
    F_y = disturbance.F_y
    M_r = disturbance.M_r

    # `longitudinal` is the reduced force channel aligned with forward motion,
    # while `yaw_channel` is the reduced rotational/lateral channel.
    longitudinal = m * u1 + (m / d0) * eta2 * eta2 + R_x
    yaw_channel = ((m + I / (d0 * d0)) * u2) - (m / d0) * eta1 * eta2 + F_y - (M_r / d0)

    tau1 = -(r * d0 / (2.0 * t)) * yaw_channel + 0.5 * r * longitudinal
    tau2 = +(r * d0 / (2.0 * t)) * yaw_channel + 0.5 * r * longitudinal
    return np.array([tau1, tau2], dtype=float)


def reduced_state_derivative(
    state: CaraccioloReducedState | CaraccioloState | np.ndarray,
    u: np.ndarray,
    config: CaraccioloConfig | None = None,
) -> np.ndarray:
    """Return the derivative of the reduced 5-state Caracciolo model.

    State ordering:

    `[X, Y, theta, eta1, eta2]`

    Input ordering:

    `[u1, u2] = [eta1_dot, eta2_dot]`
    """
    state = _reduced_state(state)
    cfg = _config(config)
    u = np.asarray(u, dtype=float).reshape(-1)
    if u.shape[0] != 2:
        raise ValueError("u must contain exactly two elements")

    return np.array(
        [
            np.cos(state.theta) * state.eta1 - np.sin(state.theta) * state.eta2,
            np.sin(state.theta) * state.eta1 + np.cos(state.theta) * state.eta2,
            -state.eta2 / cfg.physical.d0,
            u[0],
            u[1],
        ],
        dtype=float,
    )
