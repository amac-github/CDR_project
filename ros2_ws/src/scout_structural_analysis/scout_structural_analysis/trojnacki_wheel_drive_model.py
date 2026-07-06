# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Reduced Trojnacki wheel-drive model used by structural-analysis routines.

This file isolates a very small subsystem from the full Trojnacki rover model:

- armature current `i`;
- wheel angular speed `omega`.

The goal is not high-fidelity closed-loop simulation of the whole rover, but a
clean 2-state, 2-input model whose structural properties can be studied
directly.
"""

from dataclasses import dataclass

import numpy as np

from scout_model_trojnacki import load_parameter_dict


# Internal parameter order used by the structural-identification helpers.
TROJNACKI_WHEEL_DRIVE_PARAMETER_NAMES = ("R_d", "k_e*n_d")


@dataclass(frozen=True)
class _ArrayState:
    """Minimal state wrapper matching the `.as_vector()` convention used elsewhere."""

    vector: np.ndarray

    def as_vector(self) -> np.ndarray:
        """Return a defensive copy of the underlying state vector."""
        return np.asarray(self.vector, dtype=float).copy()


@dataclass(frozen=True)
class TrojnackiWheelDriveNominalParameters:
    """Physical/operating parameters of the reduced wheel-drive subsystem.

    Fields:

    - `R_d`: armature resistance;
    - `L_d`: armature inductance;
    - `kappa`: aggregated back-EMF term `k_e * n_d`;
    - `supply_voltage_nominal`: nominal supply level from the project config;
    - `wheel_omega_no_load`: no-load wheel speed used in reports/checks;
    - `stall_current`: nominal-voltage stall current used in reports/checks.
    """

    R_d: float
    L_d: float
    kappa: float
    supply_voltage_nominal: float
    wheel_omega_no_load: float
    stall_current: float


def trojnacki_wheel_drive_nominal_parameters(
    parameter_path: str | None = None,
) -> TrojnackiWheelDriveNominalParameters:
    """Load the nominal reduced wheel-drive parameters from the Trojnacki YAML."""

    parameters = load_parameter_dict(parameter_path)
    drive_unit = parameters["drive_unit"]
    operating_limits = parameters["operating_limits"]
    return TrojnackiWheelDriveNominalParameters(
        R_d=float(drive_unit["R_a_ohm"]),
        L_d=float(drive_unit["L_a_H"]),
        # The structural model uses the aggregated electrical coefficient
        # `kappa = k_e * n_d` as one identifiable parameter channel.
        kappa=float(drive_unit["k_b_V_s_per_rad"]) * float(drive_unit["n"]),
        supply_voltage_nominal=float(operating_limits["supply_voltage_nominal_V"]),
        wheel_omega_no_load=float(operating_limits["wheel_omega_no_load_radps_from_datasheet"]),
        stall_current=float(operating_limits["stall_current_A_at_nominal_voltage"]),
    )


def trojnacki_wheel_drive_true_theta(parameter_path: str | None = None) -> np.ndarray:
    """Return the true parameter vector used by local-identifiability routines."""
    params = trojnacki_wheel_drive_nominal_parameters(parameter_path)
    return np.array([params.R_d, params.kappa], dtype=float)


def trojnacki_wheel_drive_parameter_names() -> list[str]:
    """Return the public parameter labels of the reduced wheel-drive model."""
    return list(TROJNACKI_WHEEL_DRIVE_PARAMETER_NAMES)


def trojnacki_zero_input() -> np.ndarray:
    """Return the zero input `[0, 0] = [voltage, omega_dot_cmd]`."""
    return np.zeros(2, dtype=float)


class TrojnackiWheelDriveModel:
    """
    Reduced wheel-drive subsystem used for structural analysis.

    State:
        x = [i, omega]

    Input:
        u = [voltage, omega_dot_cmd]

    Dynamics:
        i_dot     = (voltage - R_d*i - (k_e*n_d)*omega) / L_d
        omega_dot = omega_dot_cmd

    The second channel is an exogenous wheel-speed excitation input that stands
    in for the outer-loop virtual control/contact layer. This keeps the
    structural analysis on the electrically parameterized wheel-drive subsystem
    instead of the full underactuated Trojnacki plant.
    """

    def __init__(self, parameter_path: str | None = None) -> None:
        """Load the nominal parameter set used by the reduced structural model."""
        self.parameters = trojnacki_wheel_drive_nominal_parameters(parameter_path)

    def state_dimension(self) -> int:
        """Return the state dimension: current and wheel speed."""
        return 2

    def input_dimension(self) -> int:
        """Return the input dimension: voltage and exogenous speed excitation."""
        return 2

    def default_state(self) -> _ArrayState:
        """Return the default operating state used by structural helpers."""
        return _ArrayState(np.zeros(2, dtype=float))

    def derivative(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Evaluate the reduced wheel-drive dynamics.

        The first equation is the standard armature current dynamics.
        The second equation is not derived from the full rover contact model
        here: it is treated as an exogenous wheel-acceleration command so the
        structural analysis can focus on the electrical parameterization.
        """
        state = np.asarray(x, dtype=float).reshape(-1)
        command = np.asarray(u, dtype=float).reshape(-1)
        if state.shape[0] != 2:
            raise ValueError("Trojnacki wheel-drive state must have 2 elements")
        if command.shape[0] != 2:
            raise ValueError("Trojnacki wheel-drive input must have 2 elements")

        current = float(state[0])
        omega = float(state[1])
        voltage = float(command[0])
        omega_dot_cmd = float(command[1])
        params = self.parameters
        return np.array(
            [
                # Armature current dynamics with resistive drop and back-EMF.
                (voltage - params.R_d * current - params.kappa * omega) / params.L_d,
                # Exogenous excitation channel used as a structural-analysis
                # proxy for the outer mechanical/contact layer.
                omega_dot_cmd,
            ],
            dtype=float,
        )

    def drift(self, x: np.ndarray) -> np.ndarray:
        """Return the drift vector field, i.e. the dynamics at zero input."""
        return self.derivative(x, trojnacki_zero_input())

    def linearization_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact `(A, B)` matrices of the reduced linear model.

        Since this subsystem is already affine and state-linear in `(i, omega)`,
        the linearization is exact, not only local.
        """
        params = self.parameters
        A = np.array(
            [
                # Current dynamics depend linearly on both current and wheel
                # speed through resistance and back-EMF.
                [-params.R_d / params.L_d, -params.kappa / params.L_d],
                # The exogenous `omega_dot_cmd` channel makes `omega_dot`
                # independent of the current state in this reduced model.
                [0.0, 0.0],
            ],
            dtype=float,
        )
        B = np.array(
            [
                # Voltage acts on current through the electrical inductance.
                [1.0 / params.L_d, 0.0],
                # The second input is directly the wheel-speed derivative.
                [0.0, 1.0],
            ],
            dtype=float,
        )
        return A, B
