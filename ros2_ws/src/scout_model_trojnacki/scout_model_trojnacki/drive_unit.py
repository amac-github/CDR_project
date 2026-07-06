# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Exact Trojnacki drive-unit relations for current, torque, voltage, and power."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class DriveUnit:
    """
    Trojnacki - Drive Unit model (Section 3.3, Eq. 28-30)

    Forward model:
        dI_i/dt = (U_i - k_e*n_d*omega_i - R_d*I_i) / L_d
        tau_i   = eta_d*n_d*k_m*I_i

    Inverse model:
        I_i = tau_di / (eta_d*n_d*k_m)
        U_i = L_d*dI_i/dt + k_e*n_d*omega_id + R_d*I_i

    Electric power:
        p_i = |U_i * I_i|

    Notes
    -----
    - omega_i is the *wheel* angular speed, exactly as in the paper.
    - A few compatibility helper methods are provided because the current
      project code already uses an intermediate "motor speed / motor torque"
      decomposition. Those helpers are clearly marked as auxiliary and are
      NOT paper equations.
    - No clipping, saturation, current limit, dead-zone, or smoothing is
      introduced here.
    """

    def __init__(
        self,
        R_a: float,
        L_a: float,
        k_b: float,
        k_t: float,
        n: float,
        eta_d: float = 1.0,
    ) -> None:
        # -----------------------------------------------------------------
        # Canonical paper symbols
        # -----------------------------------------------------------------
        # These attributes keep the notation used in the Trojnacki equations,
        # even though the constructor receives more common motor-parameter names.
        self.R_d = float(R_a)   # rotor resistance
        self.L_d = float(L_a)   # rotor inductance
        self.k_e = float(k_b)   # back-EMF constant
        self.k_m = float(k_t)   # torque constant
        self.n_d = float(n)     # gear ratio
        self.eta_d = float(eta_d)  # transmission efficiency

        # -----------------------------------------------------------------
        # Backward-compatible aliases used elsewhere in the repo
        # -----------------------------------------------------------------
        self.R_a = self.R_d
        self.L_a = self.L_d
        self.k_b = self.k_e
        self.k_t = self.k_m
        self.n = self.n_d

    # ============================================================
    # Internal utilities
    # ============================================================

    @staticmethod
    def _as_vec4(x: Sequence[float], name: str) -> np.ndarray:
        """Validate a wheel-wise quantity stored as one value per wheel."""

        arr = np.asarray(x, dtype=float)
        if arr.shape != (4,):
            raise ValueError(f"{name} must be shape (4,)")
        return arr

    # ============================================================
    # Eq. (28) - forward model
    # ============================================================

    def eq_28_current_dynamics(
        self,
        u_i: Sequence[float],
        i_i: Sequence[float],
        omega_i: Sequence[float] | None = None,
        omega_mi: Sequence[float] | None = None,
    ) -> np.ndarray:
        """
        Eq. (28):
            dI_i/dt = (U_i - k_e*n_d*omega_i - R_d*I_i) / L_d

        Parameters
        ----------
        u_i : array-like, shape (4,)
            Wheel drive input voltages U_i [V]
        i_i : array-like, shape (4,)
            Rotor currents I_i [A]
        omega_i : array-like, shape (4,), optional
            Wheel angular speeds omega_i [rad/s] (paper-faithful form)
        omega_mi : array-like, shape (4,), optional
            Motor angular speeds [rad/s] (compatibility input only)

        Returns
        -------
        ndarray, shape (4,)
            dI_i/dt

        The three terms in the numerator have the usual electrical meaning:
        - `u_i` drives the current
        - `k_e*n_d*omega` is the back-EMF opposing the applied voltage
        - `R_d*i_i` is the resistive voltage drop
        """
        u_i = self._as_vec4(u_i, "u_i")
        i_i = self._as_vec4(i_i, "i_i")

        # Exactly one speed representation must be provided: wheel speed in the
        # paper-faithful form, or motor speed for compatibility with older code.
        if (omega_i is None) == (omega_mi is None):
            raise ValueError("Provide exactly one of omega_i or omega_mi")

        if omega_i is not None:
            omega_i = self._as_vec4(omega_i, "omega_i")
            back_emf = self.k_e * self.n_d * omega_i
        else:
            omega_mi = self._as_vec4(omega_mi, "omega_mi")
            back_emf = self.k_e * omega_mi

        return (u_i - back_emf - self.R_d * i_i) / self.L_d

    def eq_28_wheel_torque(
        self,
        i_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (28):
            tau_i = eta_d*n_d*k_m*I_i

        Parameters
        ----------
        i_i : array-like, shape (4,)
            Rotor currents I_i [A]

        Returns
        -------
        ndarray, shape (4,)
            Wheel driving torques tau_i [Nm]

        This is the electromechanical conversion layer: current becomes wheel
        torque through motor constant, gear ratio, and drivetrain efficiency.
        """
        i_i = self._as_vec4(i_i, "i_i")
        return self.eta_d * self.n_d * self.k_m * i_i

    # ============================================================
    # Eq. (29) - inverse model
    # ============================================================

    def eq_29_inverse_current(
        self,
        tau_di: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (29):
            I_i = tau_di / (eta_d*n_d*k_m)

        Parameters
        ----------
        tau_di : array-like, shape (4,)
            Desired wheel torques tau_di [Nm]

        Returns
        -------
        ndarray, shape (4,)
            Required rotor currents I_i [A]

        This is the direct algebraic inversion of the torque relation above.
        """
        tau_di = self._as_vec4(tau_di, "tau_di")

        denom = self.eta_d * self.n_d * self.k_m
        if denom == 0.0:
            raise ZeroDivisionError("eta_d * n_d * k_m must be non-zero")

        return tau_di / denom

    def eq_29_inverse_voltage(
        self,
        di_i_dt: Sequence[float],
        i_i: Sequence[float],
        omega_id: Sequence[float] | None = None,
        omega_mid: Sequence[float] | None = None,
    ) -> np.ndarray:
        """
        Eq. (29):
            U_i = L_d*dI_i/dt + k_e*n_d*omega_id + R_d*I_i

        Parameters
        ----------
        di_i_dt : array-like, shape (4,)
            Current derivatives dI_i/dt [A/s]
        i_i : array-like, shape (4,)
            Rotor currents I_i [A]
        omega_id : array-like, shape (4,), optional
            Desired wheel angular speeds omega_id [rad/s]
        omega_mid : array-like, shape (4,), optional
            Desired motor angular speeds [rad/s] (compatibility input only)

        Returns
        -------
        ndarray, shape (4,)
            Required motor voltages U_i [V]

        This is the feedforward voltage needed to realize a desired current
        derivative while compensating both resistive drop and back-EMF.
        """
        di_i_dt = self._as_vec4(di_i_dt, "di_i_dt")
        i_i = self._as_vec4(i_i, "i_i")

        # As in the forward model, exactly one speed representation is allowed.
        if (omega_id is None) == (omega_mid is None):
            raise ValueError("Provide exactly one of omega_id or omega_mid")

        if omega_id is not None:
            omega_id = self._as_vec4(omega_id, "omega_id")
            back_emf = self.k_e * self.n_d * omega_id
        else:
            omega_mid = self._as_vec4(omega_mid, "omega_mid")
            back_emf = self.k_e * omega_mid

        return self.L_d * di_i_dt + back_emf + self.R_d * i_i

    # ============================================================
    # Eq. (30) - electric power
    # ============================================================

    def eq_30_electric_power(
        self,
        u_i: Sequence[float],
        i_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (30):
            p_i = |U_i * I_i|

        Parameters
        ----------
        u_i : array-like, shape (4,)
            Motor input voltages U_i [V]
        i_i : array-like, shape (4,)
            Rotor currents I_i [A]

        Returns
        -------
        ndarray, shape (4,)
            Absolute electric power p_i [W]

        The absolute value makes this a magnitude-style power diagnostic rather
        than a signed convention separating motoring and regeneration.
        """
        u_i = self._as_vec4(u_i, "u_i")
        i_i = self._as_vec4(i_i, "i_i")
        return np.abs(u_i * i_i)

   
