# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Exact wheel-contact and wheel-spin relations for the Trojnacki rover model."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class WheelDynamics:
    """
    Trojnacki - Wheel Dynamics (page 12)

    Paper-faithful transcription of Eq. (20)-(22), (25)-(27).

    This module implements the wheel-contact geometry, friction torque,
    and wheel-spin dynamics exactly as stated in the paper, without clipping,
    smoothing, saturation, regularization.

    Important
    ---------
    - Eq. (22) uses the exact sign function sgn(.).
    - The paper states that sgn(R_omega_0z) may be approximated by
      tanh(k_omega * R_omega_0z), but that approximation is NOT included here,
      because this file is the exact paper-level version.
    - No numerical protections are introduced here.
    """

    def __init__(
        self,
        r_i: Sequence[float],
        b: float,
        I_Wy: float,
        f_r: float,
        mu_k: float,
    ) -> None:
        # Per-wheel geometry plus wheel-level parameters that enter the paper
        # equations for contact patch size, friction torque, and spin dynamics.
        self.r_i = np.asarray(r_i, dtype=float)
        if self.r_i.shape != (4,):
            raise ValueError("r_i must be shape (4,)")

        self.b = float(b)
        self.I_Wy = float(I_Wy)
        self.f_r = float(f_r)
        self.mu_k = float(mu_k)

    # ============================================================
    # Eq. (20)
    # ============================================================

    def eq_20_contact_angle(
        self,
        Delta_r_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (20):
            vartheta_i = arccos((r_i - Delta_r_i) / r_i)

        This angle describes how much of the wheel circumference is engaged by
        the radial compression at the contact patch.
        """
        Delta_r_i = np.asarray(Delta_r_i, dtype=float)
        if Delta_r_i.shape != (4,):
            raise ValueError("Delta_r_i must be shape (4,)")

        return np.arccos((self.r_i - Delta_r_i) / self.r_i)

    def eq_20_contact_length(
        self,
        Delta_r_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (20):
            a_i = 2 * r_i * sin(vartheta_i)

        Once the contact angle is known, this gives the chord-like contact
        length used later to derive the effective contact radius.
        """
        vartheta_i = self.eq_20_contact_angle(Delta_r_i)
        return 2.0 * self.r_i * np.sin(vartheta_i)

    # ============================================================
    # Eq. (21)
    # ============================================================

    def eq_21_contact_radius(
        self,
        a_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (21):
            R_ci = sqrt(a_i^2 + b_i^2) / 4

        In the paper, b_i = b.
        
        `R_ci` is the effective radius used by the next equation to convert a
        vertical friction effect into a yaw/opposing torque at the contact.
        """
        a_i = np.asarray(a_i, dtype=float)
        if a_i.shape != (4,):
            raise ValueError("a_i must be shape (4,)")

        return np.sqrt(a_i**2 + self.b**2) / 4.0

    # ============================================================
    # Eq. (22)
    # ============================================================

    def eq_22_vertical_friction_torque(
        self,
        F_Aiz: Sequence[float],
        R_ci: Sequence[float],
        R_omega_0z: float,
    ) -> np.ndarray:
        """
        Eq. (22):
            R_T_Aiz = -mu_k * R_F_Aiz * R_ci * sgn(R_omega_0z)

        This torque opposes the platform yaw direction through the exact sign
        function prescribed by the paper.
        """
        F_Aiz = np.asarray(F_Aiz, dtype=float)
        R_ci = np.asarray(R_ci, dtype=float)

        if F_Aiz.shape != (4,):
            raise ValueError("F_Aiz must be shape (4,)")
        if R_ci.shape != (4,):
            raise ValueError("R_ci must be shape (4,)")

        return -self.mu_k * F_Aiz * R_ci * np.sign(R_omega_0z)

    # ============================================================
    # Eq. (25)
    # ============================================================

    def eq_25_wheel_spin_dynamics_lhs(
        self,
        epsilon_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (25), left-hand side:
            I_Wy * epsilon_i

        This is the inertial torque associated with wheel angular acceleration.
        """
        epsilon_i = np.asarray(epsilon_i, dtype=float)
        if epsilon_i.shape != (4,):
            raise ValueError("epsilon_i must be shape (4,)")

        return self.I_Wy * epsilon_i

    def eq_25_wheel_spin_dynamics_rhs(
        self,
        tau_i: Sequence[float],
        F_Aix: Sequence[float],
        F_Aiz: Sequence[float],
        omega_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (25), right-hand side:
            tau_i - R_F_Aix * r_i - R_F_Aiz * r_i * f_r * sgn(omega_i)

        The drive torque is reduced by:
        - longitudinal contact force acting through the wheel radius
        - rolling-resistance-like loss proportional to normal load
        """
        tau_i = np.asarray(tau_i, dtype=float)
        F_Aix = np.asarray(F_Aix, dtype=float)
        F_Aiz = np.asarray(F_Aiz, dtype=float)
        omega_i = np.asarray(omega_i, dtype=float)

        if tau_i.shape != (4,):
            raise ValueError("tau_i must be shape (4,)")
        if F_Aix.shape != (4,):
            raise ValueError("F_Aix must be shape (4,)")
        if F_Aiz.shape != (4,):
            raise ValueError("F_Aiz must be shape (4,)")
        if omega_i.shape != (4,):
            raise ValueError("omega_i must be shape (4,)")

        return tau_i - F_Aix * self.r_i - F_Aiz * self.r_i * self.f_r * np.sign(omega_i)

    # ============================================================
    # Eq. (26)
    # ============================================================

    def eq_26_forward_wheel_dynamics(
        self,
        tau_i: Sequence[float],
        F_Aix: Sequence[float],
        F_Aiz: Sequence[float],
        omega_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (26):
            epsilon_i =
                (tau_i - R_F_Aix*r_i - R_F_Aiz*r_i*f_r*sgn(omega_i)) / I_Wy

        This is the explicit forward dynamics: given applied torque and contact
        loads, compute wheel angular acceleration.
        """
        rhs = self.eq_25_wheel_spin_dynamics_rhs(
            tau_i=tau_i,
            F_Aix=F_Aix,
            F_Aiz=F_Aiz,
            omega_i=omega_i,
        )
        return rhs / self.I_Wy

    # ============================================================
    # Eq. (27)
    # ============================================================

    def eq_27_inverse_wheel_dynamics(
        self,
        epsilon_i: Sequence[float],
        F_Aix: Sequence[float],
        F_Aiz: Sequence[float],
        omega_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (27):
            tau_i = I_Wy*epsilon_i + R_F_Aix*r_i + R_F_Aiz*r_i*f_r*sgn(omega_i)

        This is the inverse relation: recover the torque that would be required
        to realize a desired wheel angular acceleration under the current loads.
        """
        epsilon_i = np.asarray(epsilon_i, dtype=float)
        F_Aix = np.asarray(F_Aix, dtype=float)
        F_Aiz = np.asarray(F_Aiz, dtype=float)
        omega_i = np.asarray(omega_i, dtype=float)

        if epsilon_i.shape != (4,):
            raise ValueError("epsilon_i must be shape (4,)")
        if F_Aix.shape != (4,):
            raise ValueError("F_Aix must be shape (4,)")
        if F_Aiz.shape != (4,):
            raise ValueError("F_Aiz must be shape (4,)")
        if omega_i.shape != (4,):
            raise ValueError("omega_i must be shape (4,)")

        return self.I_Wy * epsilon_i + F_Aix * self.r_i + F_Aiz * self.r_i * self.f_r * np.sign(omega_i)

    # ============================================================
    # Convenience wrappers
    # ============================================================

    def contact_geometry(
        self,
        Delta_r_i: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convenience wrapper returning:
            vartheta_i, a_i, R_ci

        using Eq. (20)-(21).

        This groups the purely geometric contact quantities before any torque
        or dynamic effect is computed.
        """
        vartheta_i = self.eq_20_contact_angle(Delta_r_i)
        a_i = 2.0 * self.r_i * np.sin(vartheta_i)
        R_ci = self.eq_21_contact_radius(a_i)
        return vartheta_i, a_i, R_ci

    def wheel_contact_torque(
        self,
        Delta_r_i: Sequence[float],
        F_Aiz: Sequence[float],
        R_omega_0z: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Convenience wrapper returning:
            vartheta_i, a_i, R_ci, R_T_Aiz

        using Eq. (20)-(22).

        This is the full contact-side pipeline: from radial compression to
        contact geometry, then to the associated vertical friction torque.
        """
        vartheta_i, a_i, R_ci = self.contact_geometry(Delta_r_i)
        T_Aiz = self.eq_22_vertical_friction_torque(
            F_Aiz=F_Aiz,
            R_ci=R_ci,
            R_omega_0z=R_omega_0z,
        )
        return vartheta_i, a_i, R_ci, T_Aiz
