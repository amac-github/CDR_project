# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Exact Dugoff tire-model relations used by the Trojnacki rover model."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class Dugoff:
    """
    Trojnacki - Dugoff tire model (page 11)

    Paper-faithful transcription of Eq. (16)-(19).

    This module implements the Dugoff relations exactly as stated in the
    paper, without clipping, smoothing, saturation, or regularization.

    Important
    ---------
    - This is the exact paper-level implementation.
    - No numerical protections are introduced here.
    - Singular cases are not regularized here; they must be handled later,
      explicitly, in a separate simulation-safe layer if needed.
    """

    def __init__(
        self,
        C_a: float,
        C_b: float,
        mu_0: float,
        A_s: float,
    ) -> None:
        # Tire parameters are stored using the same symbols that appear in the
        # Dugoff equations reported in the paper.
        self.C_a = float(C_a)
        self.C_b = float(C_b)
        self.mu_0 = float(mu_0)
        self.A_s = float(A_s)

    # ============================================================
    # Eq. (18)
    # ============================================================

    def eq_18_friction_and_slip_speed(
        self,
        lambda_i: Sequence[float],
        alpha_i: Sequence[float],
        v_Aix: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (18):
            mu_i = mu_0 * (1 - A_s * V_Si)
            V_Si = R_v_Aix * sqrt(lambda_i^2 + tan^2(alpha_i))

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            mu_i, V_Si

        `V_Si` is the combined slip-speed magnitude used by the model to reduce
        the local friction bound from its nominal value `mu_0` to the
        slip-dependent value `mu_i`.
        """
        lambda_i = np.asarray(lambda_i, dtype=float)
        alpha_i = np.asarray(alpha_i, dtype=float)
        v_Aix = np.asarray(v_Aix, dtype=float)

        if lambda_i.shape != (4,):
            raise ValueError("lambda_i must be shape (4,)")
        if alpha_i.shape != (4,):
            raise ValueError("alpha_i must be shape (4,)")
        if v_Aix.shape != (4,):
            raise ValueError("v_Aix must be shape (4,)")

        tan_alpha = np.tan(alpha_i)
        V_Si = v_Aix * np.sqrt(lambda_i**2 + tan_alpha**2)
        mu_i = self.mu_0 * (1.0 - self.A_s * V_Si)

        return mu_i, V_Si

    # ============================================================
    # Eq. (17)
    # ============================================================

    def eq_17_z_i(
        self,
        lambda_i: Sequence[float],
        alpha_i: Sequence[float],
        F_Aiz: Sequence[float],
        mu_i: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (17):
            f(z_i) = z_i (2 - z_i)    if z_i < 1
                   = 1                otherwise

            z_i = mu_i * F_Aiz * (1 - lambda_i)
                  / (2 * sqrt((C_a*lambda_i)^2 + (C_b*tan(alpha_i))^2))

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            z_i, f_z

        `z_i` is the Dugoff loading/saturation variable. The auxiliary factor
        `f_z` is the piecewise scaling that keeps the tire in the linear region
        for `z_i < 1` and saturates it for `z_i >= 1`.
        """
        lambda_i = np.asarray(lambda_i, dtype=float)
        alpha_i = np.asarray(alpha_i, dtype=float)
        F_Aiz = np.asarray(F_Aiz, dtype=float)
        mu_i = np.asarray(mu_i, dtype=float)

        if lambda_i.shape != (4,):
            raise ValueError("lambda_i must be shape (4,)")
        if alpha_i.shape != (4,):
            raise ValueError("alpha_i must be shape (4,)")
        if F_Aiz.shape != (4,):
            raise ValueError("F_Aiz must be shape (4,)")
        if mu_i.shape != (4,):
            raise ValueError("mu_i must be shape (4,)")

        tan_alpha = np.tan(alpha_i)

        z_i = (
            mu_i
            * F_Aiz
            * (1.0 - lambda_i)
            / (
                2.0
                * np.sqrt(
                    (self.C_a * lambda_i) ** 2
                    + (self.C_b * tan_alpha) ** 2
                )
            )
        )

        f_z = np.where(z_i < 1.0, z_i * (2.0 - z_i), 1.0)

        return z_i, f_z

    # ============================================================
    # Eq. (16)
    # ============================================================

    def eq_16_tangential_forces(
        self,
        lambda_i: Sequence[float],
        alpha_i: Sequence[float],
        f_z: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (16):
            R_F_Aix = (C_a * lambda_i / (1 - lambda_i)) * f(z_i)
            R_F_Aiy = -(C_b * tan(alpha_i) / (1 - lambda_i)) * f(z_i)

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            F_Aix, F_Aiy

        This is the force-production step: once slip and the Dugoff saturation
        factor are known, compute longitudinal and lateral tangential forces at
        each wheel contact patch.
        """
        lambda_i = np.asarray(lambda_i, dtype=float)
        alpha_i = np.asarray(alpha_i, dtype=float)
        f_z = np.asarray(f_z, dtype=float)

        if lambda_i.shape != (4,):
            raise ValueError("lambda_i must be shape (4,)")
        if alpha_i.shape != (4,):
            raise ValueError("alpha_i must be shape (4,)")
        if f_z.shape != (4,):
            raise ValueError("f_z must be shape (4,)")

        tan_alpha = np.tan(alpha_i)

        F_Aix = (self.C_a * lambda_i / (1.0 - lambda_i)) * f_z
        F_Aiy = -(self.C_b * tan_alpha / (1.0 - lambda_i)) * f_z

        return F_Aix, F_Aiy

    # ============================================================
    # Eq. (19)
    # ============================================================

    def eq_19_adhesion_coefficients(
        self,
        F_Aix: Sequence[float],
        F_Aiy: Sequence[float],
        F_Aiz: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (19):
            mu_ix = R_F_Aix / R_F_Aiz
            mu_iy = R_F_Aiy / R_F_Aiz

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            mu_ix, mu_iy

        These are normalized tangential-force components, obtained by dividing
        each contact force by the corresponding normal load.
        """
        F_Aix = np.asarray(F_Aix, dtype=float)
        F_Aiy = np.asarray(F_Aiy, dtype=float)
        F_Aiz = np.asarray(F_Aiz, dtype=float)

        if F_Aix.shape != (4,):
            raise ValueError("F_Aix must be shape (4,)")
        if F_Aiy.shape != (4,):
            raise ValueError("F_Aiy must be shape (4,)")
        if F_Aiz.shape != (4,):
            raise ValueError("F_Aiz must be shape (4,)")

        mu_ix = F_Aix / F_Aiz
        mu_iy = F_Aiy / F_Aiz

        return mu_ix, mu_iy

    # ============================================================
    # Convenience wrapper for Eq. (16)-(19)
    # ============================================================

    def compute_forces(
        self,
        lambda_i: Sequence[float],
        alpha_i: Sequence[float],
        F_Aiz: Sequence[float],
        v_Aix: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Convenience wrapper returning:
            F_Aix, F_Aiy, mu_ix, mu_iy

        using Eq. (18) -> Eq. (17) -> Eq. (16) -> Eq. (19).

        This matches the natural causal flow of the Dugoff model:
        1. compute slip-speed-dependent friction availability
        2. compute the saturation variable and its scaling
        3. compute tangential forces
        4. normalize by normal load if adhesion coefficients are needed
        """
        mu_i, _ = self.eq_18_friction_and_slip_speed(
            lambda_i=lambda_i,
            alpha_i=alpha_i,
            v_Aix=v_Aix,
        )

        _, f_z = self.eq_17_z_i(
            lambda_i=lambda_i,
            alpha_i=alpha_i,
            F_Aiz=F_Aiz,
            mu_i=mu_i,
        )

        F_Aix, F_Aiy = self.eq_16_tangential_forces(
            lambda_i=lambda_i,
            alpha_i=alpha_i,
            f_z=f_z,
        )

        mu_ix, mu_iy = self.eq_19_adhesion_coefficients(
            F_Aix=F_Aix,
            F_Aiy=F_Aiy,
            F_Aiz=F_Aiz,
        )

        return F_Aix, F_Aiy, mu_ix, mu_iy
