# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Exact Trojnacki kinematic relations for the planar rover model."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


class Kinematics:
    """
    Trojnacki - Kinematics (pages 8-9)

    Paper-faithful transcription of Eq. (1)-(11).

    This module implements the kinematic relations exactly as stated in the
    paper, without clipping, smoothing, saturation
    Important
    ---------
    - The point C appearing in Eq. (5) belongs to the paper's kinematic
      construction and must be passed explicitly to Eq. (5). It must NOT be
      confused with the platform center of mass CM used later in the dynamics.
    - Wheel order is fixed to match the paper's sets:
          0 -> wheel 1 (front-left)
          1 -> wheel 2 (front-right)
          2 -> wheel 3 (back-left)
          3 -> wheel 4 (back-right)
      Therefore, in zero-based indexing:
          Lw = [0, 2], Rw = [1, 3], Fw = [0, 1], Bw = [2, 3].
    """

    WHEEL_ORDER: Tuple[str, str, str, str] = (
        "front_left",
        "front_right",
        "back_left",
        "back_right",
    )

    def __init__(
        self,
        L: float,
        W: float,
        wheel_positions_R: Sequence[Sequence[float]],
        wheel_radii: Sequence[float],
    ) -> None:
        # Geometric platform dimensions and wheel placement expressed in frame {R}.
        self.L = float(L)
        self.W = float(W)
        self.r_Ai = np.asarray(wheel_positions_R, dtype=float)
        self.r_i = np.asarray(wheel_radii, dtype=float)

        if self.r_Ai.shape != (4, 3):
            raise ValueError("wheel_positions_R must be shape (4, 3)")
        if self.r_i.shape != (4,):
            raise ValueError("wheel_radii must be shape (4,)")

        # Paper sets translated to zero-based indexing.
        self.Lw = [0, 2]
        self.Rw = [1, 3]
        self.Fw = [0, 1]
        self.Bw = [2, 3]

    # ============================================================
    # Eq. (1)
    # ============================================================

    @staticmethod
    def eq_01_generalized_velocity_vectors(
        O_v_Rx: float,
        O_v_Ry: float,
        O_omega_0z: float,
        R_v_Rx: float,
        R_v_Ry: float,
        R_omega_0z: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (1): generalized velocity vectors in {O} and {R}.
        """
        O_qdot = np.array([O_v_Rx, O_v_Ry, O_omega_0z], dtype=float)
        R_qdot = np.array([R_v_Rx, R_v_Ry, R_omega_0z], dtype=float)
        return O_qdot, R_qdot

    # ============================================================
    # Eq. (2)-(3)
    # ============================================================

    @staticmethod
    def eq_03_rotation_jacobian(phi_0z: float) -> np.ndarray:
        """
        Eq. (3): O_R_J
        """
        return np.array(
            [
                [np.cos(phi_0z), -np.sin(phi_0z), 0.0],
                [np.sin(phi_0z),  np.cos(phi_0z), 0.0],
                [0.0,             0.0,            1.0],
            ],
            dtype=float,
        )

    def O_qdot(self, R_qdot: Sequence[float], phi_0z: float) -> np.ndarray:
        """
        Eq. (2): O_qdot = O_R_J * R_qdot

        This rotates the generalized planar velocity from the rover/body frame
        {R} into the inertial/world frame {O}.
        """
        R_qdot = np.asarray(R_qdot, dtype=float)
        if R_qdot.shape != (3,):
            raise ValueError("R_qdot must be shape (3,)")
        return self.eq_03_rotation_jacobian(phi_0z) @ R_qdot

    # ============================================================
    # Eq. (4)
    # ============================================================

    def R_v_Ai(self, R_qdot: Sequence[float]) -> np.ndarray:
        """
        Eq. (4): R_v_Ai = R_v_R + R_omega_0 x R_r_Ai

        Each wheel-center velocity is the sum of:
        - the rover translational velocity shared by all wheels
        - the extra contribution induced by yaw rotation around the rover frame origin
        """
        R_qdot = np.asarray(R_qdot, dtype=float)
        if R_qdot.shape != (3,):
            raise ValueError("R_qdot must be shape (3,)")

        v_R = np.array([R_qdot[0], R_qdot[1], 0.0], dtype=float)
        omega_0 = np.array([0.0, 0.0, R_qdot[2]], dtype=float)

        v_A = np.zeros((4, 3), dtype=float)
        for i in range(4):
            v_A[i] = v_R + np.cross(omega_0, self.r_Ai[i])
        return v_A

    # ============================================================
    # Eq. (5)
    # ============================================================

    def eq_05_matrices(
        self,
        x_C: float,
        y_C: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (5): exact matrices as printed in the paper.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Mx, My such that

            [R_v_Alx, R_v_Arx, R_v_Afy, R_v_Aby]^T = Mx @ [R_v_Rx, R_omega_0z]^T
            [R_v_Alx, R_v_Arx, R_v_Afy, R_v_Aby]^T = My @ [R_v_Ry, R_omega_0z]^T

        The paper writes Eq. (5) as two compact matrix relations. This helper
        returns those matrices directly, keeping the algebra visible and easy
        to compare against the published expression.
        """
        x_C = float(x_C)
        y_C = float(y_C)

        Mx = np.array(
            [
                [1.0, -self.W / 2.0],
                [1.0,  self.W / 2.0],
                [0.0,  self.L / 2.0 - x_C],
                [0.0, -self.L / 2.0 - x_C],
            ],
            dtype=float,
        )

        My = np.array(
            [
                [0.0, -self.W / 2.0 + y_C],
                [0.0,  self.W / 2.0 + y_C],
                [1.0,  self.L / 2.0],
                [1.0, -self.L / 2.0],
            ],
            dtype=float,
        )

        return Mx, My

    def eq_05_velocity_matrix_form(
        self,
        R_qdot: Sequence[float],
        x_C: float,
        y_C: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Eq. (5): exact matrix products as printed in the paper.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            lhs_from_x, lhs_from_y where both are vectors ordered as

                [R_v_Alx, R_v_Arx, R_v_Afy, R_v_Aby]^T

            computed respectively as

                lhs_from_x = Mx @ [R_v_Rx, R_omega_0z]^T
                lhs_from_y = My @ [R_v_Ry, R_omega_0z]^T
        """
        R_qdot = np.asarray(R_qdot, dtype=float)
        if R_qdot.shape != (3,):
            raise ValueError("R_qdot must be shape (3,)")

        R_v_Rx = R_qdot[0]
        R_v_Ry = R_qdot[1]
        R_omega_0z = R_qdot[2]

        Mx, My = self.eq_05_matrices(x_C, y_C)

        lhs_from_x = Mx @ np.array([R_v_Rx, R_omega_0z], dtype=float)
        lhs_from_y = My @ np.array([R_v_Ry, R_omega_0z], dtype=float)

        return lhs_from_x, lhs_from_y

    # ============================================================
    # Eq. (6)
    # ============================================================

    def longitudinal_left_right(self, R_qdot: Sequence[float]) -> np.ndarray:
        """
        Eq. (6):
            [R_v_Alx, R_v_Arx]^T =
            [[1, -W/2],
             [1,  W/2]]
            [R_v_Rx, R_omega_0z]^T

        This is the left/right reduction of the longitudinal wheel-center
        velocities: one scalar for the left side, one for the right side.
        """
        R_qdot = np.asarray(R_qdot, dtype=float)
        if R_qdot.shape != (3,):
            raise ValueError("R_qdot must be shape (3,)")

        M = np.array(
            [
                [1.0, -self.W / 2.0],
                [1.0,  self.W / 2.0],
            ],
            dtype=float,
        )
        return M @ np.array([R_qdot[0], R_qdot[2]], dtype=float)

    # ============================================================
    # Eq. (7)
    # ============================================================

    def longitudinal_compact(self, R_qdot: Sequence[float]) -> np.ndarray:
        """
        Eq. (7):
            R_v_Aix = R_v_Rx - R_omega_0z * sgn(R_y_Ai) * W/2

        Compared with Eq. (6), this writes the same longitudinal velocity
        directly wheel-by-wheel. The sign of the wheel lateral coordinate
        selects whether the yaw term belongs to the left or right side.
        """
        R_qdot = np.asarray(R_qdot, dtype=float)
        if R_qdot.shape != (3,):
            raise ValueError("R_qdot must be shape (3,)")

        R_v_Rx = R_qdot[0]
        R_omega_0z = R_qdot[2]

        v_Aix = np.zeros(4, dtype=float)
        for i in range(4):
            R_y_Ai = self.r_Ai[i, 1]
            v_Aix[i] = R_v_Rx - R_omega_0z * np.sign(R_y_Ai) * self.W / 2.0

        return v_Aix

    # ============================================================
    # Eq. (8)-(9)
    # ============================================================

    def R_v_Si(
        self,
        R_v_Ai: Sequence[Sequence[float]],
        omega_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (9):
            R_v_Si = [R_v_Aix - omega_i*r_i, R_v_Aiy, 0]^T

        This is the slip velocity at each wheel-ground contact point: the
        longitudinal component compares the wheel-center forward speed with the
        tangential speed induced by wheel spin.
        """
        R_v_Ai = np.asarray(R_v_Ai, dtype=float)
        omega_i = np.asarray(omega_i, dtype=float)

        if R_v_Ai.shape != (4, 3):
            raise ValueError("R_v_Ai must be shape (4, 3)")
        if omega_i.shape != (4,):
            raise ValueError("omega_i must be shape (4,)")

        R_v_Si = np.zeros((4, 3), dtype=float)
        for i in range(4):
            R_v_Si[i, 0] = R_v_Ai[i, 0] - omega_i[i] * self.r_i[i]
            R_v_Si[i, 1] = R_v_Ai[i, 1]
            R_v_Si[i, 2] = 0.0
        return R_v_Si

    def eq_08_velocity_from_spin_and_slip(
        self,
        omega_i: Sequence[float],
        R_v_Si: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """
        Eq. (8):
            R_v_Ai = [omega_i*r_i + R_v_Six, R_v_Siy, 0]^T

        This is the inverse viewpoint of Eq. (9): if spin and slip velocity are
        known, reconstruct the wheel-center/contact velocity vector.
        """
        omega_i = np.asarray(omega_i, dtype=float)
        R_v_Si = np.asarray(R_v_Si, dtype=float)

        if omega_i.shape != (4,):
            raise ValueError("omega_i must be shape (4,)")
        if R_v_Si.shape != (4, 3):
            raise ValueError("R_v_Si must be shape (4, 3)")

        R_v_Ai = np.zeros((4, 3), dtype=float)
        for i in range(4):
            R_v_Ai[i, 0] = omega_i[i] * self.r_i[i] + R_v_Si[i, 0]
            R_v_Ai[i, 1] = R_v_Si[i, 1]
            R_v_Ai[i, 2] = 0.0
        return R_v_Ai

    # ============================================================
    # Eq. (10)
    # ============================================================

    def lambda_i(
        self,
        R_v_Ai: Sequence[Sequence[float]],
        omega_i: Sequence[float],
    ) -> np.ndarray:
        """
        Eq. (10):
            lambda_i = 0
                if max(|R_v_Aix|, |omega_i*r_i|) = 0

            lambda_i = -R_v_Six / max(|R_v_Aix|, |omega_i*r_i|)
                otherwise

        The denominator follows the paper literally: it normalizes slip using
        whichever longitudinal speed scale is larger between ground speed and
        wheel tangential speed.
        """
        R_v_Ai = np.asarray(R_v_Ai, dtype=float)
        omega_i = np.asarray(omega_i, dtype=float)

        if R_v_Ai.shape != (4, 3):
            raise ValueError("R_v_Ai must be shape (4, 3)")
        if omega_i.shape != (4,):
            raise ValueError("omega_i must be shape (4,)")

        lambda_i = np.zeros(4, dtype=float)
        R_v_Si = self.R_v_Si(R_v_Ai, omega_i)

        for i in range(4):
            denom = max(abs(R_v_Ai[i, 0]), abs(omega_i[i] * self.r_i[i]))
            if denom == 0.0:
                lambda_i[i] = 0.0
            else:
                lambda_i[i] = -R_v_Si[i, 0] / denom

        return lambda_i

    # ============================================================
    # Eq. (11)
    # ============================================================

    @staticmethod
    def alpha_i(R_v_Ai: Sequence[Sequence[float]]) -> np.ndarray:
        """
        Eq. (11):
            alpha_i = 0                                  if |R_v_Aiy| = 0
            alpha_i = arctan2(R_v_Aiy, |R_v_Aix|)        otherwise

        The absolute value in the denominator is intentional and comes from the
        paper: slip-angle magnitude is measured against the forward-speed
        magnitude, independently of the sign of longitudinal motion.
        """
        R_v_Ai = np.asarray(R_v_Ai, dtype=float)
        if R_v_Ai.shape != (4, 3):
            raise ValueError("R_v_Ai must be shape (4, 3)")

        alpha_i = np.zeros(4, dtype=float)
        for i in range(4):
            R_v_Aix = R_v_Ai[i, 0]
            R_v_Aiy = R_v_Ai[i, 1]

            if abs(R_v_Aiy) == 0.0:
                alpha_i[i] = 0.0
            else:
                alpha_i[i] = np.arctan2(R_v_Aiy, abs(R_v_Aix))

        return alpha_i
