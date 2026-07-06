# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Steady-state trim utilities for constant-speed constant-curvature Trojnacki motion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from scout_model_trojnacki.model_bridge_trojnacki import TrojnackiModelBridge


@dataclass
class TrojnackiCircleTrimResult:
    """Container for a candidate steady-state circular-motion operating point."""

    v_Rx: float
    v_Ry: float
    omega_z: float
    wheel_omega: np.ndarray
    torque: np.ndarray
    current: np.ndarray
    voltage: np.ndarray
    body_residual: np.ndarray
    wheel_accel_residual: np.ndarray
    current_rate_residual: np.ndarray
    converged: bool
    iterations: int


class TrojnackiCircleTrimSolver:
    """Steady-state trim solver for constant-curvature path motion."""

    def __init__(
        self,
        model: TrojnackiModelBridge,
        *,
        cache_decimals: int = 3,
        fd_rel_step: float = 1.0e-5,
        tol: float = 1.0e-8,
        max_iter: int = 12,
        min_speed_for_trim: float = 0.08,
        min_yaw_rate_for_trim: float = 0.05,
    ) -> None:
        self.model = model
        self.cache_decimals = int(cache_decimals)
        self.fd_rel_step = float(fd_rel_step)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.min_speed_for_trim = float(min_speed_for_trim)
        self.min_yaw_rate_for_trim = float(min_yaw_rate_for_trim)
        self._cache: dict[tuple[float, float], TrojnackiCircleTrimResult] = {}
        self._last_solution: TrojnackiCircleTrimResult | None = None

    def reset(self) -> None:
        """Clear cached trim solutions and the last warm-start candidate."""
        self._cache.clear()
        self._last_solution = None

    def _cache_key(self, v_Rx: float, omega_z: float) -> tuple[float, float]:
        """Quantize the request so nearby trim queries can reuse prior results."""
        decimals = self.cache_decimals
        return (round(float(v_Rx), decimals), round(float(omega_z), decimals))

    def _save_runtime_state(self) -> tuple[np.ndarray | None, float]:
        """Snapshot mutable plant solver state before probing many trim candidates."""
        plant = self.model.plant
        saved_accel = None if plant._last_planar_accel is None else np.asarray(plant._last_planar_accel, dtype=float).copy()
        saved_mu = float(plant._last_lm_mu)
        return saved_accel, saved_mu

    def _restore_runtime_state(self, saved_accel: np.ndarray | None, saved_mu: float) -> None:
        """Restore the plant runtime state after the trim search completes."""
        plant = self.model.plant
        plant._last_planar_accel = None if saved_accel is None else np.asarray(saved_accel, dtype=float).copy()
        plant._last_lm_mu = float(saved_mu)

    def _kinematic_guess(self, v_Rx: float, omega_z: float) -> np.ndarray:
        """Initial guess assuming zero lateral velocity and purely kinematic wheel speeds."""
        wheel_omega, _wheel_alpha = self.model.body_to_wheel_reference(v_Rx, omega_z)
        return np.array([0.0, float(wheel_omega[0]), float(wheel_omega[1])], dtype=float)

    def _project_unknown(self, x: np.ndarray, v_Rx: float, omega_z: float) -> np.ndarray:
        """
        Keep the unknown vector inside a numerically reasonable search box.

        The unknowns are ``[v_Ry, omega_left, omega_right]``.
        """
        x = np.asarray(x, dtype=float).reshape(3).copy()
        wheel_omega_nominal, _wheel_alpha = self.model.body_to_wheel_reference(v_Rx, omega_z)
        wheel_scale = max(float(np.max(np.abs(wheel_omega_nominal))), 1.0)
        vy_limit = max(0.6, 2.0 * abs(float(v_Rx)))
        wheel_limit = 4.0 * wheel_scale + 4.0
        x[0] = float(np.clip(x[0], -vy_limit, vy_limit))
        x[1] = float(np.clip(x[1], -wheel_limit, wheel_limit))
        x[2] = float(np.clip(x[2], -wheel_limit, wheel_limit))
        return x

    def _build_trim_result(
        self,
        v_Rx: float,
        omega_z: float,
        x: np.ndarray,
    ) -> TrojnackiCircleTrimResult:
        """
        Evaluate one trim candidate by turning the unknown vector into a full
        plant state, then measuring how far the body/wheel/current derivatives
        are from steady state.
        """
        plant = self.model.plant
        v_Ry = float(x[0])
        wheel_omega = np.array([x[1], x[2], x[1], x[2]], dtype=float)
        wheel_sign = np.tanh(float(plant.smooth_sign_gain_wheel) * wheel_omega)

        # Build a contact-consistent state with the requested forward speed and
        # yaw rate, plus the candidate lateral speed and wheel angular speeds.
        contact_state = self.model.default_state()
        contact_state[3] = float(v_Rx)
        contact_state[4] = v_Ry
        contact_state[5] = float(omega_z)
        contact_state[6:10] = wheel_omega

        # Query the contact model to recover tangential and normal loads that
        # must be balanced by drivetrain torque at trim.
        snapshot = self.model.compute_signals(contact_state)
        F_Aix = np.asarray(snapshot["F_Aix"], dtype=float)
        F_Aiz = np.asarray(snapshot["F_Aiz"], dtype=float)

        torque = F_Aix * plant.wheel.r_i + F_Aiz * plant.wheel.r_i * plant.wheel.f_r * wheel_sign
        current = plant.drive.eq_29_inverse_current(torque)
        voltage = plant.drive.eq_29_inverse_voltage(
            di_i_dt=np.zeros(4, dtype=float),
            i_i=current,
            omega_id=wheel_omega,
        )

        # A true trim point should make body acceleration, wheel angular
        # acceleration and current dynamics all vanish.
        trim_state = contact_state.copy()
        trim_state[10:14] = current
        state_dot = self.model.state_derivative(trim_state, voltage)

        return TrojnackiCircleTrimResult(
            v_Rx=float(v_Rx),
            v_Ry=v_Ry,
            omega_z=float(omega_z),
            wheel_omega=wheel_omega.copy(),
            torque=np.asarray(torque, dtype=float).copy(),
            current=np.asarray(current, dtype=float).copy(),
            voltage=np.asarray(voltage, dtype=float).copy(),
            body_residual=np.asarray(state_dot[3:6], dtype=float).copy(),
            wheel_accel_residual=np.asarray(state_dot[6:10], dtype=float).copy(),
            current_rate_residual=np.asarray(state_dot[10:14], dtype=float).copy(),
            converged=False,
            iterations=0,
        )

    def _finite_difference_jacobian(
        self,
        v_Rx: float,
        omega_z: float,
        x: np.ndarray,
        residual: np.ndarray,
    ) -> np.ndarray:
        """Approximate the Jacobian of the body residual with forward finite differences."""
        x = np.asarray(x, dtype=float).reshape(3)
        residual = np.asarray(residual, dtype=float).reshape(3)
        jacobian = np.zeros((3, 3), dtype=float)
        for idx in range(3):
            step = self.fd_rel_step * max(1.0, abs(float(x[idx])))
            x_perturbed = x.copy()
            x_perturbed[idx] += step
            result_perturbed = self._build_trim_result(v_Rx, omega_z, x_perturbed)
            jacobian[:, idx] = (result_perturbed.body_residual - residual) / step
        return jacobian

    def _solve_uncached(self, v_Rx: float, omega_z: float) -> TrojnackiCircleTrimResult:
        """
        Solve the nonlinear trim equations with a damped least-squares iteration.

        Warm-start preference:
        1. previous converged/non-converged solution nearby in operating space
        2. purely kinematic guess
        """
        if self._last_solution is not None:
            x = np.array(
                [
                    float(self._last_solution.v_Ry),
                    float(self._last_solution.wheel_omega[0]),
                    float(self._last_solution.wheel_omega[1]),
                ],
                dtype=float,
            )
        else:
            x = self._kinematic_guess(v_Rx, omega_z)
        x = self._project_unknown(x, v_Rx, omega_z)

        best_result = self._build_trim_result(v_Rx, omega_z, x)
        best_norm = float(np.linalg.norm(best_result.body_residual))

        for iteration in range(1, self.max_iter + 1):
            current_result = self._build_trim_result(v_Rx, omega_z, x)
            current_norm = float(np.linalg.norm(current_result.body_residual))
            if current_norm < best_norm:
                best_result = current_result
                best_norm = current_norm
            if current_norm <= self.tol:
                current_result.converged = True
                current_result.iterations = iteration
                return current_result

            jacobian = self._finite_difference_jacobian(
                v_Rx=v_Rx,
                omega_z=omega_z,
                x=x,
                residual=current_result.body_residual,
            )
            try:
                # Solve J * step = -residual in least-squares sense because the
                # finite-difference Jacobian can be ill-conditioned.
                step, *_unused = np.linalg.lstsq(jacobian, -current_result.body_residual, rcond=None)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break

            accepted = False
            # Backtracking damping keeps the iteration conservative when the
            # full Newton-like step would worsen the residual.
            for damping in (1.0, 0.5, 0.25, 0.1, 0.05):
                candidate_x = self._project_unknown(x + damping * step, v_Rx, omega_z)
                candidate_result = self._build_trim_result(v_Rx, omega_z, candidate_x)
                candidate_norm = float(np.linalg.norm(candidate_result.body_residual))
                if candidate_norm + 1.0e-12 < current_norm:
                    x = candidate_x
                    accepted = True
                    if candidate_norm < best_norm:
                        best_result = candidate_result
                        best_norm = candidate_norm
                    break
            if not accepted:
                break

        best_result.converged = best_norm <= self.tol
        best_result.iterations = self.max_iter
        return best_result

    def solve(self, v_Rx: float, omega_z: float) -> TrojnackiCircleTrimResult | None:
        """
        Public entry point for circle trim.

        Very small speeds or yaw rates are rejected because the circular trim
        problem becomes poorly defined and not worth solving numerically.
        """
        v_Rx = float(v_Rx)
        omega_z = float(omega_z)
        if abs(v_Rx) < self.min_speed_for_trim or abs(omega_z) < self.min_yaw_rate_for_trim:
            return None

        key = self._cache_key(v_Rx, omega_z)
        cached = self._cache.get(key)
        if cached is not None:
            # Reuse the cached operating point and keep it as warm-start memory.
            self._last_solution = cached
            return cached

        saved_accel, saved_mu = self._save_runtime_state()
        try:
            result = self._solve_uncached(v_Rx, omega_z)
        finally:
            self._restore_runtime_state(saved_accel, saved_mu)

        if result.converged:
            # Only cache successful trims; failed attempts are still kept as a
            # one-step warm start through ``_last_solution``.
            self._cache[key] = result
        self._last_solution = result
        return result


__all__ = ["TrojnackiCircleTrimResult", "TrojnackiCircleTrimSolver"]
