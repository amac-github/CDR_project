# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Shared path projection and Frenet-frame utilities.

The Caracciolo and Trojnacki branches use the same geometric definitions for
path following.  This module centralises:

* analytic circle and figure-eight geometry;
* continuous closest-point projection, including branch locking at the
  figure-eight crossing;
* signed Frenet errors;
* dimensionally consistent path-following errors.

Sign convention
---------------
``error_vector = projected_point - controlled_point``.  Therefore a positive
cross-track error means that the path lies on the left of the controlled
point, with the left normal defined from the direction of travel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from scout_controllers.common_math import normalize_angle

_EPS = 1.0e-10
_TWO_PI = 2.0 * np.pi


def _require(path_data: Mapping[str, Any], key: str, *, context: str) -> Any:
    if key not in path_data:
        raise KeyError(f"{context} requires path_data['{key}']")
    return path_data[key]


def _unwrap_near(value: float, anchor: float, period: float = _TWO_PI) -> float:
    """Return the periodic representative of ``value`` closest to ``anchor``."""
    value = float(value)
    if not np.isfinite(anchor):
        return value
    return float(value + period * np.round((float(anchor) - value) / period))


@dataclass(frozen=True)
class PathGeometrySample:
    """Geometry of a parametric path at one continuous progress value."""

    kind: str
    progress: float
    point: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    d3: np.ndarray


@dataclass(frozen=True)
class PathProjection:
    """Closest-point projection returned by :class:`ContinuousPathProjector`."""

    geometry: PathGeometrySample
    squared_distance: float
    progress_delta: float
    anchor_progress: float
    branch_locked: bool

    @property
    def progress(self) -> float:
        return float(self.geometry.progress)

    @property
    def point(self) -> np.ndarray:
        return self.geometry.point

    @property
    def d1(self) -> np.ndarray:
        return self.geometry.d1

    @property
    def d2(self) -> np.ndarray:
        return self.geometry.d2

    @property
    def d3(self) -> np.ndarray:
        return self.geometry.d3


@dataclass(frozen=True)
class FrenetErrors:
    """Signed errors in the local tangent/normal frame of the path."""

    projected_point: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    tangent_heading: float
    curvature: float
    tangential_error: float
    cross_track_error: float
    heading_error: float
    projection_distance: float
    progress: float


def path_kind(path_data: Mapping[str, Any]) -> str:
    return str(_require(path_data, "path_kind", context="Path geometry")).strip().lower()


def evaluate_path_geometry(path_data: Mapping[str, Any], progress: float) -> PathGeometrySample:
    """Evaluate the commanded path and its first three progress derivatives."""
    kind = path_kind(path_data)
    progress = float(progress)

    if kind == "circle":
        center_x = float(_require(path_data, "center_x", context="Circle geometry"))
        center_y = float(_require(path_data, "center_y", context="Circle geometry"))
        radius = max(float(_require(path_data, "radius", context="Circle geometry")), _EPS)
        phase = float(_require(path_data, "phase", context="Circle geometry"))
        direction = float(_require(path_data, "direction", context="Circle geometry"))
        if abs(direction) <= _EPS:
            raise ValueError("Circle path requires a nonzero direction")
        angle = phase + direction * progress
        c = float(np.cos(angle))
        s = float(np.sin(angle))
        point = np.array([center_x + radius * c, center_y + radius * s], dtype=float)
        d1 = np.array([-direction * radius * s, direction * radius * c], dtype=float)
        d2 = np.array([-direction * direction * radius * c, -direction * direction * radius * s], dtype=float)
        d3 = np.array(
            [direction**3 * radius * s, -direction**3 * radius * c],
            dtype=float,
        )
        return PathGeometrySample(kind, progress, point, d1, d2, d3)

    if kind == "figure8":
        a = float(_require(path_data, "a", context="Figure-eight geometry"))
        b = float(_require(path_data, "b", context="Figure-eight geometry"))
        x0 = float(_require(path_data, "x0", context="Figure-eight geometry"))
        y0 = float(_require(path_data, "y0", context="Figure-eight geometry"))
        c1 = float(np.cos(progress))
        s1 = float(np.sin(progress))
        c2 = float(np.cos(2.0 * progress))
        s2 = float(np.sin(2.0 * progress))
        point = np.array([x0 + a * s1, y0 + 0.5 * b * s2], dtype=float)
        d1 = np.array([a * c1, b * c2], dtype=float)
        d2 = np.array([-a * s1, -2.0 * b * s2], dtype=float)
        d3 = np.array([-a * c1, -4.0 * b * c2], dtype=float)
        return PathGeometrySample(kind, progress, point, d1, d2, d3)

    raise ValueError(f"Unsupported path kind: {kind!r}")


def path_travel_direction(path_data: Mapping[str, Any]) -> float:
    """Direction in which the path tangent must be oriented for Frenet errors.

    ``d1`` is the derivative with respect to path progress.  A negative
    progress rate reverses the direction of travel.  At zero rate, circle
    direction is already embedded in ``d1``; figure-eight scenarios may use
    ``omega_nominal`` as an explicit fallback.
    """
    progress_rate = float(path_data.get("progress_rate", 0.0))
    if abs(progress_rate) > _EPS:
        return float(np.sign(progress_rate))
    kind = path_kind(path_data)
    if kind == "figure8":
        omega_nominal = float(path_data.get("omega_nominal", 1.0))
        return 1.0 if abs(omega_nominal) <= _EPS else float(np.sign(omega_nominal))
    return 1.0


class ContinuousPathProjector:
    """Stateful closest-point projector with continuous progress selection.

    The figure-eight is self-intersecting.  A global nearest-point search can
    jump between the two branches at the crossing.  This projector searches in
    a local window centred on the previous progress and refines the minimum
    with a bounded Newton step.  The resulting progress is continuous unless
    the projector is explicitly reset.
    """

    def __init__(self) -> None:
        self._progress_hint: float | None = None
        self._last_query_point: np.ndarray | None = None
        self._last_path_signature: tuple[Any, ...] | None = None
        self._last_projection: PathProjection | None = None


    def reset(self) -> None:
        self._progress_hint = None
        self._last_query_point = None
        self._last_path_signature = None
        self._last_projection = None


    @staticmethod
    def _path_signature(path_data: Mapping[str, Any]) -> tuple[Any, ...]:
        kind = path_kind(path_data)
        if kind == "circle":
            return (
                kind,
                float(path_data["center_x"]),
                float(path_data["center_y"]),
                float(path_data["radius"]),
                float(path_data["phase"]),
                float(path_data["direction"]),
            )
        if kind == "figure8":
            return (
                kind,
                float(path_data["a"]),
                float(path_data["b"]),
                float(path_data["x0"]),
                float(path_data["y0"]),
                float(path_data.get("projection_half_window", 0.8 * np.pi)),
            )
        return (kind,)

    def _cache_projection(
        self, point: np.ndarray, signature: tuple[Any, ...], projection: PathProjection
    ) -> PathProjection:
        self._last_query_point = np.asarray(point, dtype=float).copy()
        self._last_path_signature = signature
        self._last_projection = projection
        return projection

    def project(
        self,
        point: np.ndarray,
        path_data: Mapping[str, Any],
        *,
        nominal_progress: float | None = None,
    ) -> PathProjection:
        point = np.asarray(point, dtype=float).reshape(2)
        signature = self._path_signature(path_data)
        if (
            self._last_projection is not None
            and self._last_query_point is not None
            and self._last_path_signature == signature
            and np.array_equal(point, self._last_query_point)
        ):
            return self._last_projection
        nominal = float(
            path_data.get("progress", 0.0) if nominal_progress is None else nominal_progress
        )
        anchor = nominal if self._progress_hint is None else float(self._progress_hint)
        kind = path_kind(path_data)

        if kind == "circle":
            center = np.array(
                [
                    float(_require(path_data, "center_x", context="Circle projection")),
                    float(_require(path_data, "center_y", context="Circle projection")),
                ],
                dtype=float,
            )
            phase = float(_require(path_data, "phase", context="Circle projection"))
            direction = float(_require(path_data, "direction", context="Circle projection"))
            delta = point - center
            if float(np.linalg.norm(delta)) <= _EPS:
                progress = anchor
            else:
                raw_angle = float(np.arctan2(delta[1], delta[0]))
                raw_progress = (raw_angle - phase) / direction
                progress = _unwrap_near(raw_progress, anchor)
            geometry = evaluate_path_geometry(path_data, progress)
            distance_sq = float(np.dot(geometry.point - point, geometry.point - point))
            progress_delta = 0.0 if self._progress_hint is None else float(progress - self._progress_hint)
            self._progress_hint = float(progress)
            return self._cache_projection(
                point,
                signature,
                PathProjection(
                    geometry=geometry,
                    squared_distance=distance_sq,
                    progress_delta=progress_delta,
                    anchor_progress=anchor,
                    branch_locked=True,
                ),
            )

        if kind != "figure8":
            raise ValueError(f"Unsupported path kind: {kind!r}")

        half_window = float(path_data.get("projection_half_window", 0.8 * np.pi))
        half_window = min(max(half_window, 0.2 * np.pi), np.pi - 1.0e-3)
        # A window strictly smaller than pi cannot contain both progress values
        # corresponding to the same geometric crossing point.
        samples = np.linspace(anchor - half_window, anchor + half_window, 721)
        sample_points = np.vstack([evaluate_path_geometry(path_data, s).point for s in samples])
        delta = sample_points - point[None, :]
        distances = np.einsum("ij,ij->i", delta, delta)
        progress = float(samples[int(np.argmin(distances))])

        lower = anchor - half_window
        upper = anchor + half_window
        # Refine the stationarity condition
        #   (r(s)-p)^T r'(s) = 0
        # while remaining on the selected local branch.
        for _ in range(10):
            geometry = evaluate_path_geometry(path_data, progress)
            residual_vec = geometry.point - point
            gradient = float(np.dot(residual_vec, geometry.d1))
            hessian = float(np.dot(geometry.d1, geometry.d1) + np.dot(residual_vec, geometry.d2))
            if abs(hessian) <= 1.0e-12:
                break
            step = float(np.clip(gradient / hessian, -0.25 * half_window, 0.25 * half_window))
            candidate = float(np.clip(progress - step, lower, upper))
            if abs(candidate - progress) <= 1.0e-11:
                progress = candidate
                break
            progress = candidate

        geometry = evaluate_path_geometry(path_data, progress)
        distance_sq = float(np.dot(geometry.point - point, geometry.point - point))
        progress_delta = 0.0 if self._progress_hint is None else float(progress - self._progress_hint)
        self._progress_hint = float(progress)
        return self._cache_projection(
            point,
            signature,
            PathProjection(
                geometry=geometry,
                squared_distance=distance_sq,
                progress_delta=progress_delta,
                anchor_progress=anchor,
                branch_locked=True,
            ),
        )


def compute_frenet_errors(
    controlled_point: np.ndarray,
    yaw: float,
    projection: PathProjection,
    path_data: Mapping[str, Any],
) -> FrenetErrors:
    """Compute signed along-track, cross-track, and tangent-heading errors."""
    point = np.asarray(controlled_point, dtype=float).reshape(2)
    geometry = projection.geometry
    tangent_norm = float(np.linalg.norm(geometry.d1))
    if tangent_norm <= _EPS:
        raise ValueError("Path tangent is singular at the projected progress")
    travel_direction = path_travel_direction(path_data)
    tangent = travel_direction * geometry.d1 / tangent_norm
    normal = np.array([-tangent[1], tangent[0]], dtype=float)
    tangent_heading = float(np.arctan2(tangent[1], tangent[0]))
    error_vector = geometry.point - point
    tangential_error = float(np.dot(tangent, error_vector))
    cross_track_error = float(np.dot(normal, error_vector))
    heading_error = normalize_angle(tangent_heading - float(yaw))
    curvature_base = float(
        (geometry.d1[0] * geometry.d2[1] - geometry.d1[1] * geometry.d2[0])
        / max(tangent_norm**3, _EPS)
    )
    curvature = travel_direction * curvature_base
    return FrenetErrors(
        projected_point=geometry.point.copy(),
        tangent=tangent.copy(),
        normal=normal,
        tangent_heading=tangent_heading,
        curvature=curvature,
        tangential_error=tangential_error,
        cross_track_error=cross_track_error,
        heading_error=heading_error,
        projection_distance=float(np.sqrt(max(projection.squared_distance, 0.0))),
        progress=float(projection.progress),
    )


def frenet_diagnostics(
    errors: FrenetErrors,
    projection: PathProjection,
    *,
    prefix: str = "path_",
) -> dict[str, np.ndarray]:
    """Convert one projection/Frenet result into logging-ready arrays."""
    return {
        f"{prefix}projected_point": errors.projected_point.copy(),
        f"{prefix}projected_progress": np.array([errors.progress], dtype=float),
        f"{prefix}projection_distance": np.array([errors.projection_distance], dtype=float),
        f"{prefix}projection_progress_delta": np.array([projection.progress_delta], dtype=float),
        f"{prefix}projection_branch_locked": np.array([1.0 if projection.branch_locked else 0.0], dtype=float),
        f"{prefix}tangent": errors.tangent.copy(),
        f"{prefix}normal": errors.normal.copy(),
        f"{prefix}tangent_heading": np.array([errors.tangent_heading], dtype=float),
        f"{prefix}curvature": np.array([errors.curvature], dtype=float),
        f"{prefix}tangential_error": np.array([errors.tangential_error], dtype=float),
        f"{prefix}cross_track_error": np.array([errors.cross_track_error], dtype=float),
        f"{prefix}heading_error": np.array([errors.heading_error], dtype=float),
    }



__all__ = [
    "ContinuousPathProjector",
    "FrenetErrors",
    "PathGeometrySample",
    "PathProjection",
    "compute_frenet_errors",
    "evaluate_path_geometry",
    "frenet_diagnostics",
    "path_kind",
    "path_travel_direction",
]
