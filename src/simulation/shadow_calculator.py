"""Shadow geometry and irradiance mapping for agrivoltaic panels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

try:
    from shapely import vectorized as shp_vectorized
except Exception:  # pragma: no cover - optional acceleration
    shp_vectorized = None


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Zero-length vector cannot be normalized.")
    return v / norm


def _sun_vector(sun_zenith: float, sun_azimuth: float) -> np.ndarray:
    """Return unit vector pointing from origin to sun.

    Assumes ENU coordinates: x=east, y=north, z=up.
    sun_azimuth is degrees from north, clockwise (0=N, 90=E).
    sun_zenith is degrees from vertical (0=overhead).
    """
    zen = np.deg2rad(sun_zenith)
    az = np.deg2rad(sun_azimuth)
    sx = np.sin(zen) * np.sin(az)
    sy = np.sin(zen) * np.cos(az)
    sz = np.cos(zen)
    return _unit(np.array([sx, sy, sz], dtype=float))


@dataclass
class SolarPanel:
    """Rectangular solar panel model for shadow projection."""

    width: float
    height: float
    tilt_angle: float
    azimuth_angle: float
    hub_height: float
    position: Tuple[float, float, float]

    def _axes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (right, up_in_plane, normal) unit vectors."""
        tilt = np.deg2rad(self.tilt_angle)
        az = np.deg2rad(self.azimuth_angle)

        # Panel normal pointing where the panel faces.
        normal = np.array(
            [np.sin(tilt) * np.sin(az), np.sin(tilt) * np.cos(az), np.cos(tilt)],
            dtype=float,
        )
        normal = _unit(normal)

        # Horizontal facing direction (projection of normal on ground).
        facing = np.array([np.sin(az), np.cos(az), 0.0], dtype=float)
        facing = _unit(facing)

        up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = _unit(np.cross(facing, up))
        up_in_plane = _unit(np.cross(normal, right))

        return right, up_in_plane, normal

    def _corners(self) -> np.ndarray:
        """Return 4 corner points of the panel in 3D space."""
        center = np.array(self.position, dtype=float)
        center[2] = float(center[2]) if center.size == 3 else float(self.hub_height)

        right, up_in_plane, _ = self._axes()
        half_w = self.width / 2.0
        half_h = self.height / 2.0

        corners = np.array(
            [
                center + right * half_w + up_in_plane * half_h,
                center - right * half_w + up_in_plane * half_h,
                center - right * half_w - up_in_plane * half_h,
                center + right * half_w - up_in_plane * half_h,
            ],
            dtype=float,
        )
        return corners

    def calculate_shadow_polygon(self, sun_zenith: float, sun_azimuth: float) -> Polygon:
        """Project panel corners onto ground (z=0) to form a shadow polygon.

        Args:
            sun_zenith: Sun zenith angle in degrees.
            sun_azimuth: Sun azimuth angle in degrees.

        Returns:
            Shapely Polygon of the shadow on the ground. Empty if no shadow.
        """
        sun_vec = _sun_vector(sun_zenith, sun_azimuth)
        light_dir = -sun_vec  # direction of sunlight toward the ground

        if light_dir[2] >= -1e-6:
            return Polygon()

        corners = self._corners()
        proj_points = []
        for p in corners:
            t = -p[2] / light_dir[2]
            if t <= 0:
                return Polygon()
            proj = p + t * light_dir
            proj[2] = 0.0
            proj_points.append((proj[0], proj[1]))

        poly = Polygon(proj_points)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly


@dataclass
class FarmGrid:
    """2D grid of ground points for shadow and irradiance mapping."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    spacing: float = 0.1

    def __post_init__(self) -> None:
        self.xs = np.arange(self.x_min, self.x_max + self.spacing / 2.0, self.spacing)
        self.ys = np.arange(self.y_min, self.y_max + self.spacing / 2.0, self.spacing)
        self._xv, self._yv = np.meshgrid(self.xs, self.ys)
        self.points = np.column_stack([self._xv.ravel(), self._yv.ravel()])
        self.shape = self._xv.shape

    def shadow_mask(self, shadow_polygon: Polygon) -> np.ndarray:
        """Return a boolean mask (ny, nx) of points inside the shadow polygon."""
        if shadow_polygon.is_empty:
            return np.zeros(self.shape, dtype=bool)

        if shp_vectorized is not None:
            mask = shp_vectorized.contains(
                shadow_polygon, self.points[:, 0], self.points[:, 1]
            )
            return mask.reshape(self.shape)

        prepared = prep(shadow_polygon)
        mask = np.array(
            [prepared.contains(Point(x, y)) or prepared.touches(Point(x, y)) for x, y in self.points],
            dtype=bool,
        )
        return mask.reshape(self.shape)

    def irradiance_map(self, shadow_polygon: Polygon, dni: float, dhi: float) -> np.ndarray:
        """Return irradiance map where shadow receives DHI, sunlit receives DNI + DHI."""
        mask = self.shadow_mask(shadow_polygon)
        return np.where(mask, float(dhi), float(dni) + float(dhi))
