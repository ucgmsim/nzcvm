"""Surface lookups and the points grid as they were before the fast path.

``test_surface_lookups.py`` checks :meth:`~nzcvm.models.surface.Surface.transform`
and :func:`~nzcvm.grids.points.points_grid` against these.  The bodies are the
previous code, unchanged, except that :func:`transform` takes the surface as
its first argument.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import shapely
import xarray as xr

from nzcvm.config.grids.model import Projection
from nzcvm.config.grids.terrain import Solver
from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import Grid, GridSchema
from nzcvm.models.surface import OUTSIDE_TOLERANCE, Surface


def transform(
    self: Surface, x: np.ndarray, y: np.ndarray, extrapolate: bool = False
) -> np.ndarray:
    """``Surface.transform``, gathering corners with one xarray selection."""
    x, y = np.asarray(x), np.asarray(y)
    dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
    frame_x, frame_y = self.to_frame(
        np.asarray(x, dtype=np.float64).ravel(),
        np.asarray(y, dtype=np.float64).ravel(),
    )
    if frame_x.size == 0:
        return np.empty(x.shape, dtype=dtype)

    def cell(axis: str, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        index = self.values.indexes[axis]
        nodes = index.to_numpy()
        lower = np.clip(index.get_indexer(position, method="pad"), 0, len(nodes) - 2)
        fraction = (position - nodes[lower]) / (nodes[lower + 1] - nodes[lower])
        return lower, fraction

    ix, tx = cell("x", frame_x)
    iy, ty = cell("y", frame_y)
    outside = (
        (tx < -OUTSIDE_TOLERANCE)
        | (tx > 1 + OUTSIDE_TOLERANCE)
        | (ty < -OUTSIDE_TOLERANCE)
        | (ty > 1 + OUTSIDE_TOLERANCE)
    )
    tx, ty = np.clip(tx, 0.0, 1.0), np.clip(ty, 0.0, 1.0)
    corners = (
        self.values.isel(
            x=xr.DataArray(np.concatenate([ix, ix + 1, ix, ix + 1]), dims="point"),
            y=xr.DataArray(np.concatenate([iy, iy, iy + 1, iy + 1]), dims="point"),
        )
        .values.reshape(4, -1)
        .astype(np.float64)
    )
    weights = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty])
    z = np.where(weights == 0, 0.0, weights * corners).sum(axis=0)
    if not extrapolate:
        z[outside] = np.nan
    return z.reshape(x.shape).astype(dtype)


def points_grid(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    z: npt.ArrayLike,
    surface: Surface,
    projection: Projection,
    name: str = "points",
) -> Grid:
    """``points_grid``, interpolating *surface* with :func:`transform`."""
    x, y, z = (
        np.ravel(values).astype(np.float32) for values in np.broadcast_arrays(x, y, z)
    )
    if x.size == 0:
        raise ValueError("A points grid needs at least one point.")

    surface_z = np.asarray(transform(surface, x, y, extrapolate=True), np.float32)
    z = np.maximum(z, surface_z)
    depth = z - surface_z

    (origin_lon, min_lon), (origin_lat, min_lat) = projection.to_wgs84.transform(
        [x.mean(), x.min()], [y.mean(), y.min()]
    )

    def column(values: np.ndarray) -> xr.DataArray:
        return xr.DataArray(
            values.reshape(-1, 1, 1), dims=(Coordinate.I, Coordinate.J, Coordinate.K)
        )

    grid = GridSchema.new(
        column(x),
        column(y),
        column(z),
        column(depth),
        nominal_depth=np.full(1, np.nan, dtype=np.float32),
        name=name,
        resolution=np.nan,
        solver=Solver.PHYSICAL.value,
        geometry=shapely.MultiPoint(np.column_stack((x, y))),
        origin_lon=np.float32(origin_lon),
        origin_lat=np.float32(origin_lat),
        azimuth=np.float32(0.0),
        grid_azimuth=np.float32(0.0),
        bottom_left_lon=np.float32(min_lon),
        bottom_left_lat=np.float32(min_lat),
    )
    return grid.assign_coords(
        {
            Coordinate.I: np.arange(x.size),
            Coordinate.J: [0],
            Coordinate.K: [0],
        }
    )
