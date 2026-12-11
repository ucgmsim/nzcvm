from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import shapely
import shapely.ops
import xarray as xr
from shapely import Geometry

from nzcvm import registry
from nzcvm.config.layers.coastline import CoastlineConfig
from nzcvm.coordinates import Coordinate, check_crs
from nzcvm.layers.core import Layer
from nzcvm.nzcvm import coastline as build_coastline  # ty: ignore[unresolved-import]
from nzcvm.query import ModelRange

if TYPE_CHECKING:
    from nzcvm.grids.grid import Grid
    from nzcvm.qualities import Qualities


logger = logging.getLogger(__name__)


def read_coastline(path: Path) -> shapely.Geometry:
    """Read a coastline from gzipped extended WKB (EWKB).

    Parameters
    ----------
    path :
        The coastline, as :func:`write_coastline` writes it.

    Returns
    -------
    shapely.Geometry
        The land, whose SRID (:func:`shapely.get_srid`) is the EPSG code of
        its projected CRS.

    Raises
    ------
    ValueError
        If the coastline has no SRID.
    """
    with gzip.open(path) as handle:
        geometry = shapely.from_wkb(handle.read())
    if not shapely.get_srid(geometry):
        raise ValueError(
            f"{path} has no SRID, so its projected CRS is unknown. Write it "
            "with nzcvm.layers.coastline.write_coastline, which records it."
        )
    return geometry


def write_coastline(path: Path, geometry: shapely.Geometry) -> None:
    """Write a coastline as gzipped extended WKB (EWKB), which keeps its SRID.

    Parameters
    ----------
    path :
        Destination file.
    geometry :
        The land, with the EPSG code of its projected CRS as its SRID
        (:func:`shapely.set_srid`).

    Raises
    ------
    ValueError
        If *geometry* has no SRID.
    """
    if not shapely.get_srid(geometry):
        raise ValueError("The coastline has no SRID to record its projected CRS.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(shapely.to_wkb(geometry, include_srid=True))


def _extract_segments(geometry: shapely.Geometry) -> np.ndarray:
    """Return each edge of the boundary of `geometry` as a pair of vertices.

    Parameters
    ----------
    geometry :
        Geometry whose boundary to split, normally a polygon or multipolygon.

    Returns
    -------
    np.ndarray
        Segments of shape ``(n, 2, d)``, ``d`` the coordinate dimension, in
        boundary order: ring by ring, each from its first vertex to its last.
    """
    boundary = geometry.boundary
    if boundary is None:
        # Shapely gives a geometry collection no boundary.
        raise TypeError(f"{geometry.geom_type} has no boundary to split")
    # A line's boundary is its endpoints, whose parts are points, and a
    # point's is empty. Neither adds a segment.
    parts = shapely.get_parts(boundary)
    coords, part = shapely.get_coordinates(
        parts, include_z=bool(shapely.has_z(boundary)), return_index=True
    )
    # A segment joins consecutive vertices of the same part.
    same_part = part[:-1] == part[1:]
    return np.stack([coords[:-1][same_part], coords[1:][same_part]], axis=1)


class CoastlineLayer(Layer[CoastlineConfig], config_cls=CoastlineConfig):
    def __init__(
        self, config: CoastlineConfig, geometry: Geometry, next_layer: Layer
    ) -> None:
        super().__init__(config, geometry, next_layer)
        land = read_coastline(config.coastline)
        self.crs = f"EPSG:{shapely.get_srid(land)}"
        coastline = shapely.ops.orient(land, sign=1.0)
        segments = _extract_segments(coastline).astype(np.float32)
        self.coastline = build_coastline(segments)
        logger.debug("Indexed %d coastline segments", len(self.coastline))

    def __getstate__(self):
        # The Rust index has no Python representation, so hand dask a registry
        # key and keep the object in this process, as Surface and ModelTree do.
        state = self.__dict__.copy()
        state["coastline"] = registry.pickle_pass(self.coastline)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.coastline = registry.REGISTRY[state["coastline"]]

    def _distance(self, x: xr.DataArray, y: xr.DataArray) -> xr.DataArray:

        def _compute_chunk_dist(x_chunk, y_chunk):
            # The Rust side takes float32. A grid holds float32
            # already, but a caller passing anything else should convert here
            # rather than hit a binding type error.
            distance = self.coastline.signed_distance(
                np.asarray(x_chunk.ravel(), dtype=np.float32),
                np.asarray(y_chunk.ravel(), dtype=np.float32),
            )
            return distance.reshape(x_chunk.shape)

        return xr.apply_ufunc(
            _compute_chunk_dist,
            x,
            y,
            input_core_dims=[[], []],
            output_core_dims=[[]],
            output_dtypes=[x.dtype],
        )

    def __call__(
        self, grid: Grid, model_range: ModelRange = ModelRange.ALL
    ) -> Qualities:
        check_crs(self.crs, grid.attrs["crs"], str(self.config.coastline))
        grid[Coordinate.COASTLINE] = self._distance(
            grid.x.isel({Coordinate.K: 0}), grid.y.isel({Coordinate.K: 0})
        )
        return self.next_layer(grid, model_range)
