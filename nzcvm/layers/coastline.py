from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import shapely
import shapely.ops
import xarray as xr
from pyproj import CRS
from shapely import Geometry

from nzcvm import registry
from nzcvm.config.layers.coastline import CoastlineConfig
from nzcvm.coordinates import (
    DEFAULT_CRS,
    Coordinate,
    check_crs,
    crs_name,
    warn_unrecorded_crs,
)
from nzcvm.layers.core import Layer
from nzcvm.nzcvm import coastline as build_coastline  # ty: ignore[unresolved-import]
from nzcvm.query import ModelRange

if TYPE_CHECKING:
    from nzcvm.grids.grid import Grid
    from nzcvm.qualities import Qualities


logger = logging.getLogger(__name__)


def read_coastline(path: Path) -> tuple[shapely.Geometry, str | None]:
    """Read a coastline from gzipped WKB, and the CRS it records.

    The coastline records its CRS as the SRID of extended WKB (EWKB), the
    EPSG code of its projected CRS.

    Parameters
    ----------
    path :
        The coastline, as :func:`write_coastline` writes it.

    Returns
    -------
    geometry : shapely.Geometry
        The land, in the coastline's CRS.
    crs : str or None
        The CRS as :func:`~nzcvm.coordinates.crs_name` gives it, or None for
        plain WKB, as every coastline written before coastlines recorded their
        CRS is.
    """
    with gzip.open(path) as handle:
        geometry = shapely.from_wkb(handle.read())
    srid = int(shapely.get_srid(geometry))
    return geometry, crs_name(CRS.from_epsg(srid)) if srid else None


def write_coastline(path: Path, geometry: shapely.Geometry, crs: CRS | str) -> None:
    """Write a coastline as gzipped EWKB that records its CRS.

    Parameters
    ----------
    path :
        Destination file.
    geometry :
        The land, in *crs*.
    crs :
        Projected CRS of *geometry*.

    Raises
    ------
    ValueError
        If *crs* has no EPSG code, which EWKB needs.
    """
    epsg = CRS(crs).to_epsg()
    if epsg is None:
        raise ValueError(
            f"A coastline records its CRS as an EPSG code, and {crs_name(crs)} "
            "has none."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(
            shapely.to_wkb(shapely.set_srid(geometry, epsg), include_srid=True)
        )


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
        land, self.crs = read_coastline(config.coastline)
        coastline = shapely.ops.orient(land, sign=1.0)
        segments = _extract_segments(coastline).astype(np.float32)
        self.coastline = build_coastline(segments)
        logger.debug("Indexed %d coastline segments", len(self.coastline))

    def check_crs(self, crs: CRS) -> None:
        """Check that the coastline is in the grid's CRS, *crs*.

        A coastline without a recorded CRS is read as
        :data:`~nzcvm.coordinates.DEFAULT_CRS`, with a warning.

        Raises
        ------
        ValueError
            If it is in another CRS.
        """
        if self.crs is None:
            warn_unrecorded_crs([str(self.config.coastline)])
        check_crs(self.crs or DEFAULT_CRS, crs, str(self.config.coastline))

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
        grid[Coordinate.COASTLINE] = self._distance(
            grid.x.isel({Coordinate.K: 0}), grid.y.isel({Coordinate.K: 0})
        )
        return self.next_layer(grid, model_range)
