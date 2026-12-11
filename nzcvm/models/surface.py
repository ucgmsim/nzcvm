"""Surface interpolation for topography-based depth transforms.

A :class:`Surface` wraps a surface sampled on a regular grid and provides
point-query interpolation, used to convert depth-below-surface coordinates
into absolute elevations.

A :class:`SurfaceGrid` holds values on a regular latitude/longitude grid
projected into a projected CRS, interpolated bilinearly. :func:`read_surface_file` reads
one from a modeller-style HDF5 surface file, which holds 1-D ``latitude`` and
``longitude`` axes and 2-D scalar datasets indexed ``(latitude, longitude)``.
"""

import dataclasses
import logging
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Self

import h5py
import numpy as np
import pyproj
import xarray as xr
from rich.console import Console, ConsoleOptions, RenderResult
from rich.tree import Tree

from nzcvm.coordinates import check_crs, warn_unrecorded_crs
from nzcvm.models.mesh import DEFAULT_SURFACE_CRS
from nzcvm.nzcvm import (  # ty: ignore[unresolved-import]
    StructuredGrid,
    structured_grid,
)

DEFAULT_TOLERANCE = 1e-4

logger = logging.getLogger(__name__)


#: Tolerance on the fractional cell coordinates when deciding a point is
#: outside a :class:`Surface`.
OUTSIDE_TOLERANCE = 1e-9

#: The most nodes a lazily indexed surface reads as one block for a query, or
#: :data:`SLICE_READ_NODES_PER_POINT` per point of the query if that's more:
#: 4 MiB of float32, or 64 B a point.  Above it, a pointwise selection reads
#: only the chunks holding a corner.  On the real DEM the block read takes
#: 160k points in a 40 x 15 km strip from 124 ms to 46 ms, and the pointwise
#: selection keeps 1e5 points scattered over 120 km at 94 ms.
SLICE_READ_NODES = 1 << 20
#: See :data:`SLICE_READ_NODES`.
SLICE_READ_NODES_PER_POINT = 16


@dataclass(frozen=True)
class HeldNodes:
    """A block of a surface's nodes, held in memory.

    Gathering corners from it, rather than through xarray's pointwise
    selection on the store, takes 1e5 points scattered over 120 km of the
    real DEM from 97 ms to 32 ms, and 100 points from 20.5 ms to 0.3 ms.

    Attributes
    ----------
    values :
        ``z(y, x)`` at the block's nodes, read-only.
    y0, x0 :
        Index, along each axis of the surface, of the block's first node.
    """

    values: np.ndarray
    y0: int
    x0: int


@dataclass
class Surface:
    """A surface interpolator over a grid that's regular in its own frame.

    Given a set of (x, y) query points, returns the interpolated elevation
    (z) value at each location.  Used by grid builders to convert
    depth-below-surface coordinates to absolute elevations.

    A query maps its points into the surface's frame and finds each one's
    cell from the coordinate indexes.  It then interpolates bilinearly
    between the cell's corners.

    A surface from :meth:`load` is lazily indexed.  A query reads its
    corners from the store again, decompressing each chunk it touches.  It
    reads them as one block spanning the query's cells when that block is
    small (see :data:`SLICE_READ_NODES`), or else as one pointwise
    selection, which reads only the chunks holding a corner.  :meth:`hold`
    reads a window of a lazy surface into memory once, so that queries
    inside it don't read the store.
    """

    #: ``z(y, x)`` with increasing 1-D frame coordinates.
    values: xr.DataArray
    #: The affine map from :attr:`crs` into the frame, as a 2 x 3 matrix.
    frame: np.ndarray
    #: The projected CRS that :attr:`frame` maps from.
    crs: pyproj.CRS = field(default_factory=lambda: pyproj.CRS(DEFAULT_SURFACE_CRS))
    #: Nodes kept in memory by :meth:`hold`, or ``None``.
    held: HeldNodes | None = field(default=None, repr=False)

    @classmethod
    def from_dataset(cls, mesh: xr.Dataset, source: str | None = None) -> Self:
        """Build a surface over *mesh* (see :class:`~nzcvm.models.mesh.StructuredMeshSchema`).

        Parameters
        ----------
        mesh :
            The surface's dataset.
        source :
            Where *mesh* came from, for a warning if it doesn't record a CRS.
            Defaults to its name.

        Returns
        -------
        Self
            The surface, in the CRS *mesh* records, or
            :data:`~nzcvm.coordinates.DEFAULT_CRS` if it records none.
        """
        z = mesh.z
        # A plain reversed slice, unlike sortby, keeps lazy reads basic.
        for axis in ("y", "x"):
            if not z.indexes[axis].is_monotonic_increasing:
                z = z.isel({axis: slice(None, None, -1)})
        # The frame acts on (X, Y, 1).
        frame = np.asarray(mesh.attrs["frame"], dtype=np.float64).reshape(2, 3)
        # A store without a CRS attribute predates it, so is in NZTM.
        if "crs" not in mesh.attrs:
            warn_unrecorded_crs([source or f"surface {mesh.attrs.get('name')!r}"])
        crs = pyproj.CRS(mesh.attrs.get("crs", DEFAULT_SURFACE_CRS))
        return cls(z, frame, crs)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Open the surface at *path*, lazily indexed.

        Parameters
        ----------
        path :
            Path to the surface's Zarr store.

        Returns
        -------
        Surface
            The surface, ready to interpolate.
        """
        # cache=False, or one read of the whole array would keep it all.
        dataset = xr.open_dataset(path, engine="zarr", chunks=None, cache=False)
        return cls.from_dataset(dataset, str(path))

    def hold(self, bounds: tuple[float, float, float, float] | None = None) -> Self:
        """This surface with the nodes covering *bounds* held in memory.

        A query gathers the corners of cells inside the window from memory,
        and reads only the rest from the store, so it gives the same values
        at every point as it did before.  This reads the window once, and it
        never changes, so any number of threads can query the surface
        at once.

        Parameters
        ----------
        bounds :
            ``(xmin, ymin, xmax, ymax)`` in the projected CRS, such as a geometry's
            ``bounds``.  The window spans the cells holding the box's
            points, and a node more on each side.  If ``None``, hold every
            node.

        Returns
        -------
        Surface
            A new surface over the same values, holding the window.  The
            window takes the surface's item size per node: for the 30 m
            float32 DEM, about 64 MiB for a box 120 km square.  This
            surface comes back unchanged if *bounds* has no finite corner,
            as an empty geometry's don't.
        """
        z = self.values
        if bounds is None:
            rows = columns = slice(0, None)
        else:
            x_min, y_min, x_max, y_max = bounds
            frame_x, frame_y = self.to_frame(
                np.array([x_min, x_max, x_min, x_max], dtype=np.float64),
                np.array([y_min, y_min, y_max, y_max], dtype=np.float64),
            )
            columns = _node_window(z.indexes["x"].to_numpy(), frame_x)
            rows = _node_window(z.indexes["y"].to_numpy(), frame_y)
            if columns.stop == columns.start or rows.stop == rows.start:
                return self
        values = np.ascontiguousarray(z.isel(y=rows, x=columns).values)
        values.flags.writeable = False
        return dataclasses.replace(
            self, held=HeldNodes(values, rows.start, columns.start)
        )

    def check_crs(self, crs: pyproj.CRS) -> None:
        """Check that points in *crs* can query this surface.

        Parameters
        ----------
        crs :
            The CRS of the query points.

        Raises
        ------
        ValueError
            If *crs* isn't this surface's CRS.  Query points aren't
            reprojected.
        """
        if pyproj.CRS(crs) != self.crs:
            raise ValueError(
                f"Points in {pyproj.CRS(crs).to_string()} can't query a surface "
                f"in {self.crs.to_string()}: the grid's projection must be the "
                "surface's CRS."
            )

    def to_frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Projected points ``(x, y)`` in the surface's frame."""
        frame_x, frame_y = self.frame @ np.stack([x, y, np.ones_like(x)])
        return frame_x, frame_y

    def from_frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Frame points ``(x, y)`` in the projected CRS."""
        linear, offset = self.frame[:, :2], self.frame[:, 2]
        projected_x, projected_y = np.linalg.solve(
            linear, np.stack([x - offset[0], y - offset[1]])
        )
        return projected_x, projected_y

    def __dask_tokenize__(self) -> object:
        """A token for dask that doesn't read the surface.

        Grid builders hand :meth:`transform` to dask, which tokenizes it to
        name tasks. Left to itself, dask hashes every value of a lazily
        indexed surface, reading all of it. A surface doesn't change once
        loaded. The object itself identifies it.
        """
        return type(self).__name__, id(self)

    @property
    def n_points(self) -> int:
        """Number of nodes."""
        return int(self.values.size)

    @property
    def corners(self) -> np.ndarray:
        """``(4, 2)`` projected positions of the grid's corner nodes."""
        x, y = self.values.x.values, self.values.y.values
        frame_x = np.array([x[0], x[-1], x[0], x[-1]])
        frame_y = np.array([y[0], y[0], y[-1], y[-1]])
        return np.column_stack(self.from_frame(frame_x, frame_y))

    @cached_property
    def bounds(self) -> np.ndarray:
        """``[xmin, ymin, zmin, xmax, ymax, zmax]`` of the surface.

        The z range reads every value. A lazy surface works it out only when
        asked.
        """
        corners = self.corners
        values = self.values.values
        return np.array(
            [
                corners[:, 0].min(),
                corners[:, 1].min(),
                float(np.nanmin(values)),
                corners[:, 0].max(),
                corners[:, 1].max(),
                float(np.nanmax(values)),
            ]
        )

    def transform(
        self, x: np.ndarray, y: np.ndarray, extrapolate: bool = False
    ) -> np.ndarray:
        """Interpolate surface elevation at query (x, y) locations.

        Parameters
        ----------
        x, y :
            Query point coordinates in the same projected CRS as the mesh.
        extrapolate :
            If True, a point outside the surface takes the edge value at its
            position clamped onto the grid, which extends the edge row or
            column outward. If False, it takes NaN. A point inside the
            surface where the surface has no value stays NaN either way.

        Returns
        -------
        numpy.ndarray
            Elevation (z) values with the same shape as *x*, NaN where a
            point falls outside the surface, unless *extrapolate* fills it.
        """
        x, y = np.asarray(x), np.asarray(y)
        # Keep a floating input precision. Anything else, such as integer
        # coordinates, would truncate elevations and can't hold NaN.
        dtype = x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64
        logger.debug(f"Calculating z values for x, y (size = {x.size}).")
        frame_x, frame_y = self.to_frame(
            np.asarray(x, dtype=np.float64).ravel(),
            np.asarray(y, dtype=np.float64).ravel(),
        )
        if frame_x.size == 0:
            return np.empty(x.shape, dtype=dtype)

        def cell(axis: str, position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # The node at or before each position, and the fraction of the
            # way to the next node.
            index = self.values.indexes[axis]
            nodes = index.to_numpy()
            lower = np.clip(
                index.get_indexer(position, method="pad"), 0, len(nodes) - 2
            )
            # (position - start) / (end - start), in place in position, a
            # temporary of this call's. See the weights below for why.
            start = nodes[lower]
            fraction = np.subtract(position, start, out=position)
            span = nodes[lower + 1]
            span -= start
            fraction /= span
            return lower, fraction

        ix, tx = cell("x", frame_x)
        iy, ty = cell("y", frame_y)
        outside = (
            (tx < -OUTSIDE_TOLERANCE)
            | (tx > 1 + OUTSIDE_TOLERANCE)
            | (ty < -OUTSIDE_TOLERANCE)
            | (ty > 1 + OUTSIDE_TOLERANCE)
        )
        np.clip(tx, 0.0, 1.0, out=tx)
        np.clip(ty, 0.0, 1.0, out=ty)

        held = self.held
        if held is None:
            # A small block spanning the cells reads as one basic slice.
            x0, x1 = int(ix.min()), int(ix.max()) + 2
            y0, y1 = int(iy.min()), int(iy.max()) + 2
            limit = max(SLICE_READ_NODES, SLICE_READ_NODES_PER_POINT * ix.size)
            if (x1 - x0) * (y1 - y0) <= limit:
                block = self.values.isel(y=slice(y0, y1), x=slice(x0, x1)).values
                held = HeldNodes(block, y0, x0)
        if held is None:
            inside = np.zeros(ix.size, dtype=bool)
        else:
            rows, columns = held.values.shape
            inside = (
                (ix >= held.x0)
                & (ix < held.x0 + columns - 1)
                & (iy >= held.y0)
                & (iy < held.y0 + rows - 1)
            )
        if held is not None and inside.all():
            corners = _gather(held.values, ix - held.x0, iy - held.y0)
        else:
            corners = np.empty((4, ix.size), dtype=self.values.dtype)
            if held is not None:
                corners[:, inside] = _gather(
                    held.values, ix[inside] - held.x0, iy[inside] - held.y0
                )
            # One pointwise selection, which reads only the chunks with a
            # corner.
            jx, jy = ix[~inside], iy[~inside]
            corners[:, ~inside] = self.values.isel(
                x=xr.DataArray(np.concatenate([jx, jx + 1, jx, jx + 1]), dims="point"),
                y=xr.DataArray(np.concatenate([jy, jy, jy + 1, jy + 1]), dims="point"),
            ).values.reshape(4, -1)

        # The weighted corners go straight into one (4, n) array, with no
        # stacked weights or np.where copy: transform of 1e5 held points takes
        # 18 ms against 23.5 ms for the plain expressions.
        rx, ry = 1 - tx, 1 - ty
        terms = np.empty((4, tx.size))
        weight = np.empty_like(tx)
        for term, corner, (a, b) in zip(
            terms, corners, ((rx, ry), (tx, ry), (rx, ty), (tx, ty)), strict=True
        ):
            np.multiply(a, b, out=weight)
            np.multiply(weight, corner, out=term)
            # Leave out a zero-weight corner so a NaN there (no data) doesn't
            # blank a point on a valid node or on an edge between valid nodes.
            term[weight == 0] = 0.0
        z = terms.sum(axis=0)
        if not extrapolate:
            z[outside] = np.nan
        logger.debug("Query complete.")
        return z.reshape(x.shape).astype(dtype, copy=False)

    def __rich_console__(
        self, _console: Console, _options: ConsoleOptions
    ) -> RenderResult:
        """Render surface metadata as a rich tree.

        Yields
        ------
        rich.tree.Tree
            The metadata tree rich should display for this surface.
        """
        tree = Tree("Surface Interpolation")
        tree.add("Kind: Bilinear")
        # The corners alone, since the value range would read every value.
        (x_min, y_min), (x_max, y_max) = self.corners.min(0), self.corners.max(0)
        tree.add(f"Bounds: [X: {x_min:.0f}-{x_max:.0f}, Y: {y_min:.0f}-{y_max:.0f}]")
        tree.add(f"Number of points in surface: {self.n_points:,}")
        yield tree


def _node_window(nodes: np.ndarray, position: np.ndarray) -> slice:
    """The nodes along one axis spanning every *position*, plus one each side.

    The extra node each side keeps a query point that lies on the window's
    edge inside it, after the frame transform rounds its coordinates
    differently from the bounds'.

    Parameters
    ----------
    nodes :
        Increasing node coordinates along the axis.
    position :
        Frame coordinates along the axis, spanning the window.

    Returns
    -------
    slice
        The window's nodes, with a definite start.  It's empty if no
        position is finite.
    """
    finite = position[np.isfinite(position)]
    if finite.size == 0:
        return slice(0, 0)
    # A query at p interpolates in the cell from its lower node to the next.
    # Only the outermost positions matter: the window runs from the lower
    # node of the first's cell to the upper node of the last's, plus one
    # node each side. With nodes at 0, 1, ..., 7 and positions 1.4,
    # 3.2 and 4.6, the cells run from node 1 to node 5, and the window is
    # nodes 0..6, slice(0, 7):
    #
    #   position         x        x      x
    #   node      0----1----2----3----4----5----6----7
    #   cells          |___________________|
    #   window    |_____________________________|
    #
    # A position past either end of the nodes clips to the edge cell, as
    # the query clamps it.
    lower = np.searchsorted(nodes, [finite.min(), finite.max()], side="right") - 1
    first, last = np.clip(lower, 0, len(nodes) - 2)
    return slice(max(int(first) - 1, 0), min(int(last) + 3, len(nodes)))


def _gather(values: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """The ``(4, n)`` corners of the cells with lower corners ``(ix, iy)``.

    The rows are the corners at ``(ix, iy)``, ``(ix + 1, iy)``, ``(ix, iy + 1)``
    and ``(ix + 1, iy + 1)``, indexed from the first node of 2-D *values*.
    """
    corners = np.empty((4, ix.size), dtype=values.dtype)
    ix1, iy1 = ix + 1, iy + 1
    corners[0] = values[iy, ix]
    corners[1] = values[iy, ix1]
    corners[2] = values[iy1, ix]
    corners[3] = values[iy1, ix1]
    return corners


@dataclass
class SurfaceGrid:
    """Values on a structured grid of Cartesian nodes, interpolated bilinearly.

    The values are depths (positive down) for a surface, or mesh sizes for a
    sizing field. The cells can be any quadrilaterals, such as those of a
    latitude/longitude grid projected into a Cartesian frame. Interpolation is
    bilinear within each cell. Outside the grid, the kernel clamps the query
    point onto the edge cell, which extends the edge row or column outward.
    """

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    _grid: StructuredGrid = field(init=False, repr=False)

    def __post_init__(self):
        self._grid = structured_grid(
            np.asarray(self.x, dtype=np.float64),
            np.asarray(self.y, dtype=np.float64),
            np.asarray(self.values, dtype=np.float64),
        )

    @property
    def inner(self) -> StructuredGrid:
        """The compiled grid, for Rust functions that take one."""
        return self._grid

    def __call__(
        self, x: np.ndarray, y: np.ndarray, clamp: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate the grid at points in the grid's frame.

        Parameters
        ----------
        x, y : np.ndarray
            Coordinates of the query points, in the same frame as the grid.
        clamp : bool
            If True, clamp points outside the grid onto its edge. If False,
            they take NaN.

        Returns
        -------
        values : np.ndarray
            Interpolated values at each query point.
        outside : np.ndarray
            Mask of the query points that lie outside the grid.
        """
        return self._grid.query_many(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), clamp
        )

    def query(self, x: float, y: float, clamp: bool = True) -> tuple[float, bool]:
        """Interpolate the grid at one point, as for :meth:`__call__`."""
        return self._grid.query(x, y, clamp)


def read_surface_file(
    surface_path: Path,
    scalar_key: str = "elevation",
    flip: bool = True,
    bbox: tuple[float, float, float, float] | None = None,
    crs: pyproj.CRS | str = DEFAULT_SURFACE_CRS,
) -> SurfaceGrid:
    """Read one scalar of an HDF5 surface file onto a grid projected into *crs*.

    Parameters
    ----------
    surface_path : Path
        HDF5 file with ``latitude`` and ``longitude`` axes.
    scalar_key : str
        Name of the 2-D dataset to read.
    flip : bool
        If True, negate the values, converting elevation (+z up) to depth
        (+z down).
    bbox : tuple of float, optional
        ``(min_lat, max_lat, min_lon, max_lon)``. If given, read only the
        nodes inside it. A box that misses the grid reads the whole file.
    crs : pyproj.CRS or str
        Projected CRS to project the nodes into.  Defaults to NZTM2000.

    Returns
    -------
    SurfaceGrid
        The values, indexed ``(latitude, longitude)``, at nodes projected
        into *crs*.
    """
    with h5py.File(surface_path, "r") as f:
        latitude = f["latitude"][:]
        longitude = f["longitude"][:]
        lat_slice = lon_slice = slice(None)

        if bbox is not None:
            min_lat, max_lat, min_lon, max_lon = bbox
            lat_idxs = np.where((latitude >= min_lat) & (latitude <= max_lat))[0]
            lon_idxs = np.where((longitude >= min_lon) & (longitude <= max_lon))[0]

            if len(lat_idxs) > 0 and len(lon_idxs) > 0:
                lat_slice = slice(lat_idxs.min(), lat_idxs.max() + 1)
                lon_slice = slice(lon_idxs.min(), lon_idxs.max() + 1)
                latitude = latitude[lat_slice]
                longitude = longitude[lon_slice]

        values = f[scalar_key][lat_slice, lon_slice]

    if flip:
        values = -values

    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    x, y = _from_wgs84(crs).transform(lon_grid, lat_grid)
    return SurfaceGrid(x, y, values)


def median_spacing(grid: SurfaceGrid) -> float:
    """The median distance between neighbouring nodes of *grid*, in metres."""
    x = np.asarray(grid.x, dtype=np.float64)
    y = np.asarray(grid.y, dtype=np.float64)
    steps = np.concatenate(
        [
            np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)).ravel(),
            np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).ravel(),
        ]
    )
    return float(np.median(steps))


def _from_wgs84(crs: pyproj.CRS | str) -> pyproj.Transformer:
    """A transformer from WGS84 longitude and latitude into *crs*."""
    return pyproj.Transformer.from_crs(4326, crs, always_xy=True)


def _bbox_frame_range(
    surface: Surface, bbox: tuple[float, float, float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The x and y ranges, in *surface*'s frame, covering a lat/lon *bbox*."""
    min_lat, max_lat, min_lon, max_lon = bbox
    # Densified, since a latitude/longitude box curves once projected.
    x0, y0, x1, y1 = _from_wgs84(surface.crs).transform_bounds(
        min_lon, min_lat, max_lon, max_lat, densify_pts=21
    )
    frame_x, frame_y = surface.to_frame(
        np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1])
    )
    return (frame_x.min(), frame_x.max()), (frame_y.min(), frame_y.max())


def _node_spacing(z: xr.DataArray) -> float:
    """The smaller of an upright surface's two node spacings."""
    return float(min(np.diff(z.x.values[:2])[0], np.diff(z.y.values[:2])[0]))


def _window(
    surface: Surface, bbox: tuple[float, float, float, float] | None, factor: int = 1
) -> xr.DataArray:
    """The lazy window of *surface* covering *bbox*, on whole blocks of *factor*."""
    z = surface.values
    if bbox is None:
        return z
    (x_lo, x_hi), (y_lo, y_hi) = _bbox_frame_range(surface, bbox)
    margin = factor * _node_spacing(z)

    def window(axis: str, low: float, high: float) -> slice:
        # Start and stop on multiples of the block size, so blocks line
        # up with those of every other window.
        index = z.indexes[axis]
        start = max(int(index.searchsorted(low - margin)) - 1, 0)
        stop = min(int(index.searchsorted(high + margin)) + 1, len(index))
        return slice(
            start // factor * factor, min(-(-stop // factor) * factor, len(index))
        )

    return z.isel(x=window("x", x_lo, x_hi), y=window("y", y_lo, y_hi))


def surface_range(
    surface_path: Path,
    bbox: tuple[float, float, float, float],
    crs: pyproj.CRS | str | None = None,
) -> tuple[float, float]:
    """The least and greatest depth of a surface around *bbox*, at full resolution.

    Parameters
    ----------
    surface_path :
        Zarr surface or HDF5 elevation file.
    bbox :
        ``(min_lat, max_lat, min_lon, max_lon)`` to read.
    crs :
        The projected CRS to read the surface in, as for
        :func:`read_surface_window`.

    Returns
    -------
    tuple of float
        ``(min, max)`` depth over the nodes covering *bbox*.

    Raises
    ------
    ValueError
        If a Zarr surface isn't in *crs*.
    """
    if surface_path.suffix != ".zarr":
        z = np.asarray(
            read_surface_file(
                surface_path, bbox=bbox, crs=DEFAULT_SURFACE_CRS if crs is None else crs
            ).values
        )
    else:
        # Lazily indexed, so this reads only the window.
        z = _window(_load_in(surface_path, crs), bbox).values
    return float(np.nanmin(z)), float(np.nanmax(z))


def _load_in(surface_path: Path, crs: pyproj.CRS | str | None) -> Surface:
    """Load the Zarr surface at *surface_path*, checking it's in *crs* if given."""
    surface = Surface.load(surface_path)
    if crs is not None:
        check_crs(surface.crs, crs, str(surface_path))
    return surface


def read_surface_window(
    surface_path: Path,
    bbox: tuple[float, float, float, float] | None = None,
    spacing: float | None = None,
    crs: pyproj.CRS | str | None = None,
) -> SurfaceGrid:
    """Read a surface, as depth (+z down), around *bbox* onto a projected grid.

    A Zarr store contains a surface already stored as depth. This reads the
    window covering the box, started and stopped on whole blocks so blocks
    line up whichever window reads them, and averages it in blocks to about
    *spacing*. It reads anything else
    as an HDF5 elevation file with :func:`read_surface_file`, which negates
    it.

    Parameters
    ----------
    surface_path :
        Zarr surface or HDF5 elevation file.
    bbox :
        ``(min_lat, max_lat, min_lon, max_lon)``. If given, read only the
        nodes covering it.
    spacing :
        Node spacing, in metres, to average a Zarr surface to. The nearest
        whole number of nodes makes a block. Defaults to the surface's own
        spacing. It has no effect on an HDF5 surface.
    crs :
        The projected CRS to read the surface in. An HDF5 surface's nodes
        project into it, by default EPSG:2193 (NZTM2000). A Zarr surface
        stays in the CRS it records, which must be *crs* if given.

    Returns
    -------
    SurfaceGrid
        The depths at projected nodes.

    Raises
    ------
    ValueError
        If a Zarr surface isn't in *crs*.
    """
    if surface_path.suffix != ".zarr":
        return read_surface_file(
            surface_path, bbox=bbox, crs=DEFAULT_SURFACE_CRS if crs is None else crs
        )
    surface = _load_in(surface_path, crs)
    node_spacing = _node_spacing(surface.values)
    factor = 1 if spacing is None else max(1, round(spacing / node_spacing))
    z = _window(surface, bbox, factor)
    # Lazily indexed, so this reads only the window.
    z = z.load()
    if factor > 1:
        z = z.coarsen(x=factor, y=factor, boundary="trim").mean()
    frame_x, frame_y = np.meshgrid(z.x.values, z.y.values)
    projected_x, projected_y = surface.from_frame(frame_x.ravel(), frame_y.ravel())
    return SurfaceGrid(
        projected_x.reshape(frame_x.shape),
        projected_y.reshape(frame_x.shape),
        np.asarray(z.values, dtype=np.float64),
    )
