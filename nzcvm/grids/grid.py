import dataclasses
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
import shapely
import xarray as xr
from xarray_dataclasses import AsDataset, Attr, Coord, Data, DataOptions

from nzcvm.components import Component
from nzcvm.coordinates import Coordinate


class Grid(xr.Dataset):
    __slots__ = ()


i = Literal["i"]
j = Literal["j"]
k = Literal["k"]


@dataclass
class GridSchema(AsDataset):
    __dataoptions__ = DataOptions(Grid)

    x: Data[tuple[i, j, k], np.float32]
    y: Data[tuple[i, j, k], np.float32]
    z: Data[tuple[i, j, k], np.float32]
    depth: Data[tuple[i, j, k], np.float32]
    #: Depth of each level in a flat box, before the decay bends it to follow
    #: the topography.  See :mod:`nzcvm.grids.terrain`.
    nominal_depth: Coord[k, np.float32]
    name: Attr[str]
    resolution: Attr[float]
    #: A :class:`~nzcvm.config.grids.terrain.Solver`: whether a solver places
    #: samples at ``z`` or at ``nominal_depth``.
    solver: Attr[str]

    geometry: Attr[shapely.Geometry]
    origin_lon: Attr[np.float32]
    origin_lat: Attr[np.float32]

    azimuth: Attr[np.float32]
    grid_azimuth: Attr[np.float32]

    bottom_left_lon: Attr[np.float32]
    bottom_left_lat: Attr[np.float32]

    #: The projected CRS of ``x``, ``y`` and :attr:`geometry`, as
    #: :func:`~nzcvm.coordinates.crs_name` gives it. The layers that read
    #: projected data check it against their data's.
    crs: Attr[str]

    @classmethod
    def from_dataset(cls, dataset: xr.Dataset) -> Grid:
        """Parses, validates, and builds a Grid from a standard xr.Dataset.

        Raises
        ------
        ValueError
            If *dataset* has no ``crs`` attribute.
        """
        if "crs" not in dataset.attrs:
            raise ValueError(
                "The grid has no crs attribute, so its projected CRS is unknown. "
                "Generate the velocity model again to record it."
            )
        dset = cls.new(
            **dataset.data_vars,  # ty: ignore[invalid-argument-type]
            nominal_depth=dataset[Coordinate.NOMINAL_DEPTH],
            **dataset.attrs,
        )
        return dset


#: Names a grid builder may not give an extra coordinate.
#:
#: A coordinate shadows a variable or an attribute of the same name, so a
#: coordinate called ``name`` would turn ``grid.name`` from the grid's name
#: into a :class:`~xarray.DataArray`. The set covers everything
#: :class:`GridSchema` declares, the logical index, the coordinate the
#: coastline layer adds, and the components that share that index with the
#: grid.
RESERVED_COORDINATES: frozenset[str] = frozenset(
    [field.name for field in dataclasses.fields(GridSchema)]
    + [Coordinate.I, Coordinate.J, Coordinate.K, Coordinate.COASTLINE]
    + list(Component)
)


@dataclass(frozen=True)
class ColumnSubset:
    """Some columns of a grid chunk, cut down to their top levels.

    A layer with extra work at only some points of a chunk runs that work
    on a subset of the chunk, then writes the results back into the
    chunk's result.  The subset contains every column with at least one such
    point, from the top level down to the deepest level any of them
    reaches.  It lays the columns out along ``i``, with ``j`` of length
    one: a column grid becomes ``(n, 1, levels)`` and a points grid
    ``(n, 1, 1)``.

    The subset drops lateral neighbours and the levels below its deepest
    one, so whatever runs on it must read no more than each point and the
    column above it.

    Attributes
    ----------
    i, j :
        Indices of the selected columns along ``i`` and ``j`` in the chunk.
    levels :
        Number of levels kept from the top of each column.
    """

    i: npt.NDArray[np.intp]
    j: npt.NDArray[np.intp]
    levels: int

    @classmethod
    def from_mask(cls, mask: xr.DataArray) -> Self:
        """Select the columns and levels holding the points in *mask*.

        Parameters
        ----------
        mask :
            Boolean mask on the chunk's ``(i, j, k)`` dims.

        Returns
        -------
        ColumnSubset
            A subset representing every column with at least one true value
            in *mask*, with a depth equal to the deepest true value in
            *mask*.

        Raises
        ------
        ValueError
            If *mask* has no true value.
        """
        is_selected = mask.any(Coordinate.K).transpose(Coordinate.I, Coordinate.J)
        i, j = np.nonzero(is_selected.values)
        if i.size == 0:
            raise ValueError("A column subset needs at least one point.")
        is_level_used = mask.any((Coordinate.I, Coordinate.J)).values
        levels = int(np.flatnonzero(is_level_used)[-1]) + 1
        return cls(i, j, levels)

    def select[D: xr.Dataset | xr.DataArray](self, data: D) -> D:
        """Cut the subset out of *data*, which lies on the subset's chunk.

        Parameters
        ----------
        data :
            A grid chunk, the qualities on one, or a mask over one.  Its
            variables lie on ``(i, j)`` or ``(i, j, k)``.

        Returns
        -------
        Dataset or DataArray
            *data* on the subset's columns and levels, with ``j`` of length
            one and without index coordinates on ``i`` or ``j``.
        """
        column = {
            Coordinate.I: xr.DataArray(self.i, dims=Coordinate.I),
            Coordinate.J: xr.DataArray(self.j, dims=Coordinate.I),
            Coordinate.K: slice(0, self.levels),
        }
        # The chunk's own column indices don't index the subset.
        data = data.drop_vars([Coordinate.I, Coordinate.J], errors="ignore")
        subset = data.isel(column, missing_dims="ignore")
        return subset.expand_dims(Coordinate.J, axis=1)

    def write(self, values: xr.Dataset, out: xr.Dataset, where: xr.DataArray) -> None:
        """Write *values*, computed on the subset, into *out* in place.

        Parameters
        ----------
        values :
            Results on the subset, with variables on ``(i, j, k)``.
        out :
            Results on the subset's chunk, with the same variables.
        where :
            Boolean mask on the subset, true where *values* replace *out*.
        """
        column, _, level = np.nonzero(
            where.transpose(Coordinate.I, Coordinate.J, Coordinate.K).values
        )
        level = xr.DataArray(level, dims="point")
        subset_point = {
            Coordinate.I: xr.DataArray(column, dims="point"),
            Coordinate.J: 0,
            Coordinate.K: level,
        }
        chunk_point = {
            Coordinate.I: xr.DataArray(self.i[column], dims="point"),
            Coordinate.J: xr.DataArray(self.j[column], dims="point"),
            Coordinate.K: level,
        }
        for name, array in values.data_vars.items():
            out[name][chunk_point] = array.isel(subset_point)


def grid_like_at_depth(grid: Grid, depth: float) -> Grid:
    # Select a z-layer of the block.
    # The array [0] as the selection is important because it preserves the k
    # axis for downstream layers.
    layer = grid.isel({Coordinate.K: [0]})

    # This hack sets the reference elevation to an equivalent to depth below topography
    layer[Coordinate.Z] -= layer.depth - depth
    layer[Coordinate.DEPTH] = xr.full_like(layer[Coordinate.DEPTH], depth)
    return layer
