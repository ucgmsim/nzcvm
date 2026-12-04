import dataclasses
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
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

    @classmethod
    def from_dataset(cls, dataset: xr.Dataset) -> Grid:
        """Parses, validates, and builds a Grid from a standard xr.Dataset."""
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

    A layer that has extra work to do at only some points of a chunk can
    run that work on a subset of the chunk containing them, then write the
    results back into a result for the whole chunk.  The subset contains
    every column with at least one such point, from the top level down to
    the deepest level any of them reaches, so each column of the subset
    keeps its top (``k == 0``) and is unbroken below it.  The subset lays
    the columns out along ``i``, with ``j`` of length one, like a
    :mod:`points grid <nzcvm.grids.points>` of columns: a column grid
    becomes ``(n, 1, levels)`` and a points grid ``(n, 1, 1)``.

    The selection drops lateral neighbours, and the levels below the
    deepest selected one, so whatever runs on the subset must read no more
    than each point and the column above it.

    Attributes
    ----------
    i, j :
        Indices of the selected columns along ``i`` and ``j`` in the chunk.
    levels :
        Number of levels kept from the top of each column.
    mask :
        The mask that :meth:`from_mask` selected the subset with, on the
        subset: a boolean array of shape ``(n, 1, levels)``.
    """

    i: np.ndarray
    j: np.ndarray
    levels: int
    mask: np.ndarray

    @classmethod
    def from_mask(cls, mask: xr.DataArray) -> Self:
        """Select the columns and levels holding the points in *mask*.

        Parameters
        ----------
        mask :
            Boolean mask on the chunk's ``(i, j, k)`` dims, true at the
            points to select.

        Returns
        -------
        ColumnSubset
            The subset of every column with a true point, down to the
            deepest true point in any of them.

        Raises
        ------
        ValueError
            If *mask* has no true point.
        """
        values = np.asarray(mask.transpose(Coordinate.I, Coordinate.J, Coordinate.K))
        level_any = values.any(axis=(0, 1))
        if not level_any.any():
            raise ValueError("A column subset needs at least one point.")
        levels = int(np.flatnonzero(level_any)[-1]) + 1
        i, j = np.nonzero(values.any(axis=2))
        return cls(i, j, levels, values[i, j, :levels][:, np.newaxis])

    def _take(self, variable: xr.Variable) -> xr.Variable:
        if variable.dims[:2] != (Coordinate.I, Coordinate.J):
            raise ValueError(
                f"Can't select columns of a variable on {variable.dims}, "
                "which doesn't lead with (i, j)."
            )
        # Fancy indexing copies, so the result owns writable memory.
        values = np.asarray(variable.values)[self.i, self.j][:, np.newaxis]
        return xr.Variable(variable.dims, values, attrs=variable.attrs)

    def select[D: xr.Dataset](self, data: D) -> D:
        """Cut the subset out of *data*, a grid chunk or the qualities on one.

        Parameters
        ----------
        data :
            Dataset whose variables lie on ``(i, j)`` or ``(i, j, k)``, in
            that order, over the chunk the subset came from.

        Returns
        -------
        Dataset
            *data*'s variables on the subset's columns and levels, with the
            same type and attributes as *data*.  It drops coordinates along
            ``i`` or ``j``, and cuts those along ``k`` down to the subset's
            levels.

        Raises
        ------
        ValueError
            If a variable doesn't lie on ``(i, j)`` first.
        """
        if Coordinate.K in data.dims:
            data = data.isel({Coordinate.K: slice(0, self.levels)})
        # Variables rather than data arrays, which would each carry and
        # check the dataset's coordinates.
        variables = {name: self._take(data.variables[name]) for name in data.data_vars}
        coords = {
            name: data.variables[name]
            for name in data.coords
            if not {Coordinate.I, Coordinate.J} & set(data.variables[name].dims)
        }
        return type(data)(variables, coords=coords, attrs=data.attrs)

    def scatter(self, values: xr.Dataset, out: xr.Dataset, where: np.ndarray) -> None:
        """Write *values*, computed on the subset, back into *out* in place.

        Parameters
        ----------
        values :
            Results on the subset, with variables on ``(i, j, k)``.
        out :
            Results on the chunk the subset came from, with the same
            variables on ``(i, j, k)``.  This writes into each variable's
            array in place.
        where :
            Boolean array of the subset's shape, true where *values* should
            replace *out*.  Elsewhere *out* keeps its values.
        """
        column, _, level = np.nonzero(where)
        i, j = self.i[column], self.j[column]
        dims = (Coordinate.I, Coordinate.J, Coordinate.K)
        for name in values.data_vars:
            # The variable's memory, or a view of it, so this writes into it.
            target = out.variables[name].transpose(*dims).values
            source = values.variables[name].transpose(*dims).values
            target[i, j, level] = source[column, 0, level]


def grid_like_at_depth(grid: Grid, depth: float) -> Grid:
    # Select a z-layer of the block.
    # The array [0] as the selection is important because it preserves the k
    # axis for downstream layers.
    layer = grid.isel({Coordinate.K: [0]})

    # This hack sets the reference elevation to an equivalent to depth below topography
    layer[Coordinate.Z] -= layer.depth - depth
    layer[Coordinate.DEPTH] = xr.full_like(layer[Coordinate.DEPTH], depth)
    return layer
