"""Tests for :class:`~nzcvm.grids.grid.ColumnSubset`."""

import numpy as np
import pytest
import xarray as xr
from hypothesis import assume, given
from hypothesis.extra import numpy as hnp

from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import ColumnSubset, Grid
from tests.conftest import make_grid

DIMS = (Coordinate.I, Coordinate.J, Coordinate.K)

masks = hnp.arrays(bool, hnp.array_shapes(min_dims=3, max_dims=3, max_side=5))


@given(masks)
def test_subset_is_the_masked_columns_down_to_the_deepest_point(
    values: np.ndarray,
) -> None:
    assume(values.any())
    subset = ColumnSubset.from_mask(xr.DataArray(values, dims=DIMS))

    columns = np.argwhere(values.any(axis=2))
    np.testing.assert_array_equal(np.column_stack([subset.i, subset.j]), columns)
    assert subset.levels == np.argwhere(values)[:, 2].max() + 1


@given(masks)
def test_write_replaces_exactly_the_masked_points(values: np.ndarray) -> None:
    assume(values.any())
    mask = xr.DataArray(values, dims=DIMS)
    data = xr.Dataset(
        {"v": (DIMS, np.arange(1, values.size + 1).reshape(values.shape))}
    )
    subset = ColumnSubset.from_mask(mask)

    out = data.copy(deep=True)
    subset.write(-subset.select(data), out, where=subset.select(mask))

    np.testing.assert_array_equal(out.v, np.where(values, -data.v, data.v))


def test_select_keeps_the_grid_and_cuts_its_levels() -> None:
    grid = make_grid(nx=3, ny=2, nz=5)
    grid[Coordinate.COASTLINE] = ((Coordinate.I, Coordinate.J), np.ones((3, 2)))
    mask = np.zeros((3, 2, 5), dtype=bool)
    mask[2, 1, 3] = True
    subset = ColumnSubset.from_mask(xr.DataArray(mask, dims=DIMS))

    selected = subset.select(grid)

    assert isinstance(selected, Grid)
    assert selected.attrs == grid.attrs
    assert selected.x.shape == (1, 1, 4)
    assert selected[Coordinate.COASTLINE].shape == (1, 1)
    assert selected[Coordinate.NOMINAL_DEPTH].shape == (4,)


def test_subset_rejects_an_empty_mask() -> None:
    with pytest.raises(ValueError, match="at least one point"):
        ColumnSubset.from_mask(xr.DataArray(np.zeros((2, 2, 2), bool), dims=DIMS))
