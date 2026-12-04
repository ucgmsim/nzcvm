"""The xarray wrappers of the layer pipeline as they were before the fast path.

``test_qualities_fast_path.py`` checks :mod:`nzcvm.qualities`,
:meth:`~nzcvm.models.model.ModelTree.query_many` and the layers that build
:class:`~nzcvm.qualities.Qualities` against these, which build every
:class:`~nzcvm.qualities.Qualities` through
:class:`~nzcvm.qualities.QualitiesSchema`.  The bodies are the previous code,
unchanged.  :func:`use_reference` swaps them all in, to run the pipeline as
it was.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm import qualities
from nzcvm.components import Component
from nzcvm.coordinates import Coordinate
from nzcvm.ely_taper import _ely_vs_profile
from nzcvm.grids.grid import ColumnSubset
from nzcvm.interpolation import step_interpolator
from nzcvm.layers import backus, dummy, ely
from nzcvm.layers.offshore import OffshoreModel
from nzcvm.models.model import ModelTree
from nzcvm.qualities import Qualities, QualitiesSchema
from nzcvm.query import ModelRange


def make_qualities(components: Any, coords: Any = None) -> Qualities:
    """``QualitiesSchema.new``, as the layers called it."""
    return QualitiesSchema.new(**components)


def _blend_raw(lhs_arr: np.ndarray, rhs_arr: np.ndarray) -> np.ndarray:
    shape = lhs_arr.shape  # (*spatial, 6)
    n = lhs_arr[..., 0].size  # product of all spatial dims
    flat_lhs = np.ascontiguousarray(lhs_arr.reshape(n, 6), dtype=np.float32)
    flat_rhs = np.ascontiguousarray(rhs_arr.reshape(n, 6), dtype=np.float32)
    return _nzcvm.blend_many(flat_lhs, flat_rhs).reshape(shape)


def blend(
    lhs: Qualities,
    rhs: Qualities,
    out: Qualities | None = None,
    where: np.ndarray | None = None,
) -> Qualities:
    component_names = list(Component)

    lhs_da = xr.concat(
        [lhs[c] for c in component_names],
        dim=xr.DataArray(component_names, dims="component", name="component"),
    )
    rhs_da = xr.concat(
        [rhs[c] for c in component_names],
        dim=xr.DataArray(component_names, dims="component", name="component"),
    )

    result_da = xr.apply_ufunc(
        _blend_raw,
        lhs_da,
        rhs_da,
        input_core_dims=[["component"], ["component"]],
        output_core_dims=[["component"]],
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={"output_sizes": {"component": len(component_names)}},
    )
    result_da = result_da.assign_coords(component=component_names)
    result = QualitiesSchema.from_dataset(result_da.to_dataset("component"))

    if out is None:
        return result

    for c in component_names:
        if where is None:
            np.copyto(out[c].values, result[c].values)
        else:
            np.copyto(out[c].values, result[c].values, where=where)
    return out


def query_many(
    self: ModelTree,
    x: xr.DataArray,
    y: xr.DataArray,
    z: xr.DataArray,
    depth: xr.DataArray,
    *,
    model_range: ModelRange = ModelRange.ALL,
) -> Qualities | xr.Dataset:
    x, y, z, depth = xr.broadcast(x, y, z, depth)
    darr = xr.apply_ufunc(
        self._query_many_raw,
        x,
        y,
        z,
        depth,
        input_core_dims=[[], [], [], []],
        output_core_dims=[["component"]],
        kwargs={"model_range": model_range},
    )
    dset = darr.assign_coords(component=list(Component)).to_dataset(dim="component")
    if dset.vs.dims == ("i", "j", "k"):
        return QualitiesSchema.from_dataset(dset)
    return dset


def offshore_qualities(self: OffshoreModel, depths: xr.DataArray) -> Qualities:
    darr = xr.apply_ufunc(
        step_interpolator,
        depths,
        input_core_dims=[[]],
        output_core_dims=[["component"]],
        kwargs={"xp": self.model_top_depths, "fp": self.model_qualities},
        output_sizes={"component": len(list(Component))},
        output_dtypes=[depths.dtype],
    )
    dset = darr.assign_coords(component=list(Component)).to_dataset(dim="component")

    return QualitiesSchema.from_dataset(dset)


def ely_vs_profile(
    depth: xr.DataArray,
    vs30: xr.DataArray,
    vp_at_z_t: xr.DataArray,
    vs_at_z_t: xr.DataArray,
    depth_t: float,
) -> Qualities:
    dset = _ely_vs_profile(depth, vs30, vp_at_z_t, vs_at_z_t, depth_t)
    return QualitiesSchema.from_dataset(dset)


def select[D: xr.Dataset](self: ColumnSubset, data: D) -> D:
    if Coordinate.K in data.dims:
        data = data.isel({Coordinate.K: slice(0, self.levels)})
    variables = {
        name: self._take(array.variable) for name, array in data.data_vars.items()
    }
    coords = {
        name: coord.variable
        for name, coord in data.coords.items()
        if Coordinate.I not in coord.dims and Coordinate.J not in coord.dims
    }
    return type(data)(variables, coords=coords, attrs=data.attrs)


def scatter(
    self: ColumnSubset, values: xr.Dataset, out: xr.Dataset, where: np.ndarray
) -> None:
    column, _, level = np.nonzero(where)
    i, j = self.i[column], self.j[column]
    dims = (Coordinate.I, Coordinate.J, Coordinate.K)
    for name, array in values.data_vars.items():
        target = out[name].transpose(*dims).values
        target[i, j, level] = array.transpose(*dims).values[column, 0, level]


def use_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swap the reference wrappers in for the fast ones, everywhere they run."""
    monkeypatch.setattr(qualities, "blend", blend)
    monkeypatch.setattr(ModelTree, "query_many", query_many)
    monkeypatch.setattr(OffshoreModel, "qualities", offshore_qualities)
    monkeypatch.setattr(ely, "ely_vs_profile", ely_vs_profile)
    monkeypatch.setattr(ColumnSubset, "select", select)
    monkeypatch.setattr(ColumnSubset, "scatter", scatter)
    monkeypatch.setattr(backus, "make_qualities", make_qualities)
    monkeypatch.setattr(dummy, "make_qualities", make_qualities)
