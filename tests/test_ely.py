"""Numerical tests for the Ely et al. (2010) GTL taper.

Covers the profile in :mod:`nzcvm.ely_taper` and the branch logic of
:class:`~nzcvm.layers.ely.ElyLayer`. The layer tests run over a stub next
layer with constant tomography and (optionally) basin qualities, and a
constant Vs30 surface written to a temporary Zarr store.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import shapely
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.ely import ElyLayerConfig
from nzcvm.coordinates import Coordinate
from nzcvm.ely_taper import VP_FROM_VS_RELATION, ely_vs_profile
from nzcvm.grids.grid import Grid
from nzcvm.layers.core import Layer
from nzcvm.layers.ely import ElyLayer
from nzcvm.qualities import Qualities, QualitiesSchema
from nzcvm.query import ModelRange
from tests.conftest import assert_columns_independent, make_grid

DEPTH_T = 350.0
VS30 = 400.0
VP_T = 4000.0
VS_T = 2000.0

#: (rho, vp, vs, qp, qs) of the stub tomography and basin.
TOMOGRAPHY = (2400.0, VP_T, VS_T, 200.0, 100.0)
BASIN = (1800.0, 1600.0, 300.0, 60.0, 30.0)
NAMES = ("rho", "vp", "vs", "qp", "qs")


def _profile(depths: np.ndarray) -> Qualities:
    depth = xr.DataArray(
        np.asarray(depths, dtype=np.float64).reshape(1, 1, -1), dims=("i", "j", "k")
    )
    scalar = xr.DataArray(np.ones((1, 1)), dims=("i", "j"))
    result = ely_vs_profile(
        depth, scalar * VS30, scalar * VP_T, scalar * VS_T, depth_t=DEPTH_T
    )
    return result.isel(i=0, j=0)


# ---------------------------------------------------------------------------
# ely_vs_profile
# ---------------------------------------------------------------------------


def test_profile_at_surface_is_half_the_vs30_relation() -> None:
    surface = _profile(np.array([0.0]))
    vp_vs30 = float(VP_FROM_VS_RELATION(xr.DataArray(VS30)))
    assert float(surface.vs[0]) == pytest.approx(0.5 * VS30, rel=1e-6)
    assert float(surface.vp[0]) == pytest.approx(0.5 * vp_vs30, rel=1e-5)


def test_profile_meets_tomography_at_depth_t() -> None:
    bottom = _profile(np.array([DEPTH_T]))
    assert float(bottom.vs[0]) == pytest.approx(VS_T, rel=1e-6)
    assert float(bottom.vp[0]) == pytest.approx(VP_T, rel=1e-6)


def test_profile_interior_values() -> None:
    depths = np.array([0.0, 30.0, 175.0, 350.0])
    result = _profile(depths)
    # Pinned values from the current code.
    np.testing.assert_allclose(
        result.vs.values, [200.0, 660.222, 1531.8615, 2000.0], rtol=1e-5
    )
    np.testing.assert_allclose(
        result.vp.values, [832.00635, 2150.552, 3492.5498, 4000.0], rtol=1e-5
    )
    np.testing.assert_allclose(
        result.rho.values, [1091.9526, 1969.374, 2317.0644, 2393.344], rtol=1e-5
    )


def test_profile_q_scales_with_vs() -> None:
    result = _profile(np.array([0.0, 30.0, 175.0, 350.0]))
    np.testing.assert_allclose(result.qs.values, 0.05 * result.vs.values, rtol=1e-6)
    np.testing.assert_allclose(result.qp.values, 0.1 * result.vs.values, rtol=1e-6)
    np.testing.assert_array_equal(result.alpha.values, 1.0)


# ---------------------------------------------------------------------------
# ElyLayer
# ---------------------------------------------------------------------------

#: Node depths of the test grid. The last two are at and below DEPTH_T.
Z = np.array([0.0, 30.0, 175.0, DEPTH_T, 450.0])

#: x of a column outside the Vs30 surface, where Vs30 is NaN.
X_OUTSIDE = 5000.0


@dataclass
class _StubConfig(LayerConfig):
    type: Literal["_ely_stub"] = "_ely_stub"


class _Stub(Layer[_StubConfig]):
    """Constant tomography, with a basin under ``x < 0``.

    The basin fills those columns down to *basin_bottom*, exclusive. It
    keys on ``x``, as a model does, since the layer may pass on only some
    of a chunk's columns. Records the model range and size of every call
    in :attr:`calls`.
    """

    def __init__(self, basin_bottom: float = np.inf) -> None:
        super().__init__(_StubConfig(), None, None)  # ty: ignore[invalid-argument-type]
        self.basin_bottom = basin_bottom
        self.calls: list[tuple[ModelRange, int]] = []

    def __call__(
        self, grid: Grid, model_range: ModelRange = ModelRange.ALL
    ) -> Qualities:
        self.calls.append((model_range, grid.depth.size))
        like = xr.zeros_like(grid.z, dtype=np.float32)
        basin = (grid.x < 0) & (grid.depth < self.basin_bottom)
        values: dict[str, xr.DataArray] = {}
        for name, tomo, bas in zip(NAMES, TOMOGRAPHY, BASIN, strict=True):
            if model_range == ModelRange.TOMOGRAPHY:
                values[name] = like + tomo
            elif model_range == ModelRange.BASINS:
                values[name] = like + xr.where(basin, bas, 0.0)
            else:
                values[name] = like + xr.where(basin, bas, tomo)
        if model_range == ModelRange.BASINS:
            alpha = like + xr.where(basin, 1.0, 0.0)
        else:
            alpha = like + 1.0
        return QualitiesSchema.new(**values, alpha=alpha)


#: The extent of the Vs30 surface in :func:`vs30_path`, as the layer's geometry.
VS30_EXTENT = shapely.box(-1000.0, -1000.0, 1000.0, 1000.0)


@pytest.fixture(scope="module")
def vs30_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A constant Vs30 surface over -1000 <= x, y <= 1000 (identity frame)."""
    nodes = np.array([-1000.0, 0.0, 1000.0])
    surface = xr.Dataset(
        {"z": (("y", "x"), np.full((3, 3), VS30, dtype=np.float32))},
        coords={"x": nodes, "y": nodes},
        attrs={"frame": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "crs": "EPSG:2193"},
    )
    path = tmp_path_factory.mktemp("vs30") / "vs30.zarr"
    surface.to_zarr(path, mode="w")
    return path


def _grid(
    coastline: list[float],
    x: list[float] | None = None,
    z: np.ndarray = Z,
) -> Grid:
    """Columns along ``i`` at depths *z*, with per-column coastline and x.

    *z* is the depths of every column, or of each column along its first
    axis.
    """
    n = len(coastline)
    nz = z.shape[-1]
    grid = make_grid(nx=n, ny=1, nz=nz)
    shape = (n, 1, nz)
    depth = np.broadcast_to(z.reshape(-1, 1, nz).astype(np.float32), shape).copy()
    grid["depth"] = grid.depth.copy(data=depth)
    grid["z"] = grid.z.copy(data=-depth)
    xs = np.zeros(n) if x is None else np.asarray(x)
    grid["x"] = grid.x.copy(
        data=np.broadcast_to(xs.astype(np.float32)[:, None, None], shape).copy()
    )
    grid[Coordinate.COASTLINE] = (
        (Coordinate.I, Coordinate.J),
        np.asarray(coastline, dtype=np.float32).reshape(n, 1),
    )
    return grid.assign_coords(k=np.arange(nz))


def _layer(vs30_path: Path, stub: _Stub) -> ElyLayer:
    config = ElyLayerConfig(vs30=vs30_path, depth_t=DEPTH_T)
    return ElyLayer(config, VS30_EXTENT, stub)


def _column(result: Qualities, i: int, name: str) -> np.ndarray:
    return result[name].isel(i=i, j=0).values


def test_layer_tapers_onshore_column_above_depth_t(vs30_path: Path) -> None:
    result = _layer(vs30_path, _Stub())(_grid(coastline=[0.0]))
    expected = _profile(Z[:3])
    for name in NAMES:
        np.testing.assert_allclose(
            _column(result, 0, name)[:3], expected[name].values, rtol=1e-5
        )
    # At and below depth_t the next layer's values stand.
    for name, value in zip(NAMES, TOMOGRAPHY, strict=True):
        np.testing.assert_allclose(_column(result, 0, name)[3:], value, rtol=1e-6)


def test_layer_leaves_offshore_column_untouched(vs30_path: Path) -> None:
    result = _layer(vs30_path, _Stub())(_grid(coastline=[0.0, 5000.0]))
    assert _column(result, 0, "vs")[0] == pytest.approx(0.5 * VS30, rel=1e-5)
    for name, value in zip(NAMES, TOMOGRAPHY, strict=True):
        np.testing.assert_allclose(_column(result, 1, name), value, rtol=1e-6)


def test_layer_leaves_nan_vs30_column_untouched(vs30_path: Path) -> None:
    grid = _grid(coastline=[0.0, 0.0], x=[0.0, X_OUTSIDE])
    result = _layer(vs30_path, _Stub())(grid)
    assert _column(result, 0, "vs")[0] == pytest.approx(0.5 * VS30, rel=1e-5)
    for name, value in zip(NAMES, TOMOGRAPHY, strict=True):
        column = _column(result, 1, name)
        assert not np.isnan(column).any(), name
        np.testing.assert_allclose(column, value, rtol=1e-6)


def test_layer_skips_chunk_below_depth_t(vs30_path: Path) -> None:
    stub = _Stub()
    grid = _grid(coastline=[0.0], z=np.array([DEPTH_T, 450.0]))
    result = _layer(vs30_path, stub)(grid)
    assert stub.calls == [(ModelRange.ALL, 2)]
    for name, value in zip(NAMES, TOMOGRAPHY, strict=True):
        np.testing.assert_allclose(_column(result, 0, name), value, rtol=1e-6)


def test_layer_skips_offshore_chunk(vs30_path: Path) -> None:
    stub = _Stub()
    result = _layer(vs30_path, stub)(_grid(coastline=[5000.0]))
    assert stub.calls == [(ModelRange.ALL, len(Z))]
    np.testing.assert_allclose(_column(result, 0, "vs"), VS_T, rtol=1e-6)


def test_layer_basins_range_bypasses_taper(vs30_path: Path) -> None:
    stub = _Stub()
    grid = _grid(coastline=[0.0], x=[-1.0])
    result = _layer(vs30_path, stub)(grid, ModelRange.BASINS)
    assert stub.calls == [(ModelRange.BASINS, len(Z))]
    np.testing.assert_allclose(_column(result, 0, "vs"), BASIN[2], rtol=1e-6)
    np.testing.assert_allclose(_column(result, 0, "alpha"), 1.0)


def test_layer_keeps_basin_filling_the_taper(vs30_path: Path) -> None:
    grid = _grid(coastline=[0.0, 0.0], x=[-1.0, -1.0])
    result = _layer(vs30_path, _Stub())(grid)
    for i in range(2):
        for name, value in zip(NAMES, BASIN, strict=True):
            np.testing.assert_allclose(_column(result, i, name), value, rtol=1e-6)


def test_layer_tapers_tomography_under_basin(vs30_path: Path) -> None:
    # The basin covers the top two nodes of every column in the chunk; the
    # taper still applies to the tomography beneath it, above depth_t.
    stub = _Stub(basin_bottom=100.0)
    result = _layer(vs30_path, stub)(_grid(coastline=[0.0], x=[-1.0]))
    for name, value in zip(NAMES, BASIN, strict=True):
        np.testing.assert_allclose(_column(result, 0, name)[:2], value, rtol=1e-6)
    expected = _profile(Z[2:3])
    for name in NAMES:
        np.testing.assert_allclose(
            _column(result, 0, name)[2:3], expected[name].values, rtol=1e-5
        )
    for name, value in zip(NAMES, TOMOGRAPHY, strict=True):
        np.testing.assert_allclose(_column(result, 0, name)[3:], value, rtol=1e-6)


def test_layer_blends_basins_and_tapers_the_rest(vs30_path: Path) -> None:
    grid = _grid(coastline=[0.0, 0.0], x=[-1.0, 0.0])
    result = _layer(vs30_path, _Stub())(grid)
    # The basin column keeps the basin, unaffected by the taper.
    for name, value in zip(NAMES, BASIN, strict=True):
        np.testing.assert_allclose(_column(result, 0, name), value, rtol=1e-6)
    # The taper acts on the basin-free column above depth_t.
    expected = _profile(Z[:3])
    for name in NAMES:
        np.testing.assert_allclose(
            _column(result, 1, name)[:3], expected[name].values, rtol=1e-5
        )
    np.testing.assert_allclose(_column(result, 1, "vs")[3:], VS_T, rtol=1e-6)


def test_layer_queries_only_the_columns_in_the_taper(vs30_path: Path) -> None:
    """One shallow onshore column among deep ones takes the taper's queries,
    down to its deepest level inside the taper."""
    z = np.stack([Z, Z + 1000.0, Z + 1000.0, Z + 1000.0])
    stub = _Stub()
    _layer(vs30_path, stub)(_grid(coastline=[0.0] * 4, z=z))
    assert Counter(stub.calls) == Counter(
        [
            (ModelRange.ALL, z.size),
            (ModelRange.BASINS, 3),
            # The reference rock at depth_t, then the background.
            (ModelRange.TOMOGRAPHY, 1),
            (ModelRange.TOMOGRAPHY, 3),
        ]
    )


@given(
    columns=st.lists(
        st.tuples(
            st.sampled_from([-1.0, 0.0, X_OUTSIDE]),  # x: basin, rock, no Vs30
            st.sampled_from([-100.0, 0.0, 5000.0]),  # coastline distance
        ),
        min_size=1,
        max_size=4,
    ),
    nz=st.integers(1, 4),
    data=st.data(),
    basin_bottom=st.sampled_from([np.inf, 100.0]),
    model_range=st.sampled_from([ModelRange.ALL, ModelRange.TOMOGRAPHY]),
)
def test_column_result_does_not_depend_on_the_chunk(
    vs30_path: Path,
    columns: list[tuple[float, float]],
    nz: int,
    data: st.DataObject,
    basin_bottom: float,
    model_range: ModelRange,
) -> None:
    """Each column of a chunk gets what it gets in a chunk of its own."""
    x, coastline = map(list, zip(*columns, strict=True))
    depths = hnp.arrays(np.float64, (len(x), nz), elements=st.floats(0.0, 500.0))
    grid = _grid(coastline=coastline, x=x, z=data.draw(depths))
    assert_columns_independent(
        _layer(vs30_path, _Stub(basin_bottom)), grid, model_range
    )
