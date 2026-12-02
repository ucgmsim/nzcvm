"""The Ely and offshore layers do their extra work only where it's needed.

Each layer runs its own queries on the
:class:`~nzcvm.grids.grid.ColumnSubset` of the chunk that reaches into the
taper or the offshore body, rather than on every point of the chunk. The
tests here check the result against :mod:`tests.taper_reference`, the
layers as they were, on the synthetic dataset: a regular grid whose top
levels are inside the taper and which crosses the coastline and both
basins, and points grids at mixed depths.

The previous Ely layer handled a point outside the taper in one of two
ways, depending on the rest of its chunk. In a chunk with no point inside,
the point took the next layer's result. In a chunk with a point inside, it
took the next layer's basins composited over its tomography, two separate
queries, which can differ from the one query in the last bit of ``qp``. Now
the point always takes the next layer's result. So the tests check that
every point inside the taper or the offshore body matches the reference
exactly, and that every point outside both matches the pipeline without the
two layers exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import xarray as xr
from pyproj import CRS
from typer.testing import CliRunner

from nzcvm.config.grids.model import Projection
from nzcvm.config.layers.coastline import CoastlineConfig
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.ely import ElyLayerConfig
from nzcvm.config.layers.offshore import OffshoreBasinConfig
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import ColumnSubset, Grid
from nzcvm.grids.points import points_grid
from nzcvm.layers.coastline import CoastlineLayer
from nzcvm.layers.core import Layer
from nzcvm.layers.ely import ElyLayer
from nzcvm.layers.offshore import OffshoreModel
from nzcvm.layers.pipeline import build_pipeline
from nzcvm.models.surface import Surface
from nzcvm.qualities import Qualities
from nzcvm.query import ModelRange
from nzcvm.scripts.nzcvm_cli import app
from nzcvm.velocity_model import VelocityModel
from tests.conftest import Terminal, make_grid
from tests.taper_reference import build_reference_pipeline

REPO = Path(__file__).resolve().parents[1]
NZTM = Projection(crs=CRS.from_epsg(2193))

# ---------------------------------------------------------------------------
# The synthetic dataset, as `just synthetic` builds it, at a lower resolution
# ---------------------------------------------------------------------------


def _invoke(*args: str | Path) -> None:
    result = CliRunner().invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> VelocityModelConfig:
    """``examples/synthetic.toml`` over a freshly built synthetic root."""
    root = tmp_path_factory.mktemp("synthetic")
    samples = ("--samples", "32")
    _invoke("synthetic", "dem", root / "dem.h5", *samples)
    _invoke("surface", "convert", root / "dem.h5", root / "dem.zarr")
    _invoke("synthetic", "vs30", root / "vs30.h5", *samples)
    _invoke(
        "surface",
        "convert",
        root / "vs30.h5",
        root / "vs30.zarr",
        "--scalar-key",
        "vs30",
        "--no-flip",
    )
    _invoke("synthetic", "coastline", root / "coastline.wkb.gz")
    _invoke("synthetic", "tomography", root / "tomography.csv")
    _invoke(
        "tomography",
        "convert",
        root / "tomography.csv",
        root / "models" / "tomography.zarr",
    )
    _invoke("synthetic", "profile", root / "profile.fd_modfile")
    for basin in ("gully", "terrace"):
        _invoke("synthetic", "basin", basin, root, *samples)
        _invoke(
            "basin",
            "main",
            root / f"{basin}_outline.geojson",
            root / "dem.h5",
            root / "dem.h5",
            root / f"{basin}_basement.h5",
            "--topography",
            root / "dem.zarr",
            "--output",
            root / "models" / f"{basin}.zarr",
            "--priority",
            "1",
            "--model",
            root / "profile.fd_modfile",
        )

    text = (REPO / "examples" / "synthetic.toml").read_text()
    text = text.replace('"./synthetic/', f'"{root}/').replace(
        '"synthetic/', f'"{root}/'
    )
    path = root / "synthetic.toml"
    path.write_text(text)
    return VelocityModelConfig.read_config(path)


@pytest.fixture(scope="module")
def velocity_model(config: VelocityModelConfig) -> VelocityModel:
    return VelocityModel.from_config(config)


#: Layer orders. The synthetic config puts the offshore layer over the Ely
#: layer, and ``examples/whole_country.toml`` puts it under.
ORDERS = ("offshore_first", "ely_first")


def _layers(config: VelocityModelConfig, order: str) -> list[LayerConfig]:
    layers = list(config.layers)
    if order == "ely_first":
        ely = next(
            n for n, layer in enumerate(layers) if isinstance(layer, ElyLayerConfig)
        )
        offshore = next(
            n
            for n, layer in enumerate(layers)
            if isinstance(layer, OffshoreBasinConfig)
        )
        layers[ely], layers[offshore] = layers[offshore], layers[ely]
    return layers


@dataclass(frozen=True)
class Pipelines:
    """The pipeline, the reference and the pipeline without either taper."""

    new: Layer
    reference: Layer
    bypass: Layer
    ely: ElyLayerConfig
    offshore: OffshoreBasinConfig
    coastline: CoastlineLayer


@pytest.fixture(scope="module", params=ORDERS)
def pipelines(
    request: pytest.FixtureRequest,
    config: VelocityModelConfig,
    velocity_model: VelocityModel,
) -> Pipelines:
    layers = _layers(config, request.param)
    geometry = velocity_model.geometry
    tapers = (ElyLayerConfig, OffshoreBasinConfig)
    bypass = [layer for layer in layers if not isinstance(layer, tapers)]
    coastline_config = next(
        layer for layer in layers if isinstance(layer, CoastlineConfig)
    )
    return Pipelines(
        new=build_pipeline(geometry, layers),
        reference=build_reference_pipeline(geometry, layers),
        bypass=build_pipeline(geometry, bypass),
        ely=next(layer for layer in layers if isinstance(layer, ElyLayerConfig)),
        offshore=next(
            layer for layer in layers if isinstance(layer, OffshoreBasinConfig)
        ),
        coastline=CoastlineLayer(coastline_config, geometry, Terminal()),
    )


def _inside(pipelines: Pipelines, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """The points of *grid* inside the Ely taper and inside the offshore body."""
    grid = grid.copy()
    pipelines.coastline(grid)
    coastline = grid[Coordinate.COASTLINE]
    top = grid.isel({Coordinate.K: 0})
    vs30 = Surface.load(pipelines.ely.vs30).transform(top.x.values, top.y.values)
    ely = (
        (grid.depth < pipelines.ely.depth_t) & (coastline <= 1e-6)
    ).values & ~np.isnan(vs30)[..., np.newaxis]
    model = OffshoreModel.build(
        pipelines.offshore.basin_depth, pipelines.offshore.model
    )
    offshore = ((grid.depth < model.depth(coastline)) & (coastline > 0)).values
    return ely, offshore


def _equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _assert_matches_reference(pipelines: Pipelines, grid: Grid) -> None:
    """The pipeline agrees with the reference on *grid*, as the module says."""
    ely, offshore = _inside(pipelines, grid)
    inside = ely | offshore
    result = pipelines.new(grid.copy())
    reference = pipelines.reference(grid.copy())
    bypass = pipelines.bypass(grid.copy())
    for name in result.data_vars:
        values = result[name].values
        assert values.shape == grid.depth.shape
        assert _equal(values, reference[name].values)[inside].all(), name
        assert _equal(values, bypass[name].values)[~inside].all(), name
        # Outside, the two ways of compositing the basins agree to a bit.
        np.testing.assert_array_max_ulp(values, reference[name].values, maxulp=1)


def _assert_layers_act(pipelines: Pipelines, grid: Grid) -> None:
    """Each layer changes the result somewhere on *grid*, so the comparisons
    with the reference see its work."""
    ely, offshore = _inside(pipelines, grid)
    vs = pipelines.new(grid.copy()).vs.values
    bypass = pipelines.bypass(grid.copy()).vs.values
    assert (vs != bypass)[ely & ~offshore].any()
    assert (vs != bypass)[offshore].any()


# ---------------------------------------------------------------------------
# Against the reference: column grids
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def column_grid(velocity_model: VelocityModel) -> Grid:
    return velocity_model.grids["grid"].compute()


@pytest.mark.parametrize("chunk", [8, 64])
def test_column_grid_matches_reference(
    pipelines: Pipelines, column_grid: Grid, chunk: int
) -> None:
    """Chunk by chunk, across the coastline, the basins and the taper.

    The small chunks include some entirely offshore and some entirely
    onshore.
    """
    ely, offshore = _inside(pipelines, column_grid)
    # The grid has the cases the layers subset: levels and columns inside
    # each, and outside both.
    assert ely.any() and offshore.any() and (~(ely | offshore)).any()
    assert not ely[..., -1].any() and ely[..., 0].any()
    _assert_layers_act(pipelines, column_grid)
    sides = set()
    for i in range(0, column_grid.sizes[Coordinate.I], chunk):
        for j in range(0, column_grid.sizes[Coordinate.J], chunk):
            block = column_grid.isel(
                {
                    Coordinate.I: slice(i, i + chunk),
                    Coordinate.J: slice(j, j + chunk),
                }
            )
            _assert_matches_reference(pipelines, block)
            offshore_columns = _offshore_points(pipelines, block)
            sides.add((offshore_columns.all(), (~offshore_columns).all()))
    if chunk == 8:
        assert sides == {(True, False), (False, True), (False, False)}


# ---------------------------------------------------------------------------
# Against the reference: points grids
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dem(config: VelocityModelConfig) -> Surface:
    return Surface.load(config.grid.surface)  # ty: ignore[unresolved-attribute]


def _points(
    velocity_model: VelocityModel,
    dem: Surface,
    n: int,
    depths: tuple[float, float],
    seed: int = 0,
) -> Grid:
    """*n* points uniform over the model's footprint and the depth range."""
    rng = np.random.default_rng(seed)
    x_min, y_min, x_max, y_max = velocity_model.geometry.bounds
    x = rng.uniform(x_min, x_max, n)
    y = rng.uniform(y_min, y_max, n)
    ground = dem.transform(x, y, extrapolate=True)
    return points_grid(x, y, ground + rng.uniform(*depths, n), dem, NZTM)


def test_mixed_depth_points_match_reference(
    pipelines: Pipelines, velocity_model: VelocityModel, dem: Surface
) -> None:
    grid = _points(velocity_model, dem, 2000, (0.0, 3000.0))
    ely, offshore = _inside(pipelines, grid)
    assert ely.any() and offshore.any() and (~(ely | offshore)).any()
    _assert_layers_act(pipelines, grid)
    _assert_matches_reference(pipelines, grid)


@pytest.mark.parametrize(
    "case", ["none", "every", "one_ely", "one_offshore", "offshore", "onshore"]
)
def test_points_edge_cases_match_reference(
    pipelines: Pipelines, velocity_model: VelocityModel, dem: Surface, case: str
) -> None:
    """Points outside both layers, points that all need one, exactly one
    point that needs one, and points all offshore or all onshore."""
    grid = _points(velocity_model, dem, 600, (0.0, 1500.0), seed=1)
    ely, offshore = (mask.ravel() for mask in _inside(pipelines, grid))
    deep = grid.depth.values.ravel() > 1200.0
    keep = {
        "none": ~(ely | offshore),
        "every": ely | offshore,
        "one_ely": deep | (np.cumsum(ely) == 1) & ely,
        "one_offshore": deep | (np.cumsum(offshore) == 1) & offshore,
        "offshore": _offshore_points(pipelines, grid),
        "onshore": ~_offshore_points(pipelines, grid),
    }[case]
    grid = grid.isel({Coordinate.I: np.flatnonzero(keep)})
    ely, offshore = (mask.ravel() for mask in _inside(pipelines, grid))
    expected = {
        "none": (0, 0),
        "every": (None, None),
        "one_ely": (1, 0),
        "one_offshore": (0, 1),
        "offshore": (0, None),
        "onshore": (None, 0),
    }[case]
    for mask, count in zip((ely, offshore), expected, strict=True):
        if count is None:
            assert mask.any()
        else:
            assert mask.sum() == count
    if case == "every":
        assert (ely | offshore).all()
    _assert_matches_reference(pipelines, grid)


def _offshore_points(pipelines: Pipelines, grid: Grid) -> np.ndarray:
    grid = grid.copy()
    pipelines.coastline(grid)
    return (grid[Coordinate.COASTLINE] > 0).values.ravel()


# ---------------------------------------------------------------------------
# The extra queries run on the subset alone
# ---------------------------------------------------------------------------


@dataclass
class _RecorderConfig(LayerConfig):
    type: Literal["_recorder"] = "_recorder"


class _Recorder(Layer[_RecorderConfig]):
    """Passes each call on to *next_layer*, recording its range and size."""

    def __init__(self, next_layer: Layer) -> None:
        super().__init__(_RecorderConfig(), None, next_layer)
        self.calls: list[tuple[ModelRange, int]] = []

    def __call__(
        self, grid: Grid, model_range: ModelRange = ModelRange.ALL
    ) -> Qualities:
        self.calls.append((model_range, grid.depth.size))
        return self.next_layer(grid, model_range)


def test_ely_queries_only_the_points_inside_the_taper(
    config: VelocityModelConfig, velocity_model: VelocityModel, dem: Surface
) -> None:
    """One shallow onshore point among deep ones: only it takes the taper's
    queries, and the rest take the one query they'd take anyway."""
    geometry = velocity_model.geometry
    ely = next(layer for layer in config.layers if isinstance(layer, ElyLayerConfig))
    query = next(
        layer for layer in config.layers if isinstance(layer, QueryLayerConfig)
    )
    coastline = next(
        layer for layer in config.layers if isinstance(layer, CoastlineConfig)
    )
    recorder = _Recorder(build_pipeline(geometry, [query]))
    layer = ElyLayer(ely, geometry, recorder)

    grid = _points(velocity_model, dem, 200, (0.0, 3000.0), seed=2)
    CoastlineLayer(coastline, geometry, Terminal())(grid)
    depth = grid.depth.values.ravel()
    inland = (grid[Coordinate.COASTLINE] < -1000.0).values.ravel()
    one = np.flatnonzero(inland & (depth < ely.depth_t))[0]
    keep = (depth > ely.depth_t) | (np.arange(depth.size) == one)
    grid = grid.isel({Coordinate.I: np.flatnonzero(keep)})
    layer(grid)

    assert sorted(recorder.calls, key=str) == sorted(
        [
            (ModelRange.ALL, grid.depth.size),
            (ModelRange.BASINS, 1),
            # The background and the reference rock at depth_t.
            (ModelRange.TOMOGRAPHY, 1),
            (ModelRange.TOMOGRAPHY, 1),
        ],
        key=str,
    )


# ---------------------------------------------------------------------------
# ColumnSubset
# ---------------------------------------------------------------------------


def _mask(values: np.ndarray) -> xr.DataArray:
    return xr.DataArray(values, dims=(Coordinate.I, Coordinate.J, Coordinate.K))


def test_subset_keeps_columns_with_a_point_down_to_the_deepest() -> None:
    mask = np.zeros((3, 2, 5), dtype=bool)
    mask[0, 1, :2] = True
    mask[2, 0, 3] = True
    subset = ColumnSubset.from_mask(_mask(mask))
    np.testing.assert_array_equal(subset.i, [0, 2])
    np.testing.assert_array_equal(subset.j, [1, 0])
    # Down to level 3, the deepest true point, from the top.
    assert subset.levels == 4
    np.testing.assert_array_equal(subset.mask[:, 0], mask[[0, 2], [1, 0], :4])


def test_subset_selects_and_scatters_back() -> None:
    grid = make_grid(nx=3, ny=2, nz=5)
    rng = np.random.default_rng(0)
    grid["x"] = grid.x.copy(data=rng.uniform(size=grid.x.shape).astype(np.float32))
    grid[Coordinate.COASTLINE] = (
        (Coordinate.I, Coordinate.J),
        rng.uniform(size=(3, 2)).astype(np.float32),
    )
    mask = rng.uniform(size=grid.x.shape) < 0.3
    subset = ColumnSubset.from_mask(_mask(mask))

    selected = subset.select(grid)
    assert isinstance(selected, Grid)
    shape = (len(subset.i), 1, subset.levels)
    assert selected.x.shape == shape
    assert selected[Coordinate.COASTLINE].shape == shape[:2]
    np.testing.assert_array_equal(
        selected.x.values[:, 0], grid.x.values[subset.i, subset.j, : subset.levels]
    )
    np.testing.assert_array_equal(
        selected[Coordinate.NOMINAL_DEPTH].values,
        grid[Coordinate.NOMINAL_DEPTH].values[: subset.levels],
    )
    assert selected.attrs == grid.attrs

    # Scattering the selection back, doubled, doubles the masked points only.
    out = grid[["x"]].copy(deep=True)
    doubled = selected[["x"]].copy(deep=True)
    doubled["x"] = doubled.x * 2
    subset.scatter(doubled, out, where=subset.mask)
    np.testing.assert_array_equal(
        out.x.values, np.where(mask, 2 * grid.x.values, grid.x.values)
    )


def test_subset_of_a_points_grid_is_the_points() -> None:
    mask = np.zeros((6, 1, 1), dtype=bool)
    mask[[1, 4]] = True
    subset = ColumnSubset.from_mask(_mask(mask))
    np.testing.assert_array_equal(subset.i, [1, 4])
    assert subset.levels == 1
    assert subset.mask.all()


def test_subset_does_not_need_depth_to_increase_with_k() -> None:
    """A true point below a false one still lands inside the subset."""
    mask = np.zeros((1, 1, 4), dtype=bool)
    mask[0, 0, [0, 2]] = True
    subset = ColumnSubset.from_mask(_mask(mask))
    assert subset.levels == 3
    np.testing.assert_array_equal(subset.mask.ravel(), [True, False, True])


def test_subset_rejects_an_empty_mask() -> None:
    with pytest.raises(ValueError, match="at least one point"):
        ColumnSubset.from_mask(_mask(np.zeros((2, 2, 2), dtype=bool)))


def test_subset_rejects_variables_not_on_columns() -> None:
    subset = ColumnSubset.from_mask(_mask(np.ones((2, 2, 2), dtype=bool)))
    data = xr.Dataset({"v": ((Coordinate.K, Coordinate.I), np.zeros((2, 2)))})
    with pytest.raises(ValueError, match="doesn't lead with"):
        subset.select(data)
