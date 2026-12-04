"""The pipeline's xarray wrappers build the same results without the overhead.

:func:`~nzcvm.qualities.make_qualities`, :func:`~nzcvm.qualities.blend`,
:meth:`~nzcvm.models.model.ModelTree.query_many` and the layers that build
:class:`~nzcvm.qualities.Qualities` skip xarray's alignment and the schema's
validation in the hot paths.  The tests here check them against
:mod:`tests.qualities_reference`, the code as it was, for bit-identical values
and identical dims, coordinates and attributes: the wrappers on their own,
on the layouts the layers give them, and the whole pipeline on the synthetic
dataset.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from pyproj import CRS

from nzcvm import qualities
from nzcvm.config.grids.model import Projection
from nzcvm.config.layers.backus import BackusAveragedLayerConfig
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.ely import ElyLayerConfig
from nzcvm.config.layers.offshore import OffshoreBasinConfig
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import Grid
from nzcvm.grids.points import points_grid
from nzcvm.layers.backus import BackusAveragedLayer
from nzcvm.layers.dummy import constant
from nzcvm.layers.pipeline import build_pipeline, execute_model_pipeline
from nzcvm.models.model import ModelTree
from nzcvm.models.surface import Surface
from nzcvm.qualities import COMPONENTS, DIMS, Qualities, QualitiesSchema
from nzcvm.velocity_model import VelocityModel
from tests import qualities_reference as reference
from tests.conftest import make_grid

NZTM = Projection(crs=CRS.from_epsg(2193))


def _assert_bit_identical(result: xr.Dataset, expected: xr.Dataset) -> None:
    """Same type, dims, coordinates and attributes, and the same bits."""
    assert type(result) is type(expected)
    xr.testing.assert_identical(result, expected)
    assert list(result.data_vars) == list(expected.data_vars)
    for name in expected.data_vars:
        values, expected_values = result[name].values, expected[name].values
        assert values.dtype == expected_values.dtype, name
        assert np.array_equal(
            np.ascontiguousarray(values).view(np.uint8),
            np.ascontiguousarray(expected_values).view(np.uint8),
        ), name


# ---------------------------------------------------------------------------
# make_qualities
# ---------------------------------------------------------------------------


def _chunk_coords(shape: tuple[int, int, int]) -> dict:
    """Coordinates like a grid chunk's after the coastline layer."""
    return {
        Coordinate.I: np.arange(shape[0]) + 3,
        Coordinate.J: np.arange(shape[1]),
        Coordinate.K: np.arange(shape[2]),
        Coordinate.NOMINAL_DEPTH: (Coordinate.K, np.linspace(0, 1, shape[2])),
        Coordinate.COASTLINE: (DIMS, np.zeros(shape, dtype=np.float32)),
    }


def _arrays(shape: tuple[int, int, int], seed: int = 0, **coords) -> dict:
    rng = np.random.default_rng(seed)
    return {
        name: xr.DataArray(
            rng.uniform(0.0, 1.0, shape).astype(np.float32), dims=DIMS, coords=coords
        )
        for name in COMPONENTS
    }


@pytest.mark.parametrize("with_coords", [False, True])
def test_make_qualities_matches_schema(with_coords: bool) -> None:
    shape = (4, 3, 2)
    arrays = _arrays(shape, **(_chunk_coords(shape) if with_coords else {}))
    arrays["vs"] = arrays["vs"].assign_attrs(units="m/s")
    result = qualities.make_qualities(arrays)
    _assert_bit_identical(result, QualitiesSchema.new(**arrays))
    for name in COMPONENTS:
        assert np.shares_memory(result[name].values, arrays[name].values)


def test_make_qualities_takes_arrays_variables_and_coords() -> None:
    shape = (4, 3, 2)
    arrays = _arrays(shape, **_chunk_coords(shape))
    coords = arrays["rho"].coords
    expected = QualitiesSchema.new(**arrays)
    _assert_bit_identical(
        qualities.make_qualities(
            {name: array.values for name, array in arrays.items()}, coords
        ),
        expected,
    )
    _assert_bit_identical(
        qualities.make_qualities(
            {name: array.variable for name, array in arrays.items()}, coords
        ),
        expected,
    )


def test_make_qualities_casts_to_float32() -> None:
    arrays = _arrays((3, 1, 1))
    arrays["alpha"] = arrays["alpha"].astype(np.float64)
    result = qualities.make_qualities(arrays)
    assert result.alpha.dtype == np.float32
    _assert_bit_identical(result, QualitiesSchema.new(**arrays))


def test_make_qualities_rejects_missing_components_and_other_dims() -> None:
    arrays = _arrays((3, 1, 1))
    with pytest.raises(ValueError, match="exactly the components"):
        qualities.make_qualities({k: v for k, v in arrays.items() if k != "qs"})
    arrays["vp"] = arrays["vp"].transpose("k", "i", "j")
    with pytest.raises(ValueError, match="not"):
        qualities.make_qualities(arrays)


# ---------------------------------------------------------------------------
# blend
# ---------------------------------------------------------------------------

#: Shapes of the qualities the layers blend: a points grid, a column subset,
#: and a chunk of a regular grid.
SHAPES = {"points": (500, 1, 1), "columns": (60, 1, 7), "chunk": (9, 8, 5)}


def _qualities(shape: tuple[int, int, int], seed: int, layout: str) -> Qualities:
    """Random qualities, held contiguous, as strided views of an ``(..., 6)``
    buffer like a query's result, or as broadcast (stride-0) views."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(1.0, 2.0, (*shape, len(COMPONENTS))).astype(np.float32)
    values[..., -1] = rng.choice([0.0, 0.3, 1.0], size=shape)
    match layout:
        case "contiguous":
            components = {
                name: np.ascontiguousarray(values[..., n])
                for n, name in enumerate(COMPONENTS)
            }
        case "strided":
            components = {name: values[..., n] for n, name in enumerate(COMPONENTS)}
        case "broadcast":
            # Constant down each column, as a (i, j) field broadcast over k.
            components = {
                name: np.broadcast_to(values[..., :1, n], shape)
                for n, name in enumerate(COMPONENTS)
            }
        case _:
            raise ValueError(layout)
    coords = xr.Coordinates({Coordinate.K: np.arange(shape[2])})
    return qualities.make_qualities(components, coords)


def _mask(shape: tuple[int, int, int], kind: str) -> np.ndarray | None:
    rng = np.random.default_rng(7)
    match kind:
        case "none":
            return None
        case "all_false":
            return np.zeros(shape, dtype=bool)
        case "all_true":
            return np.ones(shape, dtype=bool)
        case "sparse":
            return rng.uniform(size=shape) < 0.05
        case "dense":
            return rng.uniform(size=shape) < 0.9
        case "top_levels":
            mask = np.zeros(shape, dtype=bool)
            mask[..., : max(1, shape[2] // 2)] = True
            return mask
    raise ValueError(kind)


def _copy(data: Qualities) -> Qualities:
    return data.copy(deep=True)


MASKS = ["none", "all_false", "all_true", "sparse", "dense", "top_levels"]


@pytest.mark.parametrize("block", [qualities.BLEND_BLOCK, 7])
@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_blend_into_rhs_matches_reference(
    monkeypatch: pytest.MonkeyPatch, layout: str, shape: str, mask: str, block: int
) -> None:
    """``blend(lhs, rhs, out=rhs)``, as the Ely and offshore layers call it.

    A block of 7 points splits every shape into several blocks along ``i``,
    some of them part masked and the last one short.
    """
    monkeypatch.setattr(qualities, "BLEND_BLOCK", block)
    lhs = _qualities(SHAPES[shape], 0, layout)
    background = _qualities(SHAPES[shape], 1, layout)
    where = _mask(SHAPES[shape], mask)
    expected = reference.blend(
        lhs, _copy(background), out=_copy(background), where=where
    )

    buffers = [background[name].values for name in COMPONENTS]
    result = qualities.blend(lhs, background, out=background, where=where)

    assert result is background
    _assert_bit_identical(result, expected)
    # The blend writes into the arrays inside the qualities, strided views too.
    for name, buffer in zip(COMPONENTS, buffers, strict=True):
        assert np.array_equal(buffer, expected[name].values)


@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("dense", [0.0, 1.0])
def test_blend_dense_and_sparse_paths_agree(
    monkeypatch: pytest.MonkeyPatch, mask: str, dense: float
) -> None:
    """Gathering the masked points and blending them all give the same bits."""
    monkeypatch.setattr(qualities, "DENSE_MASK", dense)
    shape = SHAPES["columns"]
    lhs, background = _qualities(shape, 0, "strided"), _qualities(shape, 1, "strided")
    where = _mask(shape, mask)
    expected = reference.blend(
        lhs, _copy(background), out=_copy(background), where=where
    )
    result = qualities.blend(lhs, background, out=background, where=where)
    _assert_bit_identical(result, expected)


@pytest.mark.parametrize("mask", ["none", "sparse", "dense"])
def test_blend_broadcast_foreground_matches_reference(mask: str) -> None:
    """A stride-0 foreground, constant down each column."""
    shape = SHAPES["chunk"]
    lhs = _qualities(shape, 0, "broadcast")
    background = _qualities(shape, 1, "strided")
    where = _mask(shape, mask)
    expected = reference.blend(
        lhs, _copy(background), out=_copy(background), where=where
    )
    _assert_bit_identical(
        qualities.blend(lhs, background, out=background, where=where), expected
    )


@pytest.mark.parametrize("mask", ["none", "sparse", "dense"])
def test_blend_into_lhs_matches_reference(mask: str) -> None:
    shape = SHAPES["points"]
    lhs, rhs = _qualities(shape, 0, "strided"), _qualities(shape, 1, "contiguous")
    where = _mask(shape, mask)
    expected = reference.blend(_copy(lhs), rhs, out=_copy(lhs), where=where)
    result = qualities.blend(lhs, rhs, out=lhs, where=where)
    assert result is lhs
    _assert_bit_identical(result, expected)


def test_blend_into_a_third_dataset_leaves_inputs_alone() -> None:
    shape = SHAPES["chunk"]
    lhs, rhs = _qualities(shape, 0, "strided"), _qualities(shape, 1, "strided")
    out = _qualities(shape, 2, "contiguous")
    before = (_copy(lhs), _copy(rhs))
    where = _mask(shape, "sparse")
    expected = reference.blend(lhs, rhs, out=_copy(out), where=where)
    _assert_bit_identical(qualities.blend(lhs, rhs, out=out, where=where), expected)
    _assert_bit_identical(lhs, before[0])
    _assert_bit_identical(rhs, before[1])


def test_blend_broadcasts_a_column_mask() -> None:
    """A mask on whole columns, ``(i, j, 1)``, broadcast down them."""
    shape = SHAPES["columns"]
    lhs, background = _qualities(shape, 0, "strided"), _qualities(shape, 1, "strided")
    where = np.random.default_rng(3).uniform(size=(shape[0], 1, 1)) < 0.5
    expected = reference.blend(
        lhs, _copy(background), out=_copy(background), where=where
    )
    _assert_bit_identical(
        qualities.blend(lhs, background, out=background, where=where), expected
    )


@pytest.mark.parametrize("shape", list(SHAPES))
def test_blend_without_out_matches_reference(shape: str) -> None:
    lhs = _qualities(SHAPES[shape], 0, "strided")
    rhs = _qualities(SHAPES[shape], 1, "contiguous")
    _assert_bit_identical(qualities.blend(lhs, rhs), reference.blend(lhs, rhs))


def test_blend_rejects_other_shapes() -> None:
    lhs = _qualities((4, 1, 1), 0, "contiguous")
    rhs = _qualities((5, 1, 1), 1, "contiguous")
    with pytest.raises(ValueError, match="shape"):
        qualities.blend(lhs, rhs, out=rhs)


# ---------------------------------------------------------------------------
# The synthetic dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_tree(synthetic_config: VelocityModelConfig) -> ModelTree:
    query = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    )
    return ModelTree.load_models(sorted(Path(query.model_path).glob("*.zarr")))


@pytest.fixture(scope="module")
def column_grid(synthetic_velocity_model: VelocityModel) -> Grid:
    return synthetic_velocity_model.grids["grid"].compute()


@pytest.fixture(scope="module")
def points(
    synthetic_config: VelocityModelConfig, synthetic_velocity_model: VelocityModel
) -> Grid:
    """Points at mixed depths over the model's footprint."""
    dem = Surface.load(synthetic_config.grid.surface)  # ty: ignore[unresolved-attribute]
    rng = np.random.default_rng(0)
    x_min, y_min, x_max, y_max = synthetic_velocity_model.geometry.bounds
    n = 2000
    x = rng.uniform(x_min, x_max, n)
    y = rng.uniform(y_min, y_max, n)
    ground = dem.transform(x, y, extrapolate=True)
    return points_grid(x, y, ground + rng.uniform(0.0, 3000.0, n), dem, NZTM)


def _blocks(grid: Grid, size: int) -> list[Grid]:
    return [
        grid.isel({Coordinate.I: slice(i, i + size), Coordinate.J: slice(j, j + size)})
        for i in range(0, grid.sizes[Coordinate.I], size)
        for j in range(0, grid.sizes[Coordinate.J], size)
    ]


def _query(tree: ModelTree, grid: xr.Dataset) -> Callable[[], xr.Dataset]:
    return lambda: tree.query_many(grid.x, grid.y, grid.z, grid.depth)


def _against_reference(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[], xr.Dataset]
) -> tuple[xr.Dataset, xr.Dataset]:
    """*run* with the fast wrappers, then with the reference ones."""
    result = run()
    with monkeypatch.context() as patch:
        reference.use_reference(patch)
        expected = run()
    return result, expected


# ---------------------------------------------------------------------------
# query_many
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid", ["column_grid", "points"])
def test_query_many_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    model_tree: ModelTree,
    grid: str,
) -> None:
    """On a chunk, with its index coordinates, and on a points grid."""
    data = request.getfixturevalue(grid)
    blocks = _blocks(data, 16) if grid == "column_grid" else [data]
    for block in blocks:
        result, expected = _against_reference(monkeypatch, _query(model_tree, block))
        _assert_bit_identical(result, expected)


def test_query_many_on_other_dims_matches_reference(
    monkeypatch: pytest.MonkeyPatch, model_tree: ModelTree, points: Grid
) -> None:
    """Points on a dim of their own give a plain dataset, as before."""
    flat = xr.Dataset(
        {
            name: ("point", points[name].values.ravel())
            for name in ("x", "y", "z", "depth")
        },
        coords={"point": np.arange(points.sizes[Coordinate.I])},
    )
    result, expected = _against_reference(monkeypatch, _query(model_tree, flat))
    assert type(result) is xr.Dataset
    _assert_bit_identical(result, expected)


def test_query_many_broadcasts_like_reference(
    monkeypatch: pytest.MonkeyPatch, model_tree: ModelTree, column_grid: Grid
) -> None:
    """Inputs on different dims, which need broadcasting, take the general
    path: x and y on the columns alone, with z and depth on every level."""
    block = _blocks(column_grid, 8)[0]
    x, y = (block[name].isel({Coordinate.K: 0}, drop=True) for name in ("x", "y"))

    def run() -> xr.Dataset:
        return model_tree.query_many(x, y, block.z, block.depth)

    result, expected = _against_reference(monkeypatch, run)
    _assert_bit_identical(result, expected)


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def _layers(config: VelocityModelConfig, order: str) -> list[LayerConfig]:
    """The synthetic config's layers, with the offshore layer over the Ely
    layer, or under it as in ``examples/whole_country.toml``."""
    layers = list(config.layers)
    if order == "ely_first":
        tapers = [
            n
            for n, layer in enumerate(layers)
            if isinstance(layer, (ElyLayerConfig, OffshoreBasinConfig))
        ]
        first, second = tapers
        layers[first], layers[second] = layers[second], layers[first]
    return layers


@pytest.mark.parametrize("order", ["offshore_first", "ely_first"])
@pytest.mark.parametrize("grid", ["column_grid", "points"])
def test_pipeline_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    synthetic_config: VelocityModelConfig,
    synthetic_velocity_model: VelocityModel,
    grid: str,
    order: str,
) -> None:
    """Chunk by chunk, across the coastline, the basins and the taper, and
    on points at mixed depths."""
    pipeline = build_pipeline(
        synthetic_velocity_model.geometry, _layers(synthetic_config, order)
    )
    data = request.getfixturevalue(grid)
    blocks = _blocks(data, 32) if grid == "column_grid" else [data]
    for block in blocks:
        result, expected = _against_reference(
            monkeypatch, lambda block=block: pipeline(block.copy())
        )
        _assert_bit_identical(result, expected)


def test_model_pipeline_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_config: VelocityModelConfig,
    synthetic_velocity_model: VelocityModel,
) -> None:
    """Through ``map_blocks``, which checks each chunk's result against its
    template."""
    pipeline = build_pipeline(
        synthetic_velocity_model.geometry, synthetic_config.layers
    )

    def run() -> xr.Dataset:
        model = execute_model_pipeline(synthetic_velocity_model, pipeline)
        return model.qualities["grid"].compute()

    result, expected = _against_reference(monkeypatch, run)
    _assert_bit_identical(result, expected)


def test_backus_and_constant_layers_match_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = make_grid(nx=3, ny=2, nz=4)
    grid["z"] = grid.z + xr.DataArray(np.arange(4.0, dtype=np.float32), dims="k")
    terminal = constant(vs=1200.0, alpha=0.5)
    backus = BackusAveragedLayer(BackusAveragedLayerConfig(samples=3), None, terminal)
    for layer in (terminal, backus):
        result, expected = _against_reference(
            monkeypatch, lambda layer=layer: layer(grid.copy())
        )
        _assert_bit_identical(result, expected)
