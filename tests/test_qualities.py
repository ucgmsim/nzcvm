"""Tests for :func:`~nzcvm.qualities.make_qualities`, :func:`~nzcvm.qualities.blend`
and :meth:`~nzcvm.models.model.ModelTree.query_many`'s shortcut past xarray."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm import qualities
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import Coordinate
from nzcvm.models.model import ModelTree
from nzcvm.qualities import COMPONENTS, DIMS, Qualities, QualitiesSchema
from nzcvm.velocity_model import VelocityModel

shapes = hnp.array_shapes(min_dims=3, max_dims=3, max_side=6)


def _arrays(shape: tuple[int, ...], seed: int = 0, **coords) -> dict:
    rng = np.random.default_rng(seed)
    return {
        name: xr.DataArray(
            rng.uniform(0.0, 1.0, shape).astype(np.float32), dims=DIMS, coords=coords
        )
        for name in COMPONENTS
    }


def _qualities(shape: tuple[int, ...], seed: int) -> Qualities:
    """Random qualities as strided views of one ``(..., 6)`` buffer, as a
    query returns them, with alpha of 0, 0.3 or 1."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(1.0, 2.0, (*shape, len(COMPONENTS))).astype(np.float32)
    values[..., -1] = rng.choice([0.0, 0.3, 1.0], size=shape)
    return qualities.make_qualities(
        {name: values[..., n] for n, name in enumerate(COMPONENTS)}
    )


def _rows(data: Qualities) -> np.ndarray:
    return np.stack([data[name].to_numpy() for name in COMPONENTS], axis=-1)


# ---------------------------------------------------------------------------
# make_qualities
# ---------------------------------------------------------------------------


@given(shape=shapes)
def test_make_qualities_builds_what_the_schema_builds(shape: tuple[int, ...]) -> None:
    coords = {
        Coordinate.K: np.arange(shape[2]),
        Coordinate.COASTLINE: (DIMS, np.zeros(shape, dtype=np.float32)),
    }
    arrays = _arrays(shape, **coords)
    result = qualities.make_qualities(arrays)

    xr.testing.assert_identical(result, QualitiesSchema.new(**arrays))
    assert type(result) is Qualities
    for name in COMPONENTS:
        assert np.shares_memory(result[name].to_numpy(), arrays[name].to_numpy())


def test_make_qualities_takes_arrays_and_variables_with_coords() -> None:
    arrays = _arrays((4, 3, 2), k=np.arange(2))
    coords = arrays["rho"].coords
    expected = QualitiesSchema.new(**arrays)
    for kind in ("values", "variable"):
        components = {name: getattr(a, kind) for name, a in arrays.items()}
        xr.testing.assert_identical(
            qualities.make_qualities(components, coords), expected
        )


def test_make_qualities_casts_to_float32() -> None:
    arrays = _arrays((3, 1, 1))
    arrays["alpha"] = arrays["alpha"].astype(np.float64)
    assert qualities.make_qualities(arrays).alpha.dtype == np.float32


def test_make_qualities_rejects_missing_components_and_other_dims() -> None:
    arrays = _arrays((3, 1, 1))
    with pytest.raises(ValueError, match="exactly the components"):
        qualities.make_qualities({k: v for k, v in arrays.items() if k != "qs"})
    arrays["vp"] = arrays["vp"].transpose("k", "i", "j")
    with pytest.raises(ValueError, match="is on"):
        qualities.make_qualities(arrays)


# ---------------------------------------------------------------------------
# blend
# ---------------------------------------------------------------------------


@given(
    shape=shapes,
    data=st.data(),
    block=st.sampled_from([1, 7, qualities.BLEND_BLOCK]),
)
def test_blend_blends_each_masked_point_alone(
    shape: tuple[int, ...], data: st.DataObject, block: int
) -> None:
    """Whatever the blocks, a point under the mask is ``blend_many`` of its
    two rows, and the rest keep *out*."""
    where = data.draw(hnp.arrays(bool, shape))
    lhs, rhs = _qualities(shape, 0), _qualities(shape, 1)
    blended = _nzcvm.blend_many(
        _rows(lhs).reshape(-1, 6), _rows(rhs).reshape(-1, 6)
    ).reshape(*shape, 6)
    expected = np.where(where[..., np.newaxis], blended, _rows(rhs))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qualities, "BLEND_BLOCK", block)
        result = qualities.blend(lhs, rhs, out=rhs, where=where)

    assert result is rhs
    np.testing.assert_array_equal(_rows(rhs), expected)


def test_blend_into_lhs_or_a_new_dataset() -> None:
    shape = (5, 2, 3)
    lhs, rhs = _qualities(shape, 0), _qualities(shape, 1)
    expected = qualities.blend(lhs, rhs.copy(deep=True), out=rhs.copy(deep=True))

    xr.testing.assert_identical(qualities.blend(lhs, rhs), expected)
    xr.testing.assert_identical(qualities.blend(lhs, rhs, out=lhs), expected)


def test_blend_broadcasts_a_column_mask() -> None:
    shape = (6, 1, 4)
    lhs, rhs = _qualities(shape, 0), _qualities(shape, 1)
    column = np.array([True, False, True, True, False, False])[:, None, None]
    expected = qualities.blend(
        lhs, rhs.copy(deep=True), out=rhs.copy(deep=True), where=column.repeat(4, 2)
    )
    xr.testing.assert_identical(
        qualities.blend(lhs, rhs, out=rhs, where=column), expected
    )


def test_blend_rejects_other_shapes() -> None:
    lhs, rhs = _qualities((4, 1, 1), 0), _qualities((5, 1, 1), 1)
    with pytest.raises(ValueError, match="shape"):
        qualities.blend(lhs, rhs, out=rhs)


def test_blend_needs_out_under_a_mask() -> None:
    lhs, rhs = _qualities((4, 1, 1), 0), _qualities((4, 1, 1), 1)
    with pytest.raises(ValueError, match="needs out"):
        qualities.blend(lhs, rhs, where=np.ones((4, 1, 1), dtype=bool))


def test_blend_rejects_an_out_it_cannot_write_into() -> None:
    lhs, rhs = _qualities((4, 1, 1), 0), _qualities((4, 1, 1), 1)
    with pytest.raises(TypeError, match="NumPy"):
        qualities.blend(lhs, rhs, out=rhs.chunk())


# ---------------------------------------------------------------------------
# query_many
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_tree(synthetic_config: VelocityModelConfig) -> ModelTree:
    query = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    )
    return ModelTree.load_models(sorted(Path(query.model_path).glob("*.zarr")))


def test_query_many_broadcasts_its_inputs(
    model_tree: ModelTree, synthetic_velocity_model: VelocityModel
) -> None:
    """x and y on the columns alone query as they do on every level."""
    grid = synthetic_velocity_model.grids["grid"].isel(i=slice(16), j=slice(16))
    grid = grid.compute()
    x, y = (grid[name].isel({Coordinate.K: 0}, drop=True) for name in ("x", "y"))

    result = model_tree.query_many(grid.x, grid.y, grid.z, grid.depth)

    assert type(result) is Qualities
    xr.testing.assert_identical(model_tree.query_many(x, y, grid.z, grid.depth), result)
