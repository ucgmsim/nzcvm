"""Visiting a batch's points in another order doesn't change the results.

``ModelTree.query_many`` in Rust visits the points in the given order, or in
Morton order with ``QueryParams(sort=True)``. Each point's result goes to its
own row whatever the order, and a miss leaves its row as it was. These tests
check that on the synthetic models, byte for byte: shuffling the points
shuffles the rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.models.model import ModelTree
from nzcvm.models.surface import Surface

#: Points in the batch.
N = 20_000


@pytest.fixture(scope="module")
def points(
    synthetic_config: VelocityModelConfig, model_tree: ModelTree
) -> list[np.ndarray]:
    """*N* points in grid order (k varying first) over and beyond the synthetic
    models' footprint, some not finite."""
    query = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    )
    dem = Surface.load(Path(query.model_path).parent / "dem.zarr")

    (x_min, y_min, _), (x_max, y_max, _) = model_tree.inner.aabb()
    # 40 × 50 columns of 10 levels, reaching past the models on every side.
    margin = 0.1 * (x_max - x_min)
    xs = np.linspace(x_min - margin, x_max + margin, 40)
    ys = np.linspace(y_min - margin, y_max + margin, 50)
    depths = np.linspace(-500.0, 30_000.0, 10)
    x, y, depth = (a.ravel() for a in np.meshgrid(xs, ys, depths, indexing="ij"))
    z = depth + dem.transform(x, y, extrapolate=True)
    x, y, z, depth = (
        np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, z, depth)
    )
    # Repeated points and points that aren't finite.
    x[::997], y[1::991], z[2::983], depth[3::977] = np.nan, np.inf, -np.inf, np.nan
    x[100:110], y[100:110], z[100:110] = x[5000], y[5000], z[5000]
    assert x.size == N
    return [x, y, z, depth]


#: A buffer whose rows start distinct, so a row a miss leaves untouched
#: shows where it went.
START = -np.arange(N * 6, dtype=np.float32).reshape(N, 6) - 0.25


def _query(tree: ModelTree, coords: list[np.ndarray], sort: bool) -> np.ndarray:
    """``query_many`` into a copy of :data:`START`."""
    out = START.copy()
    params = _nzcvm.QueryParams(0, 255, sort)
    tree.inner.query_many(out, _nzcvm.QueryCoordinates(*coords), params)
    return out


@pytest.mark.parametrize("sort", [True, False])
def test_shuffled_points_give_shuffled_rows(
    model_tree: ModelTree, points: list[np.ndarray], sort: bool
) -> None:
    # The reference is always the given order, so with sort=True this also
    # checks that sorting doesn't change the results.
    given = _query(model_tree, points, sort=False)
    # Some points hit and some miss.
    assert 0.1 < (given[:, 5] > 0).mean() < 0.9

    order = np.random.default_rng(1).permutation(N)
    shuffled = _query(model_tree, [c[order] for c in points], sort)
    # A missed row keeps the starting values of the row it's in, which
    # don't move with the points: expect the hit rows shuffled, and the
    # missed rows as they started.
    hit = (given != START).any(axis=1)
    expected = np.where(hit[order, np.newaxis], given[order], START)
    assert shuffled.tobytes() == expected.tobytes()
