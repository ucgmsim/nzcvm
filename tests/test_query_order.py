"""Visiting a batch's points in another order doesn't change the results.

``ModelTree.query_many`` in Rust visits a large batch of scattered points in
Morton order, and a batch in a coherent order (a grid chunk, a fault) in the
given order (``QueryParams(sort=None)``); ``sort=True`` and ``sort=False``
force either. Each point's result goes to its own row whatever the order, and
a miss leaves its row as it was. These tests check that on the synthetic
models, byte for byte: shuffling the points shuffles the rows, and the three
settings agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from nzcvm.models.model import ModelTree
from tests.conftest import SyntheticModels, prefilled_rows, query_many

#: Enough points for the automatic order to sort scattered ones.
N = 20_000


@pytest.fixture(scope="module")
def tree_and_points(
    synthetic_models: SyntheticModels,
) -> tuple[ModelTree, list[np.ndarray]]:
    """The synthetic tree, and *N* points in grid order (k varying first) over and
    beyond its footprint, some not finite."""
    tree, dem = synthetic_models.tree, synthetic_models.dem

    (x_min, y_min, _), (x_max, y_max, _) = tree.inner.aabb()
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
    return tree, [x, y, z, depth]


@pytest.mark.parametrize("sort", [None, True, False])
def test_shuffled_points_give_shuffled_rows(
    tree_and_points: tuple[ModelTree, list[np.ndarray]], sort: bool | None
) -> None:
    tree, coords = tree_and_points
    given = query_many(tree, coords, sort)
    # Some points hit and some miss.
    assert 0.1 < (given[:, 5] > 0).mean() < 0.9

    order = np.random.default_rng(1).permutation(N)
    shuffled = query_many(tree, [c[order] for c in coords], sort)
    # A missed row keeps the starting values of the row it's in, which
    # don't move with the points: expect the hit rows shuffled, and the
    # missed rows as they started.
    start = prefilled_rows(N)
    hit = (given != start).any(axis=1)
    expected = np.where(hit[order, np.newaxis], given[order], start)
    assert shuffled.tobytes() == expected.tobytes()


def test_every_order_writes_the_same_bytes(
    tree_and_points: tuple[ModelTree, list[np.ndarray]],
) -> None:
    tree, coords = tree_and_points
    scattered = [c[np.random.default_rng(2).permutation(N)] for c in coords]
    for points in (coords, scattered):
        given = query_many(tree, points, False)
        assert query_many(tree, points, True).tobytes() == given.tobytes()
        assert query_many(tree, points, None).tobytes() == given.tobytes()


def test_query_many_raw_is_unchanged_by_shuffling(
    tree_and_points: tuple[ModelTree, list[np.ndarray]],
) -> None:
    """Through the Python wrapper, which zeroes its buffer."""
    tree, coords = tree_and_points
    order = np.random.default_rng(3).permutation(N)
    x, y, z, depth = coords
    given = tree._query_many_raw(x, y, z, depth)
    shuffled = tree._query_many_raw(x[order], y[order], z[order], depth[order])
    assert shuffled.tobytes() == given[order].tobytes()
