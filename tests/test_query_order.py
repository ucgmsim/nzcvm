"""Visiting a batch's points in another order doesn't change the results.

``ModelTree.query_many`` in Rust visits the points in the given order, or in
Morton order with ``QueryParams(sort=True)``, and starts each point's search
of a model's mesh from where it found the point before. Each point's result
goes to its own row whatever the order, and a miss leaves its row as it
was. These tests check that on the synthetic models, byte for byte:
shuffling the points shuffles the rows.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.models.model import ModelTree
from nzcvm.models.surface import Surface

#: Points in the grid batch.
N = 20_000


@pytest.fixture(scope="module")
def models_path(synthetic_config: VelocityModelConfig) -> Path:
    """The synthetic models' directory."""
    query = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    )
    return Path(query.model_path)


@pytest.fixture(scope="module")
def points(models_path: Path, model_tree: ModelTree) -> list[np.ndarray]:
    """*N* points in grid order (k varying first) over and beyond the synthetic
    models' footprint, some not finite."""
    dem = Surface.load(models_path.parent / "dem.zarr")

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


@pytest.fixture(scope="module")
def columns(models_path: Path) -> list[np.ndarray]:
    """Points down every column of the tomography's grid, k varying first: on
    its nodes, where several tetrahedra meet, and between them."""
    dem = Surface.load(models_path.parent / "dem.zarr")
    mesh = xr.load_dataset(models_path / "tomography.zarr")
    local = np.c_[mesh.x.values, mesh.y.values, mesh.z.values].astype(np.float64)
    # World to model frame, for row vectors.
    to_local = np.asarray(mesh.attrs["transform"], dtype=np.float64)
    world = (np.c_[local, np.ones(len(local))] @ np.linalg.inv(to_local))[:, :3]

    # A column is the nodes sharing their horizontal model coordinates, in
    # order down it.
    _, column = np.unique(local[:, :2], axis=0, return_inverse=True)
    points = []
    for c in range(column.max() + 1):
        nodes = world[column == c]
        nodes = nodes[np.argsort(local[column == c, 2])]
        for top, bottom in itertools.pairwise(nodes):
            points.extend(top + f * (bottom - top) for f in (0.0, 0.25, 0.5, 0.8))
        points.append(nodes[-1])
    x, y, z = np.asarray(points).T
    depth = z - dem.transform(x, y, extrapolate=True)
    return [np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, z, depth)]


def _start(n: int) -> np.ndarray:
    """A buffer for *n* points whose rows start distinct, so a row a miss
    leaves untouched shows where it went."""
    return -np.arange(n * 6, dtype=np.float32).reshape(n, 6) - 0.25


def _query(tree: ModelTree, coords: list[np.ndarray], sort: bool) -> np.ndarray:
    """``query_many`` into :func:`_start`."""
    out = _start(coords[0].size)
    params = _nzcvm.QueryParams(0, 255, sort)
    tree.inner.query_many(out, _nzcvm.QueryCoordinates(*coords), params)
    return out


@pytest.mark.parametrize("point_set", ["points", "columns"])
@pytest.mark.parametrize("sort", [True, False])
def test_shuffled_points_give_shuffled_rows(
    model_tree: ModelTree,
    request: pytest.FixtureRequest,
    point_set: str,
    sort: bool,
) -> None:
    coords = request.getfixturevalue(point_set)
    n = coords[0].size
    # The reference is always the given order, so with sort=True this also
    # checks that sorting doesn't change the results.
    given = _query(model_tree, coords, sort=False)
    # Some points hit and some miss.
    assert 0.1 < (given[:, 5] > 0).mean() < 0.9

    order = np.random.default_rng(1).permutation(n)
    shuffled = _query(model_tree, [c[order] for c in coords], sort)
    # A missed row keeps the starting values of the row it's in, which
    # don't move with the points: expect the hit rows shuffled, and the
    # missed rows as they started.
    start = _start(n)
    hit = (given != start).any(axis=1)
    expected = np.where(hit[order, np.newaxis], given[order], start)
    assert shuffled.tobytes() == expected.tobytes()
