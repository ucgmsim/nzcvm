"""Starting each point's search of a mesh from the point before doesn't change results.

``ModelTree.query_many`` in Rust remembers, for each model, how its search
of the mesh went for the point before, and tries that first. Consecutive
points of a grid column, as ``nzcvm generate`` passes a chunk (k varying
first), are mostly in the tetrahedron, or the BVH leaf, of the point before.
These tests check on the synthetic models that the results are the same byte
for byte. The points are columns through the tomography's grid nodes, where
several tetrahedra meet. Queried as one batch, they give what they give one
per call, and shuffling them shuffles the rows.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import xarray as xr

from nzcvm.models.model import ModelTree
from tests.conftest import SyntheticModels, prefilled_rows, query_many

#: Fractions of the way from one node of a column to the next where
#: the fixture puts points. The first is the node itself.
FRACTIONS = (0.0, 0.25, 0.5, 0.8)


@pytest.fixture(scope="module")
def tree_and_columns(
    synthetic_models: SyntheticModels,
) -> tuple[ModelTree, list[np.ndarray]]:
    """The synthetic tree, and points down every column of the tomography's
    grid, k varying first: on its nodes and between them."""
    mesh = xr.load_dataset(synthetic_models.path / "tomography.zarr")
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
            points.extend(top + f * (bottom - top) for f in FRACTIONS)
        points.append(nodes[-1])
    x, y, z = np.asarray(points).T
    depth = z - synthetic_models.dem.transform(x, y, extrapolate=True)
    coords = [np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, z, depth)]
    return synthetic_models.tree, coords


def test_columns_match_one_point_per_call(
    tree_and_columns: tuple[ModelTree, list[np.ndarray]],
) -> None:
    tree, coords = tree_and_columns
    columns = query_many(tree, coords, False)
    # Every point is inside the tomography, except some on its outer faces
    # that rounding puts outside it (about a sixth).
    assert (columns[:, 5] > 0).mean() > 0.75

    n = coords[0].size
    # In effect unhinted: a batch of one point never records a hint.
    alone = np.concatenate(
        [
            query_many(tree, [c[i : i + 1] for c in coords], False, first=i)
            for i in range(n)
        ]
    )
    assert columns.tobytes() == alone.tobytes()
    assert query_many(tree, coords, None).tobytes() == columns.tobytes()


@pytest.mark.parametrize("sort", [None, True, False])
def test_shuffled_columns_give_shuffled_rows(
    tree_and_columns: tuple[ModelTree, list[np.ndarray]],
    sort: bool | None,
) -> None:
    tree, coords = tree_and_columns
    n = coords[0].size
    columns = query_many(tree, coords, False)
    order = np.random.default_rng(3).permutation(n)
    shuffled = query_many(tree, [c[order] for c in coords], sort)
    # A missed row keeps the starting values of the row it's in, which
    # don't move with the points.
    start = prefilled_rows(n)
    hit = (columns != start).any(axis=1)
    expected = np.where(hit[order, np.newaxis], columns[order], start)
    assert shuffled.tobytes() == expected.tobytes()
