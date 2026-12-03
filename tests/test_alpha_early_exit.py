"""A query stops at the first opaque model and returns its quality unblended.

The synthetic basins are opaque and overlap the tomography, so where a point
is in a basin's sediment the query over every model must give the basin
query's bits, and elsewhere the tomography query's bits. The query stops at
the basin without locating the point in the tomography; this test checks
that this doesn't change a result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pyproj import Transformer

from nzcvm import synthetic
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.models.model import ModelTree
from nzcvm.models.surface import Surface
from nzcvm.query import ModelRange

TO_NZTM = Transformer.from_crs("EPSG:4326", "EPSG:2193", always_xy=True)


def _points_around_basins(
    n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """*n* points within 1.3 outline radii of a basin, above to below it."""
    rng = np.random.default_rng(seed)
    basins = list(synthetic.BASINS.values())
    which = rng.integers(len(basins), size=n)
    radius = 1.3 * np.sqrt(rng.uniform(size=n))
    theta = rng.uniform(0.0, 2 * np.pi, n)
    lon = np.array([basins[b].centre_lon for b in which])
    lat = np.array([basins[b].centre_lat for b in which])
    lon += radius * np.cos(theta) * np.array([basins[b].radius_lon for b in which])
    lat += radius * np.sin(theta) * np.array([basins[b].radius_lat for b in which])
    sediment = np.array(
        [basins[b].sediment(x, y) for b, x, y in zip(which, lon, lat, strict=True)]
    )
    depth = rng.uniform(-50.0, 1.5 * np.nanmax(sediment), n)
    x, y = TO_NZTM.transform(lon, lat)
    return np.asarray(x), np.asarray(y), depth


def test_query_over_opaque_basins_is_the_basin_query(
    synthetic_config: VelocityModelConfig,
) -> None:
    """Over every model, a point gives the bits of the first model it's in."""
    query = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    )
    models = Path(query.model_path)
    tree = ModelTree.load_models(sorted(models.glob("*.zarr")))
    dem = Surface.load(models.parent / "dem.zarr")

    x, y, depth = _points_around_basins(20_000)
    z = depth + dem.transform(x, y, extrapolate=True)
    x, y, z, depth = (np.asarray(a, dtype=np.float32) for a in (x, y, z, depth))

    def run(model_range: ModelRange) -> np.ndarray:
        return tree._query_many_raw(x, y, z, depth, model_range=model_range)

    everything, basins, tomography = (
        run(ModelRange.ALL),
        run(ModelRange.BASINS),
        run(ModelRange.TOMOGRAPHY),
    )
    in_basin = basins[:, 5] > 0
    # Each basin hit is opaque, and each lies in the tomography too: the
    # overlap the query stops early on.
    np.testing.assert_array_equal(basins[in_basin, 5], 1.0)
    assert np.all(tomography[in_basin, 5] == 1.0)
    # Enough points on each side of the outlines and the basement.
    assert 0.1 < in_basin.mean() < 0.9

    expected = np.where(in_basin[:, None], basins, tomography)
    assert everything.dtype == expected.dtype
    assert np.array_equal(everything.view(np.uint8), expected.view(np.uint8))
