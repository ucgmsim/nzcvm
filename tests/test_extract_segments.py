"""The vectorised coastline segment extraction against the loop it replaced.

Both must agree exactly, down to the order, shape, dtype and bits of the
segments, since the coastline index takes them unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import shapely.affinity
import shapely.ops

from nzcvm import synthetic
from nzcvm.layers.coastline import _extract_segments
from tests.coastline_reference import extract_segments as reference

SQUARE = shapely.box(0.0, 0.0, 10.0, 10.0)
HOLE = shapely.box(2.0, 2.0, 4.0, 4.0)
OTHER_HOLE = shapely.Point(7.0, 7.0).buffer(1.5)
WITH_HOLES = shapely.Polygon(
    SQUARE.exterior.coords, [HOLE.exterior.coords, OTHER_HOLE.exterior.coords]
)
FAR = shapely.Point(1e6 + 0.1, 5e6 + 0.3).buffer(1234.5678)


def _synthetic_land() -> shapely.Polygon:
    from pyproj import Transformer

    to_nztm = Transformer.from_crs(4326, 2193, always_xy=True)
    return shapely.ops.transform(to_nztm.transform, shapely.Polygon(synthetic.land()))


GEOMETRIES = {
    "polygon": SQUARE,
    "polygon with holes": WITH_HOLES,
    "multipolygon": shapely.MultiPolygon([WITH_HOLES, FAR]),
    "multipolygon of one": shapely.MultiPolygon([FAR]),
    "polygon z": shapely.Polygon([(0, 0, 1), (1, 0, 2), (1, 1, 3), (0, 0, 1)]),
    "linestring": shapely.LineString([(0, 0), (1, 1), (2, 0)]),
    "closed linestring": shapely.LineString([(0, 0), (1, 1), (2, 0), (0, 0)]),
    "linear ring": SQUARE.exterior,
    "multilinestring": shapely.MultiLineString([[(0, 0), (1, 1)], [(2, 2), (3, 2)]]),
    "point": shapely.Point(1.0, 2.0),
    "empty polygon": shapely.Polygon(),
    "empty multipolygon": shapely.MultiPolygon(),
}


def _assert_identical(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("name", list(GEOMETRIES))
def test_segments_match_the_loop(name: str) -> None:
    geometry = GEOMETRIES[name]
    _assert_identical(_extract_segments(geometry), reference(geometry))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_oriented_coastlines_match_the_loop(sign: float) -> None:
    """Oriented coastlines like the layer builds, with holes and several parts."""
    land = _synthetic_land()
    for geometry in (
        land,
        WITH_HOLES,
        shapely.MultiPolygon([land, FAR]),
        shapely.MultiPolygon(
            [WITH_HOLES, shapely.affinity.translate(WITH_HOLES, xoff=20.0)]
        ),
    ):
        oriented = shapely.ops.orient(geometry, sign=sign)
        _assert_identical(_extract_segments(oriented), reference(oriented))
        _assert_identical(
            _extract_segments(oriented).astype(np.float32),
            reference(oriented).astype(np.float32),
        )


def test_geometry_collection_is_rejected() -> None:
    """A collection has no boundary. The loop failed on it too, less clearly."""
    collection = shapely.GeometryCollection([SQUARE])
    with pytest.raises(AttributeError):
        reference(collection)
    with pytest.raises(TypeError, match="no boundary"):
        _extract_segments(collection)
