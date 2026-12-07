"""The coastline's split into boundary segments."""

from __future__ import annotations

import numpy as np
import shapely
from hypothesis import given
from hypothesis import strategies as st

from nzcvm.layers.coastline import _extract_segments


def _ring(
    draw: st.DrawFn, centre: float, radius: float, z: bool
) -> list[tuple[float, ...]]:
    """A closed star-shaped ring around (`centre`, 0) within `radius`."""
    n = draw(st.integers(3, 8))
    angles = np.sort(draw(st.lists(st.floats(0, 2 * np.pi), min_size=n, max_size=n)))
    radii = draw(st.lists(st.floats(0.5, 1.0), min_size=n, max_size=n))
    points = [
        (centre + radius * r * np.cos(a), radius * r * np.sin(a), float(i))[: 2 + z]
        for i, (a, r) in enumerate(zip(angles, radii, strict=True))
    ]
    return [*points, points[0]]


@st.composite
def _multipolygons(draw: st.DrawFn) -> shapely.MultiPolygon:
    """Disjoint polygons, each with up to two holes, in 2-D or 3-D."""
    z = draw(st.booleans())
    polygons = []
    for i in range(draw(st.integers(1, 3))):
        shell = _ring(draw, 10.0 * i, 4.0, z)
        holes = [
            _ring(draw, 10.0 * i + offset, 0.4, z)
            for offset in [-1.0, 1.0][: draw(st.integers(0, 2))]
        ]
        polygons.append(shapely.Polygon(shell, holes))
    return shapely.MultiPolygon(polygons)


@given(geometry=_multipolygons())
def test_segments_join_consecutive_vertices_of_each_ring(
    geometry: shapely.MultiPolygon,
) -> None:
    """Each ring gives one segment per pair of consecutive vertices, in order."""
    rings = [
        ring
        for polygon in geometry.geoms
        for ring in (polygon.exterior, *polygon.interiors)
    ]
    segments = _extract_segments(geometry)
    d = 3 if geometry.has_z else 2
    assert segments.shape == (sum(len(ring.coords) - 1 for ring in rings), 2, d)
    start = 0
    for ring in rings:
        coords = np.asarray(ring.coords)
        end = start + len(coords) - 1
        np.testing.assert_array_equal(segments[start:end, 0], coords[:-1])
        np.testing.assert_array_equal(segments[start:end, 1], coords[1:])
        start = end


def test_empty_polygon_has_no_segments() -> None:
    assert _extract_segments(shapely.Polygon()).shape == (0, 2, 2)
