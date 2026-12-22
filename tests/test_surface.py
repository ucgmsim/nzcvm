"""Tests for the Surface FFI boundary class.

Cargo tests cover the mathematical correctness of the underlying Rust
interpolator.  These tests pin the Python-level contract:

* :meth:`~nzcvm.models.surface.Surface.from_dataset` produces a
  :class:`~nzcvm.models.surface.Surface` with sensible metadata.
* :meth:`~nzcvm.models.surface.Surface.transform` preserves the input shape
  and returns float32 values.
* The ``bounds`` array reads ``[xmin, ymin, zmin, xmax, ymax, zmax]``.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from nzcvm.models.mesh import surface_mesh
from nzcvm.models.surface import Surface

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def _flat_surface(
    z: float = 5.0, side: float = 10.0, cx: float = 5.0, cy: float = 5.0
) -> Surface:
    """Flat plane at constant elevation *z* covering [cx-side/2, cx+side/2]²."""
    n = 5  # 5x5 grid, matching pv.Plane(i_resolution=4, j_resolution=4)
    mesh = surface_mesh(
        "flat",
        np.full((n, n), z, dtype=np.float32),
        x=np.linspace(cx - side / 2, cx + side / 2, n),
        y=np.linspace(cy - side / 2, cy + side / 2, n),
    )
    return Surface.from_dataset(mesh)


@pytest.fixture()
def flat_surface() -> Surface:
    return _flat_surface()


# ---------------------------------------------------------------------------
# Metadata contracts
# ---------------------------------------------------------------------------


def test_n_points_positive(flat_surface: Surface) -> None:
    assert flat_surface.n_points > 0


def test_bounds_length(flat_surface: Surface) -> None:
    assert len(flat_surface.bounds) == 6


def test_bounds_order_min_lt_max(flat_surface: Surface) -> None:
    """bounds = [xmin, ymin, zmin, xmax, ymax, zmax], with mins < maxes."""
    b = flat_surface.bounds
    assert b[0] < b[3]
    assert b[1] < b[4]


def test_bounds_z_constant_for_flat_surface() -> None:
    s = _flat_surface(z=7.0)
    assert s.bounds[2] == pytest.approx(7.0, abs=1e-6)
    assert s.bounds[5] == pytest.approx(7.0, abs=1e-6)
    assert s.bounds[2] == s.bounds[5]


# ---------------------------------------------------------------------------
# Transform output shape and dtype
# ---------------------------------------------------------------------------


@given(
    nx=st.integers(min_value=1, max_value=8),
    ny=st.integers(min_value=1, max_value=8),
)
def test_transform_preserves_shape(nx: int, ny: int) -> None:
    s = _flat_surface()
    x = np.full((nx, ny), 5.0, dtype=np.float32)
    y = np.full((nx, ny), 5.0, dtype=np.float32)
    z = s.transform(x, y)
    assert z.shape == (nx, ny)


def test_transform_returns_float32(flat_surface: Surface) -> None:
    x = np.array([[5.0, 5.0]], dtype=np.float32)
    y = np.array([[5.0, 5.0]], dtype=np.float32)
    assert flat_surface.transform(x, y).dtype == np.float32


def test_transform_1d_input(flat_surface: Surface) -> None:
    x = np.array([5.0, 5.0], dtype=np.float32)
    y = np.array([5.0, 5.0], dtype=np.float32)
    result = flat_surface.transform(x, y)
    assert result.shape == (2,)


def _metre_slope() -> Surface:
    """Plane z = (x + y) / 100 over x in [0, 300], y in [0, 200]."""
    x = np.arange(0.0, 400.0, 100.0)
    y = np.arange(0.0, 300.0, 100.0)
    return Surface.from_dataset(surface_mesh("slope", np.add.outer(y, x) / 100.0, x, y))


def test_transform_integer_coordinates_return_floats() -> None:
    """Integer coordinates must not truncate elevations or NaN (issue #82)."""
    s = _metre_slope()
    z = s.transform(np.array([150, 900]), np.array([160, 900]))
    assert np.issubdtype(z.dtype, np.floating)
    assert z[0] == pytest.approx(3.1)
    assert np.isnan(z[1])


def test_transform_empty_integer_coordinates_return_floats() -> None:
    z = _metre_slope().transform(np.array([], dtype=int), np.array([], dtype=int))
    assert z.shape == (0,)
    assert np.issubdtype(z.dtype, np.floating)


def test_transform_accepts_lists() -> None:
    z = _metre_slope().transform([150.0], [160.0])  # ty: ignore[invalid-argument-type]
    assert z == pytest.approx([3.1])


# ---------------------------------------------------------------------------
# Pickling (registry round-trip)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "y"),
    [(20.0, 5.0), (5.0, -20.0), (-1e6, 1e6)],
    ids=["east", "south", "far"],
)
def test_transform_is_nan_outside_the_surface(
    flat_surface: Surface, x: float, y: float
) -> None:
    """Points outside the surface come back NaN, not 0.

    The Ely layer skips NaN Vs30. With 0 it tapered a coastal station just
    outside the Vs30 surface (ECLS) to Vs = 0 at the free surface.
    """
    z = flat_surface.transform(np.array([x], np.float32), np.array([y], np.float32))
    assert np.isnan(z).all()


def test_transform_keeps_hits_beside_misses(flat_surface: Surface) -> None:
    x = np.array([5.0, 20.0, 2.5, -3.0], dtype=np.float32)
    y = np.array([5.0, 5.0, 7.5, 5.0], dtype=np.float32)
    z = flat_surface.transform(x, y)
    np.testing.assert_array_equal(np.isnan(z), [False, True, False, True])
    assert z[[0, 2]] == pytest.approx([5.0, 5.0])


def test_surface_pickleable(flat_surface: Surface) -> None:
    import pickle

    x = np.array([5.0], dtype=np.float32)
    y = np.array([5.0], dtype=np.float32)
    np.testing.assert_allclose(flat_surface.transform(x, y), 5.0, rtol=1e-5)
    restored = pickle.loads(pickle.dumps(flat_surface))
    np.testing.assert_allclose(
        flat_surface.transform(x, y),
        restored.transform(x, y),
        rtol=1e-5,
    )


def _unit_mesh(name: str, values: np.ndarray):
    """An upright mesh with nodes at whole-number ``(x, y)``, indexed ``(y, x)``."""
    ny, nx = values.shape
    return surface_mesh(name, values, np.arange(float(nx)), np.arange(float(ny)))


def _sloped_values() -> np.ndarray:
    """``z = x + 10 y`` on a 5x5 unit grid, indexed ``(y, x)``."""
    xx, yy = np.meshgrid(np.arange(5.0), np.arange(5.0))
    return (xx + 10 * yy).astype(np.float32)


def _sloped_surface() -> Surface:
    """5x5 grid over [0, 4]² with z = x + 10 y, so every vertex is distinct."""
    return Surface.from_dataset(_unit_mesh("sloped", _sloped_values()))


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (10.0, 2.0, 24.0),
        (10.0, 2.5, 29.0),
        (2.0, -7.0, 2.0),
        (1.5, -7.0, 1.5),
        (-3.0, 9.0, 40.0),
        (1e6, 1e6, 44.0),
    ],
    ids=[
        "east",
        "east-between-nodes",
        "south",
        "south-between-nodes",
        "north-west",
        "far",
    ],
)
def test_transform_extends_the_edge_outward(
    x: float, y: float, expected: float
) -> None:
    """An outside point takes the edge value at its clamped position.

    Between two edge nodes that's the line between them, not the nearer
    node's value.
    """
    surface = _sloped_surface()
    z = surface.transform(
        np.array([x], np.float32), np.array([y], np.float32), extrapolate=True
    )
    assert z == pytest.approx([expected])


def test_extrapolate_leaves_hits_alone() -> None:
    surface = _sloped_surface()
    x = np.array([1.5, 2.5], dtype=np.float32)
    y = np.array([0.5, 3.0], dtype=np.float32)
    np.testing.assert_allclose(
        surface.transform(x, y, extrapolate=True), surface.transform(x, y)
    )


def test_extrapolate_leaves_inner_no_data_alone() -> None:
    """A NaN node inside the surface isn't outside it, so nothing fills it."""
    values = _sloped_values()
    values[2, 2] = np.nan
    surface = Surface.from_dataset(_unit_mesh("holed", values))
    z = surface.transform(np.array([2.0, 0.5]), np.array([2.0, 0.5]), extrapolate=True)
    assert np.isnan(z[0])
    assert z[1] == pytest.approx(5.5)


def test_transform_keeps_valid_nodes_and_edges_beside_a_nan_node() -> None:
    """A NaN node blanks only points that put weight on it.

    Points on a valid node, or on an edge between two valid nodes, keep their
    value even when another corner of their cell is NaN.
    """
    values = _sloped_values()
    values[2, 2] = np.nan
    surface = Surface.from_dataset(_unit_mesh("holed", values))
    x = np.array([1.0, 1.0, 3.0, 1.5, 1.5, 2.5])
    y = np.array([1.0, 1.5, 2.0, 1.0, 2.0, 2.5])
    z = surface.transform(x, y)
    np.testing.assert_allclose(z[:4], [11.0, 16.0, 23.0, 11.5])
    assert np.isnan(z[4:]).all()


def test_rotated_frame_reproduces_a_plane() -> None:
    """A surface at 45 degrees maps each query into its own frame first."""
    origin = np.array([1.5e6, 5.2e6])
    cos = sin = np.sqrt(0.5)
    # NZTM -> frame: rotate by -45 degrees about the origin.
    frame = (
        cos,
        sin,
        -(cos * origin[0] + sin * origin[1]),
        -sin,
        cos,
        sin * origin[0] - cos * origin[1],
    )
    frame_x, frame_y = 30.0 * np.arange(5.0), 30.0 * np.arange(6.0)
    grid_x, grid_y = np.meshgrid(frame_x, frame_y)
    # Frame -> NZTM: rotate back by +45 degrees.
    nztm_x = origin[0] + cos * grid_x - sin * grid_y
    nztm_y = origin[1] + sin * grid_x + cos * grid_y

    def plane(x, y):
        return 0.02 * (x - origin[0]) - 0.01 * (y - origin[1]) + 7.0

    surface = Surface.from_dataset(
        surface_mesh(
            "rotated", plane(nztm_x, nztm_y).astype(np.float32), frame_x, frame_y, frame
        )
    )
    fx = np.array([9.0, 75.0, 3.0, 120.0])
    fy = np.array([21.0, 96.0, 147.0, 30.0])
    x = origin[0] + cos * fx - sin * fy
    y = origin[1] + sin * fx + cos * fy
    np.testing.assert_allclose(surface.transform(x, y), plane(x, y), rtol=1e-6)
    # One row beyond the last is outside.
    beyond_x = origin[0] - sin * 180.0
    beyond_y = origin[1] + cos * 180.0
    assert np.isnan(surface.transform(np.array([beyond_x]), np.array([beyond_y])))


def test_loaded_surface_reads_lazily_and_matches_memory(tmp_path) -> None:
    """A surface opened from Zarr reads its chunks on demand, with the same values."""
    import pickle

    rng = np.random.default_rng(0)
    values = rng.uniform(0.0, 100.0, (40, 30)).astype(np.float32)
    mesh = surface_mesh(
        "random", values, 1.0e6 + 30.0 * np.arange(30), 5.0e6 - 30.0 * np.arange(40)
    )
    path = tmp_path / "random.zarr"
    mesh.chunk({"y": 8, "x": 8}).to_zarr(path)

    loaded = Surface.load(path)
    # Lazily indexed by xarray, not loaded or wrapped in dask.
    assert not isinstance(loaded.values.variable._data, np.ndarray)
    assert loaded.values.chunks is None
    in_memory = Surface.from_dataset(mesh)
    x = rng.uniform(1.0e6 - 100.0, 1.0e6 + 1000.0, 500)
    y = rng.uniform(5.0e6 - 1300.0, 5.0e6 + 100.0, 500)
    for extrapolate in (False, True):
        np.testing.assert_array_equal(
            loaded.transform(x, y, extrapolate), in_memory.transform(x, y, extrapolate)
        )
    restored = pickle.loads(pickle.dumps(loaded))
    np.testing.assert_array_equal(restored.transform(x, y), loaded.transform(x, y))


def test_windows_average_aligned_blocks(tmp_path) -> None:
    """Overlapping windows of one surface average the same blocks."""
    from nzcvm.models.surface import read_surface_window

    rng = np.random.default_rng(1)
    values = rng.uniform(0.0, 100.0, (60, 60)).astype(np.float32)
    # Over the synthetic domain's longitude and latitude in NZTM.
    origin = (1_550_000.0, 5_150_000.0)
    path = tmp_path / "rough.zarr"
    surface_mesh(
        "rough",
        values,
        origin[0] + 100.0 * np.arange(60),
        origin[1] + 100.0 * np.arange(60),
    ).to_zarr(path)
    to_lon_lat = __import__("pyproj").Transformer.from_crs(2193, 4326, always_xy=True)

    def bbox(x0, y0, x1, y1):
        (lon0, lon1), (lat0, lat1) = to_lon_lat.transform([x0, x1], [y0, y1])
        return (lat0, lat1, lon0, lon1)

    a = read_surface_window(
        path, bbox(1_551_000.0, 5_151_000.0, 1_554_000.0, 5_154_000.0), 300.0
    )
    b = read_surface_window(
        path, bbox(1_551_700.0, 5_151_400.0, 1_555_000.0, 5_155_000.0), 300.0
    )
    keys_a = {
        (round(x), round(y)): v
        for x, y, v in zip(a.x.ravel(), a.y.ravel(), a.values.ravel())
    }
    shared = [
        (keys_a[(round(x), round(y))], v)
        for x, y, v in zip(b.x.ravel(), b.y.ravel(), b.values.ravel())
        if (round(x), round(y)) in keys_a
    ]
    assert len(shared) > 4
    from_a, from_b = np.array(shared).T
    np.testing.assert_allclose(from_b, from_a)


def test_tokenizing_reads_no_values(tmp_path, monkeypatch) -> None:
    """dask tokenizes Surface.transform without reading the surface."""
    from dask.base import tokenize
    from xarray.core import indexing

    path = tmp_path / "sloped.zarr"
    _unit_mesh("sloped", _sloped_values()).to_zarr(path)
    surface = Surface.load(path)
    reads = []
    original = indexing.LazilyIndexedArray.get_duck_array
    monkeypatch.setattr(
        indexing.LazilyIndexedArray,
        "get_duck_array",
        lambda self: reads.append(self) or original(self),
    )
    assert tokenize(surface.transform) == tokenize(surface.transform)
    assert not reads


def test_surface_grid_keeps_valid_nodes_beside_a_nan_node() -> None:
    """SurfaceGrid keeps valid nodes and edges next to a NaN node (#170).

    A corner with zero interpolation weight must not turn the result NaN,
    while a point with weight on the NaN corner still comes back NaN.
    """
    from nzcvm.models.surface import SurfaceGrid

    x, y = np.meshgrid(np.arange(0.0, 400.0, 100.0), np.arange(0.0, 300.0, 100.0))
    values = (x + y) / 100.0
    values[1, 2] = np.nan  # node (x=200, y=100) is missing
    grid = SurfaceGrid(x, y, values)

    px = np.array([100.0, 200.0, 150.0, 100.0])
    py = np.array([100.0, 0.0, 0.0, 0.0])
    got, outside = grid(px, py, clamp=False)
    assert not outside.any()
    np.testing.assert_allclose(got, (px + py) / 100.0)
    for qx, qy in zip(px, py):
        value, _ = grid.query(qx, qy, clamp=False)
        assert value == pytest.approx((qx + qy) / 100.0)

    # Clamped onto the valid bottom edge, next to the NaN node one row in.
    value, out = grid.query(150.0, -50.0, clamp=True)
    assert out
    assert value == pytest.approx(1.5)

    # Strictly inside a cell with the NaN corner.
    value, _ = grid.query(150.0, 50.0, clamp=False)
    assert np.isnan(value)


# ---------------------------------------------------------------------------
# surface_range
# ---------------------------------------------------------------------------

# Over the synthetic domain's longitude and latitude in NZTM.
_RANGE_ORIGIN = (1_550_000.0, 5_150_000.0)


def _write_linear_zarr(path, nan_at: tuple[int, int] | None = None):
    """A 60 x 60 upright surface at 100 m spacing with ``z = (dx + 2 dy) / 100``."""
    dx = 100.0 * np.arange(60)
    dy = 100.0 * np.arange(60)
    values = ((dx[None, :] + 2.0 * dy[:, None]) / 100.0).astype(np.float32)
    if nan_at is not None:
        values[nan_at] = np.nan
    surface_mesh(
        "linear", values, _RANGE_ORIGIN[0] + dx, _RANGE_ORIGIN[1] + dy
    ).to_zarr(path)
    return path


def _nztm_bbox(x0: float, y0: float, x1: float, y1: float):
    """The ``(min_lat, max_lat, min_lon, max_lon)`` of an NZTM box."""
    import pyproj

    to_lon_lat = pyproj.Transformer.from_crs(2193, 4326, always_xy=True)
    (lon0, lon1), (lat0, lat1) = to_lon_lat.transform([x0, x1], [y0, y1])
    return (lat0, lat1, lon0, lon1)


def test_surface_range_zarr_contains_the_box_range(tmp_path) -> None:
    """The Zarr range covers the exact depth range over the projected box."""
    import pyproj

    from nzcvm.models.surface import surface_range

    path = _write_linear_zarr(tmp_path / "linear.zarr")
    bbox = _nztm_bbox(1_551_000.0, 5_151_000.0, 1_553_000.0, 5_153_000.0)
    min_lat, max_lat, min_lon, max_lon = bbox

    # z is linear, so its extremes over the box lie on the box's boundary.
    t = np.linspace(0.0, 1.0, 201)
    lon = np.concatenate(
        [min_lon + (max_lon - min_lon) * t, np.full_like(t, max_lon)]
        + [max_lon - (max_lon - min_lon) * t, np.full_like(t, min_lon)]
    )
    lat = np.concatenate(
        [np.full_like(t, min_lat), min_lat + (max_lat - min_lat) * t]
        + [np.full_like(t, max_lat), max_lat - (max_lat - min_lat) * t]
    )
    x, y = pyproj.Transformer.from_crs(4326, 2193, always_xy=True).transform(lon, lat)
    z = ((x - _RANGE_ORIGIN[0]) + 2.0 * (y - _RANGE_ORIGIN[1])) / 100.0

    low, high = surface_range(path, bbox)
    assert low <= z.min()
    assert high >= z.max()
    # Only a window around the box, not the whole surface (0 to 177).
    assert low > 0.0
    assert high < 177.0


def test_surface_range_hdf5_negates_elevation(tmp_path) -> None:
    """The HDF5 range is the negated elevation range of the nodes read."""
    import h5py

    from nzcvm.models.surface import read_surface_file, surface_range

    lon = np.linspace(172.0, 172.5, 11)
    lat = np.linspace(-43.8, -43.4, 9)
    rng = np.random.default_rng(2)
    elevation = rng.uniform(-50.0, 500.0, (len(lat), len(lon)))
    path = tmp_path / "surface.h5"
    with h5py.File(path, "w") as handle:
        handle["latitude"], handle["longitude"] = lat, lon
        handle["elevation"] = elevation

    bbox = (-43.7, -43.5, 172.1, 172.3)
    inside = elevation[
        np.ix_((lat >= bbox[0]) & (lat <= bbox[1]), (lon >= bbox[2]) & (lon <= bbox[3]))
    ]
    assert inside.size and inside.size < elevation.size

    low, high = surface_range(path, bbox)
    assert low == pytest.approx(-inside.max())
    assert high == pytest.approx(-inside.min())
    depth = read_surface_file(path, bbox=bbox).values
    assert (low, high) == (np.min(depth), np.max(depth))


def test_surface_range_ignores_nan_nodes(tmp_path) -> None:
    """A NaN node inside the box makes neither bound NaN."""
    import h5py

    from nzcvm.models.surface import surface_range

    # Node (20, 20) is at NZTM (1_552_000, 5_152_000), inside the box.
    zarr_path = _write_linear_zarr(tmp_path / "holed.zarr", nan_at=(20, 20))
    bbox = _nztm_bbox(1_551_000.0, 5_151_000.0, 1_553_000.0, 5_153_000.0)
    assert np.all(np.isfinite(surface_range(zarr_path, bbox)))

    lon = np.linspace(172.0, 172.5, 11)
    lat = np.linspace(-43.8, -43.4, 9)
    elevation = np.arange(len(lat) * len(lon), dtype=float).reshape(len(lat), -1)
    elevation[4, 4] = np.nan  # (-43.6, 172.2), inside the box below.
    h5_path = tmp_path / "holed.h5"
    with h5py.File(h5_path, "w") as handle:
        handle["latitude"], handle["longitude"] = lat, lon
        handle["elevation"] = elevation
    assert np.all(np.isfinite(surface_range(h5_path, (-43.7, -43.5, 172.1, 172.3))))
