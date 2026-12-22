"""Tests for the basin meshes ``nzcvm basin main`` writes.

The volumetric tests build on a hand-made triangulation of a square, so
they don't depend on the triangulation; ``surface_samples`` and
``triangulate_polygon`` have tests of their own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
import typer
import xarray as xr
from hypothesis import assume, given
from hypothesis import strategies as st

from nzcvm.models.mesh import (
    DEPTH_PROFILE_VARIABLES,
    ModelType,
    TetrahedralMeshSchema,
    mesh_encoding,
)
from nzcvm.models.model import MeshModel
from nzcvm.models.surface import SurfaceGrid
from nzcvm.scripts import construct_mesh
from nzcvm.scripts.construct_mesh import (
    PAD_DEPTH,
    SAMPLES_PER_CELL,
    Triangulation,
    profile_mesh,
    surface_samples,
    triangulate_polygon,
)

SIDE = 1000.0
# Elevation of the four corners, as depth (positive down): the topography
# slopes so the profile's reference surface isn't flat.
TOPOGRAPHY = np.array([0.0, -40.0, -20.0, -60.0])
THICKNESS = 500.0

PROFILE = pd.DataFrame(
    {
        "z": [0.0, 100.0, 300.0],
        "thickness": [100.0, 200.0, 1e6],
        "rho": [1800.0, 2000.0, 2200.0],
        "vp": [1500.0, 2000.0, 2500.0],
        "vs": [400.0, 800.0, 1200.0],
        "qp": [40.0, 80.0, 120.0],
        "qs": [20.0, 40.0, 60.0],
    }
)


def _square() -> Triangulation:
    """Triangulate a square with its diagonal from corner 1 to corner 2."""
    vertices = np.array([[0.0, 0.0], [SIDE, 0.0], [0.0, SIDE], [SIDE, SIDE]])
    return Triangulation(vertices, np.array([[0, 1, 2], [1, 3, 2]]))


def _topography(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The planar interpolant of TOPOGRAPHY over the triangulation."""
    u, v = x / SIDE, y / SIDE
    lower = u + v <= 1.0
    t0, t1, t2, t3 = TOPOGRAPHY
    return np.where(
        lower,
        t0 + (t1 - t0) * u + (t2 - t0) * v,
        t3 + (t2 - t3) * (1.0 - u) + (t1 - t3) * (1.0 - v),
    )


def _topography_at(x: float, y: float) -> float:
    return float(_topography(np.array(x), np.array(y)))


def _mesh(
    pad_top: bool = False,
    bottom: np.ndarray | None = None,
    model: pd.DataFrame = PROFILE,
):
    return profile_mesh(
        "square",
        shapely.box(0.0, 0.0, SIDE, SIDE),
        _square(),
        TOPOGRAPHY.copy(),
        TOPOGRAPHY + THICKNESS if bottom is None else bottom,
        model,
        culling_volume=1e-3,
        pad_top=pad_top,
        priority=3,
        topography_range=(0.0, 0.0),
    )


def _expected_vs(depth: np.ndarray) -> np.ndarray:
    tops = PROFILE["z"].to_numpy()
    return PROFILE["vs"].to_numpy()[np.searchsorted(tops[1:], depth, side="right")]


def test_one_layer_of_depth_profile_tetrahedra() -> None:
    mesh = _mesh()
    # Each triangle gives three tetrahedra however many profile layers there are.
    assert mesh.sizes["j"] == 6
    assert (mesh.model_type.values == ModelType.DEPTH_PROFILE).all()
    assert (mesh.priority.values == 3).all()
    assert mesh.has_depth_profile


def test_vertex_depth_is_its_z() -> None:
    """A basin mesh is in depth below the topography, so depth is z."""
    mesh = _mesh()
    np.testing.assert_allclose(mesh.depth.values, mesh.z.values)


# Avoid the layer boundaries, where rounding picks either layer.
interior = st.floats(min_value=0.01 * SIDE, max_value=0.99 * SIDE)
depths = st.floats(min_value=1.0, max_value=THICKNESS - 1.0).filter(
    lambda d: abs(d - 100.0) > 0.5 and abs(d - 300.0) > 0.5
)


@given(x=interior, y=interior, depth=depths)
def test_query_evaluates_profile_at_depth(x: float, y: float, depth: float) -> None:
    """A basin's z is depth below the topography. The profile reads it."""
    z = _topography_at(x, y) + depth
    # Avoid the layer boundaries, where rounding picks either layer.
    assume(abs(z - 100.0) > 0.5 and abs(z - 300.0) > 0.5)
    model = MeshModel.from_mesh(_mesh())
    quality = model.query(x, y, z)
    assert quality is not None
    assert quality.vs == pytest.approx(_expected_vs(np.array(z)))
    assert quality.alpha == pytest.approx(1.0)


def test_pad_top_extends_first_layer_upwards() -> None:
    model = MeshModel.from_mesh(_mesh(pad_top=True))
    x = y = 0.3 * SIDE
    above = _topography_at(x, y) - 0.5 * PAD_DEPTH
    quality = model.query(x, y, above)
    assert quality is not None
    assert quality.vs == PROFILE["vs"].iloc[0]
    assert MeshModel.from_mesh(_mesh(pad_top=False)).query(x, y, above) is None


def test_zero_thickness_column_is_culled() -> None:
    bottom = TOPOGRAPHY + THICKNESS
    # Corner 4 (index 3) belongs only to the upper triangle.
    bottom[3] = TOPOGRAPHY[3]
    mesh = _mesh(bottom=bottom)
    # Its prism keeps the two tetrahedra with one vertex on the pinched column.
    assert mesh.sizes["j"] == 5
    TetrahedralMeshSchema.from_dataset(mesh)


def test_profile_mesh_round_trips_through_zarr(tmp_path: Path) -> None:
    path = tmp_path / "square.zarr"
    mesh = _mesh()
    mesh.to_zarr(path, encoding=mesh_encoding(mesh))
    reloaded = TetrahedralMeshSchema.from_dataset(xr.open_zarr(path))
    assert reloaded.has_depth_profile
    np.testing.assert_array_equal(reloaded.profile_vs.values, PROFILE["vs"])

    model = MeshModel.from_path(path)
    x = y = 0.25 * SIDE
    z = _topography_at(x, y) + 200.0
    quality = model.query(x, y, z)
    assert quality is not None
    assert quality.vs == 800.0


def test_partial_profile_is_rejected() -> None:
    incomplete = _mesh().drop_vars("profile_vs")
    with pytest.raises(TypeError):
        TetrahedralMeshSchema.from_dataset(incomplete)


def test_depth_profile_cells_need_a_profile() -> None:
    mesh = _mesh().drop_vars([*DEPTH_PROFILE_VARIABLES, "layer"])
    with pytest.raises(ValueError, match="has no profile"):
        MeshModel.from_mesh(TetrahedralMeshSchema.from_dataset(mesh))


def test_uniform_model_is_a_one_layer_profile() -> None:
    model = construct_mesh.uniform_model(2000.0, 2500.0, 1000.0, 100.0, 50.0)
    quality = MeshModel.from_mesh(_mesh(model=model)).query(100.0, 100.0, 300.0)
    assert quality is not None
    assert quality.vs == 1000.0


def test_uniform_model_with_layer_bottoms_matches_the_file_layout(
    tmp_path: Path,
) -> None:
    """Generated layers match the same layers read from a 1-D model file."""
    bottoms = [50.0, 100.0, 200.0]
    path = tmp_path / "uniform.fd_modfile"
    path.write_text(
        "DEF HST\n"
        + "".join(f"1.8 2.0 1.81 38 19 {bottom / 1000.0}\n" for bottom in bottoms)
    )
    generated = construct_mesh.uniform_model(
        1810.0, 1800.0, 2000.0, 38.0, 19.0, layer_bottoms=bottoms
    )
    pd.testing.assert_frame_equal(
        generated, construct_mesh.read_layered_model(path), check_dtype=False
    )


@pytest.mark.parametrize("bottoms", [[], [100.0, 50.0], [50.0, 50.0]])
def test_uniform_model_rejects_bad_layer_bottoms(bottoms: list[float]) -> None:
    with pytest.raises(ValueError, match="increasing"):
        construct_mesh.uniform_model(1.0, 1.0, 1.0, 1.0, 1.0, layer_bottoms=bottoms)


def test_layered_mesh_round_trips_through_zarr(tmp_path: Path) -> None:
    """``--layered`` meshes have no depth profile and still write and query."""
    layers = construct_mesh.slice_with_model(
        _square(),
        TOPOGRAPHY.copy(),
        TOPOGRAPHY + THICKNESS,
        PROFILE,
        culling_volume=1e-3,
        pad_top=False,
    )
    mesh = construct_mesh.construct_volumetric_mesh(
        "layered",
        shapely.box(0.0, 0.0, SIDE, SIDE),
        layers,
        priority=3,
        topography_range=(0.0, 0.0),
    )
    # One slice of three tetrahedra per triangle per profile layer.
    assert mesh.sizes["j"] == 2 * 3 * len(PROFILE)
    path = tmp_path / "layered.zarr"
    mesh.to_zarr(path, encoding=mesh_encoding(mesh))
    reloaded = TetrahedralMeshSchema.from_dataset(xr.open_zarr(path))
    assert not reloaded.has_depth_profile

    x = y = 0.25 * SIDE
    z = _topography_at(x, y) + 200.0
    quality = MeshModel.from_path(path).query(x, y, z)
    assert quality is not None
    assert quality.vs == pytest.approx(800.0)


def test_basin_stops_at_the_bottom_of_the_model() -> None:
    shallow = PROFILE.assign(thickness=[100.0, 200.0, 50.0])
    mesh = _mesh(model=shallow)
    # The last layer ends 350 m below the topography, above the 500 m basement.
    np.testing.assert_allclose(mesh.depth.values.max(), 350.0, atol=1e-3)


def test_zero_thickness_layers_are_dropped() -> None:
    repeated = pd.concat([PROFILE.iloc[:2], PROFILE.iloc[1:]], ignore_index=True)
    mesh = _mesh(model=repeated)
    np.testing.assert_array_equal(mesh.profile_top.values, PROFILE["z"])


def test_decreasing_layer_tops_are_rejected() -> None:
    with pytest.raises(ValueError, match="increase"):
        _mesh(model=PROFILE.assign(z=[0.0, 300.0, 100.0]))


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------


def _grid(f, n: int = 21) -> SurfaceGrid:
    """A surface over a grid slightly larger than the square."""
    axis = np.linspace(-0.1 * SIDE, 1.1 * SIDE, n)
    x, y = np.meshgrid(axis, axis)
    return SurfaceGrid(x, y, f(x, y))


SQUARE = shapely.box(0.0, 0.0, SIDE, SIDE)


def _bump(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 300.0 * np.exp(-((x - 400.0) ** 2 + (y - 600.0) ** 2) / 1e5)


def _interpolate(
    triangulation: Triangulation, grid: SurfaceGrid, points: np.ndarray
) -> np.ndarray:
    """The triangulation's linear interpolant of `grid` at `points`."""
    corners = triangulation.vertices[triangulation.triangles]  # (T, 3, 2)
    corner_values = grid(corners[..., 0].ravel(), corners[..., 1].ravel())[0]
    corner_values = corner_values.reshape(-1, 3)
    # Barycentric coordinates of every point in every triangle.
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    basis = np.stack((b - a, c - a), axis=2)  # (T, 2, 2)
    offset = points[:, None, :] - a[None]  # (N, T, 2)
    lb, lc = np.einsum("tij,ntj->nti", np.linalg.inv(basis), offset).transpose(2, 0, 1)
    weights = np.stack((1 - lb - lc, lb, lc), axis=2)  # (N, T, 3)
    inside = (weights >= -1e-9).all(axis=2)
    triangle = inside.argmax(axis=1)
    assert inside.any(axis=1).all()
    rows = np.arange(len(points))
    return (weights[rows, triangle] * corner_values[triangle]).sum(axis=1)


def test_samples_refine_the_grid_inside_the_outline() -> None:
    grid = _grid(_bump)
    points, spacing = surface_samples(grid, SQUARE, per_cell=2)
    assert shapely.contains_xy(SQUARE, points[:, 0], points[:, 1]).all()
    # The lattice is twice as fine as the 60 m grid, and covers the square.
    assert spacing == pytest.approx(30.0)
    assert np.diff(np.unique(points[:, 0])).max() == pytest.approx(30.0)
    assert len(points) == len(np.unique(points[:, 0])) * len(np.unique(points[:, 1]))


def test_plane_needs_only_the_outline() -> None:
    plane = _grid(lambda x, y: 0.3 * x - 0.2 * y + 7.0)
    triangulation = triangulate_polygon(SQUARE, [(plane, 1.0)])
    assert len(triangulation.triangles) == 2


@pytest.mark.parametrize("tolerance", [1.0, 10.0])
def test_triangulation_fits_samples_within_tolerance(tolerance: float) -> None:
    grid = _grid(_bump)
    triangulation = triangulate_polygon(SQUARE, [(grid, tolerance)])
    points, spacing = surface_samples(grid, SQUARE, SAMPLES_PER_CELL)
    # The outline too, at the lattice spacing.
    outline = shapely.segmentize(SQUARE.exterior, spacing)
    points = np.r_[points, np.asarray(outline.coords)[:-1]]
    values, _ = grid(points[:, 0], points[:, 1])
    error = np.abs(_interpolate(triangulation, grid, points) - values)
    assert error.max() <= tolerance + 1e-6
    # A looser tolerance needs fewer triangles than the samples.
    assert len(triangulation.triangles) < len(points)


def test_max_edge_caps_triangle_size() -> None:
    flat = _grid(lambda x, y: np.zeros_like(x))
    triangulation = triangulate_polygon(SQUARE, [(flat, 1.0)], max_edge=300.0)
    corners = triangulation.vertices[triangulation.triangles]
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    assert edges.max() <= 300.0 + 1e-6


def test_depth_below_measures_from_the_topography() -> None:
    x, y = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    topography = SurfaceGrid(x, y, -10.0 - x)  # rising to the east
    basement = SurfaceGrid(x, y, np.full_like(x, 200.0))
    depth = construct_mesh.depth_below(basement, topography)
    np.testing.assert_allclose(depth.values, 210.0 + x)


# ---------------------------------------------------------------------------
# Stacked layers sharing one triangulation
# ---------------------------------------------------------------------------


def _stack_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """A synthetic DEM, basin outline and basement, plus a horizon halfway down."""
    import h5py
    from typer.testing import CliRunner

    from nzcvm.scripts.synthetic import app as synthetic_app

    runner = CliRunner()
    for args in (
        ["dem", str(tmp_path / "dem.h5"), "--samples", "24"],
        ["basin", "gully", str(tmp_path), "--samples", "24"],
    ):
        result = runner.invoke(synthetic_app, args)
        assert result.exit_code == 0, result.output
    dem_path = tmp_path / "dem.h5"
    basement_path = tmp_path / "gully_basement.h5"
    with h5py.File(basement_path) as f:
        longitude, latitude = f["longitude"][:], f["latitude"][:]
        basement = f["elevation"][:]
    dem = construct_mesh.read_surface_window(dem_path)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    x, y = pyproj.Transformer.from_crs(4326, 2193, always_xy=True).transform(
        lon_grid, lat_grid
    )
    ground = -dem(x.ravel(), y.ravel(), clamp=True)[0].reshape(x.shape)
    middle_path = tmp_path / "middle.h5"
    with h5py.File(middle_path, "w") as f:
        f["longitude"], f["latitude"] = longitude, latitude
        f["elevation"] = (ground + basement) / 2
    return tmp_path / "gully_outline.geojson", dem_path, middle_path, basement_path


def _build(*args: str | Path) -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(construct_mesh.app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output


def _columns(mesh: xr.Dataset, reduce) -> pd.Series:
    """The top or bottom (by *reduce*) depth of each vertex column, by (x, y)."""
    frame = pd.DataFrame({"x": mesh.x.values, "y": mesh.y.values, "z": mesh.z.values})
    return frame.groupby(["x", "y"]).z.agg(reduce)


def test_stacked_layers_share_their_interface(tmp_path: Path) -> None:
    _assert_stack_meets(tmp_path, *_stack_inputs(tmp_path))


def test_stacked_layers_meet_over_bases_at_different_spacings(
    tmp_path: Path,
) -> None:
    """Every layer averages a Zarr DEM to the stack's spacing, not its own base's.

    The basement here has half the horizon's resolution, so each layer's own
    basement would average the DEM differently and convert the shared horizon
    to different depths.
    """
    import h5py
    from typer.testing import CliRunner

    from nzcvm.scripts.surface_cli import app as surface_app

    outline, dem_h5, middle, basement = _stack_inputs(tmp_path)
    coarse = tmp_path / "coarse_basement.h5"
    with h5py.File(basement) as source, h5py.File(coarse, "w") as f:
        f["longitude"] = source["longitude"][::2]
        f["latitude"] = source["latitude"][::2]
        f["elevation"] = source["elevation"][::2, ::2]
    fine = construct_mesh.median_spacing(construct_mesh.read_surface_window(middle))
    dem = tmp_path / "dem.zarr"
    result = CliRunner().invoke(
        surface_app, [str(dem_h5), str(dem), "--spacing", str(fine / 4)]
    )
    assert result.exit_code == 0, result.output
    _assert_stack_meets(tmp_path, outline, dem, middle, coarse)


def _assert_stack_meets(
    tmp_path: Path, outline: Path, dem: Path, middle: Path, basement: Path
) -> None:
    """Build the two layers of a stack in one run and check they meet."""
    uniform = "rho=2000,vp=2000,vs=800,qp=80,qs=40"
    upper, lower = tmp_path / "upper.zarr", tmp_path / "lower.zarr"
    _build(
        "main",
        outline,
        dem,
        dem,
        middle,
        basement,
        *("--topography", dem),
        *("--output", upper, "--output", lower),
        *("--priority", "1", "--priority", "2"),
        *("--model", uniform, "--model", uniform),
    )

    upper_bottom = _columns(xr.open_zarr(upper), "max")
    lower_top = _columns(xr.open_zarr(lower), "min")
    shared = upper_bottom.index.intersection(lower_top.index)
    assert len(shared) > 10
    # A padded lower layer would start PAD_DEPTH above the upper one's bottom.
    np.testing.assert_array_equal(upper_bottom[shared], lower_top[shared])


def test_each_layer_needs_its_own_options(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    outline, dem, middle, basement = _stack_inputs(tmp_path)
    result = CliRunner().invoke(
        construct_mesh.app,
        [
            "main",
            *map(str, (outline, dem, dem, middle, basement)),
            *("--topography", str(dem)),
            *("--output", str(tmp_path / "only.zarr")),
            *("--priority", "1"),
            *("--model", "rho=2000,vp=2000,vs=800,qp=80,qs=40"),
        ],
    )
    assert result.exit_code != 0
    assert "2 layer(s)" in result.output


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("rho=1,vp=2,vs=3,qp=4", "exactly"),
        ("no/such/model.fd_modfile", "No 1-D model file"),
        ("rho=1,vp=2,vs=3,qp=4,qs", "Can't read uniform qualities"),
        ("rho=1,vp=2,vs=3,qp=4,qs=abc", "Can't read uniform qualities"),
        ("rho=1,vp=2,vs=3,qp=4,qs=5,", "Can't read uniform qualities"),
    ],
)
def test_read_model_rejects_bad_specs(spec: str, message: str) -> None:
    with pytest.raises(typer.BadParameter, match=message):
        construct_mesh.read_model(spec)


@pytest.mark.parametrize("layer_bottoms", ["100,abc", "100,200,"])
def test_main_rejects_bad_layer_bottoms(tmp_path: Path, layer_bottoms: str) -> None:
    from typer.testing import CliRunner

    path = tmp_path / "surface.h5"
    path.touch()
    result = CliRunner().invoke(
        construct_mesh.app,
        [
            "main",
            *map(str, (path, path, path, path)),
            *("--topography", str(path)),
            *("--output", str(tmp_path / "out.zarr")),
            *("--priority", "1"),
            *("--model", "rho=2000,vp=2000,vs=800,qp=80,qs=40"),
            *("--layer-bottoms", layer_bottoms),
        ],
    )
    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Invalid value" in result.output
    assert "comma-separated" in result.output


def test_read_model_reads_uniform_qualities() -> None:
    model = construct_mesh.read_model("rho=1,vp=2,vs=3,qp=4,qs=5")
    assert model[["rho", "vp", "vs", "qp", "qs"]].iloc[0].tolist() == [1, 2, 3, 4, 5]


def test_depth_mesh_bounds_span_its_depths_over_the_topography() -> None:
    """A depth mesh's bounds hold the elevation range it can occupy."""
    mesh = profile_mesh(
        "square",
        shapely.box(0.0, 0.0, SIDE, SIDE),
        _square(),
        TOPOGRAPHY.copy(),
        TOPOGRAPHY + THICKNESS,
        PROFILE,
        culling_volume=1e-3,
        pad_top=False,
        priority=3,
        topography_range=(-300.0, 20.0),
    )
    min_x, min_y, min_z, max_x, max_y, max_z = mesh.attrs["aabb"]
    assert (min_x, min_y, max_x, max_y) == pytest.approx((0.0, 0.0, SIDE, SIDE))
    margin = construct_mesh.ELEVATION_MARGIN
    assert min_z == pytest.approx(-300.0 + float(mesh.z.min()) - margin)
    assert max_z == pytest.approx(20.0 + float(mesh.z.max()) + margin)


def test_layer_bottoms_only_split_a_uniform_model(tmp_path: Path) -> None:
    model_file = tmp_path / "model.fd_modfile"
    model_file.write_text("header\n1.8 0.5 1.9 50 25 0.1\n")
    with pytest.raises(typer.BadParameter, match="uniform"):
        construct_mesh.read_model(str(model_file), layer_bottoms=[50.0, 100.0])
    layers = construct_mesh.read_model(
        "rho=1810,vp=1800,vs=2000,qp=38,qs=19", layer_bottoms=[50.0, 100.0]
    )
    assert layers["bottom_depth"].tolist() == [50.0, 100.0]


def test_depths_come_from_the_reference_topography(tmp_path: Path) -> None:
    """A query topography 100 m higher moves the bounds, not the depths."""
    from typer.testing import CliRunner

    from nzcvm.scripts.surface_cli import app as surface_app

    outline, dem, _, basement = _stack_inputs(tmp_path)
    flat = tmp_path / "dem.zarr"
    result = CliRunner().invoke(surface_app, [str(dem), str(flat)])
    assert result.exit_code == 0, result.output
    raised = tmp_path / "raised.zarr"
    with xr.open_zarr(flat) as surface:
        # A surface stores depth, the negation of elevation. Higher ground
        # stores 100 m less.
        (surface - 100.0).assign_attrs(surface.attrs).to_zarr(raised)

    meshes = {}
    for name, topography in (("same", flat), ("raised", raised)):
        meshes[name] = tmp_path / f"{name}.zarr"
        _build(
            "main",
            outline,
            dem,
            dem,
            basement,
            *("--topography", topography),
            *("--output", meshes[name]),
            *("--priority", "1"),
            *("--model", "rho=2000,vp=2000,vs=800,qp=80,qs=40"),
        )
    same, raised_mesh = (xr.open_zarr(meshes[name]) for name in ("same", "raised"))
    np.testing.assert_array_equal(same.z.values, raised_mesh.z.values)
    shift = np.subtract(raised_mesh.attrs["aabb"], same.attrs["aabb"])
    np.testing.assert_allclose(shift[[2, 5]], -100.0, atol=1.0)


# ---------------------------------------------------------------------------
# Layered meshes, piece by piece
# ---------------------------------------------------------------------------


def _unit_tetra_layer(offset: float, quality: float, n_tetra: int = 1):
    """A layer of *n_tetra* tetrahedra on four vertices, shifted *offset* down."""
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    vertices[:, 2] += offset
    tetra = np.tile([[0, 1, 2, 3]], (n_tetra, 1))
    return construct_mesh.Layer(
        vertices=vertices,
        tetra=tetra,
        rho=quality + 0.5,
        vp=quality + 1.5,
        vs=quality + 2.5,
        qp=quality + 3.5,
        qs=quality + 4.5,
        alpha=quality / 10.0,
    )


def test_volumetric_mesh_stacks_layers_with_offset_indices() -> None:
    """Each layer's tetrahedra index its own vertices in the stacked mesh."""
    layers = [
        _unit_tetra_layer(0.0, 10.0, n_tetra=2),
        _unit_tetra_layer(1.0, 20.0, n_tetra=1),
        _unit_tetra_layer(2.0, 30.0, n_tetra=2),
    ]
    geometry = shapely.box(0.0, 0.0, 1.0, 1.0)
    mesh = construct_mesh.construct_volumetric_mesh(
        "stack",
        geometry,
        layers,
        priority=7,
        topography_range=(-10.0, 5.0),
        crs="EPSG:3857",
    )
    np.testing.assert_array_equal(
        mesh.connectivity.values,
        [[0, 1, 2, 3]] * 2 + [[4, 5, 6, 7]] + [[8, 9, 10, 11]] * 2,
    )
    # Every tetrahedron's corners lie in its own layer.
    corner_z = mesh.z.values[mesh.connectivity.values]
    np.testing.assert_array_equal(corner_z.min(axis=1), [0.0, 0.0, 1.0, 2.0, 2.0])
    for field, shift in [
        ("rho", 0.5),
        ("vp", 1.5),
        ("vs", 2.5),
        ("qp", 3.5),
        ("qs", 4.5),
    ]:
        values = mesh[field].values
        assert values.dtype == np.float32
        np.testing.assert_array_equal(values, np.repeat([10.0, 20.0, 30.0], 4) + shift)
    np.testing.assert_allclose(mesh.alpha.values, np.repeat([1.0, 2.0, 3.0], 4))
    assert (mesh.model_type.values == ModelType.INTERPOLATE).all()
    assert mesh.model_type.dtype == np.uint8
    assert (mesh.priority.values == 7).all()
    assert mesh.attrs["name"] == "stack"
    assert mesh.attrs["crs"] == "EPSG:3857"
    assert mesh.attrs["geometry"] == shapely.to_wkb(geometry, hex=True)
    margin = construct_mesh.ELEVATION_MARGIN
    assert mesh.attrs["aabb"] == pytest.approx(
        [0.0, 0.0, -10.0 - margin, 1.0, 1.0, 5.0 + 3.0 + margin]
    )


def _slice(pad_top: bool, top=None, bottom=None, model=PROFILE):
    return construct_mesh.slice_with_model(
        _square(),
        TOPOGRAPHY.copy() if top is None else top,
        TOPOGRAPHY + THICKNESS if bottom is None else bottom,
        model,
        culling_volume=1e-3,
        pad_top=pad_top,
    )


def test_slices_follow_the_model_layers() -> None:
    layers = _slice(pad_top=False)
    assert [layer.vs for layer in layers] == PROFILE["vs"].tolist()
    assert [layer.rho for layer in layers] == PROFILE["rho"].tolist()
    assert all(layer.alpha == 1.0 for layer in layers)
    # Each slice spans from the previous one's bottom to its own.
    tops = [float(layer.vertices[::2, 2].min()) for layer in layers]
    bottoms = [float(layer.vertices[1::2, 2].max()) for layer in layers]
    assert tops == pytest.approx([TOPOGRAPHY.min(), 100.0, 300.0])
    assert bottoms == pytest.approx([100.0, 300.0, THICKNESS + TOPOGRAPHY.max()])


def test_pad_top_raises_only_the_first_slice() -> None:
    plain = _slice(pad_top=False)
    padded = _slice(pad_top=True)
    np.testing.assert_allclose(
        padded[0].vertices[::2, 2], plain[0].vertices[::2, 2] - PAD_DEPTH
    )
    np.testing.assert_array_equal(padded[0].vertices[1::2], plain[0].vertices[1::2])
    for later, unpadded in zip(padded[1:], plain[1:], strict=True):
        np.testing.assert_array_equal(later.vertices, unpadded.vertices)


def test_pad_top_raises_the_first_emitted_slice() -> None:
    """A layer above the whole basin emits nothing, so the next one is padded."""
    # TOPOGRAPHY lies between 60 m up and 0 m, so the top surface lies 110
    # to 170 m down, below the first layer's 100 m bottom.
    top = TOPOGRAPHY + 170.0
    padded = _slice(pad_top=True, top=top)
    assert [layer.vs for layer in padded] == PROFILE["vs"].tolist()[1:]
    np.testing.assert_allclose(padded[0].vertices[::2, 2], top - PAD_DEPTH)


def test_slicing_stops_once_the_basin_is_full() -> None:
    """Layers below the basement emit nothing."""
    bottom = np.full(4, 200.0)
    layers = _slice(pad_top=False, bottom=bottom)
    assert [layer.vs for layer in layers] == PROFILE["vs"].tolist()[:2]
    assert float(layers[-1].vertices[:, 2].max()) == pytest.approx(200.0)


def test_slicing_skips_layers_culled_to_nothing() -> None:
    """A layer too thin to keep any tetrahedron is skipped, not emitted."""
    flat = np.zeros(4)
    model = PROFILE.assign(z=[0.0, 1e-9, 300.0], thickness=[1e-9, 299.999999999, 1e6])
    layers = _slice(pad_top=False, top=flat, bottom=flat + THICKNESS, model=model)
    assert [layer.vs for layer in layers] == PROFILE["vs"].tolist()[1:]
    assert float(layers[0].vertices[:, 2].min()) == pytest.approx(0.0)


def test_mesh_constraints_fill_missing_values_from_the_other_surface() -> None:
    top = np.array([0.0, np.nan, 10.0, 50.0])
    bottom = np.array([np.nan, 20.0, 30.0, 40.0])
    top, bottom = construct_mesh.enforce_mesh_constraints(top, bottom)
    # A missing bottom crimps to the top, a missing top to the bottom, and a
    # top below the bottom rises to it.
    np.testing.assert_array_equal(top, [0.0, 20.0, 10.0, 40.0])
    np.testing.assert_array_equal(bottom, [0.0, 20.0, 30.0, 40.0])


def test_mesh_constraints_reject_columns_missing_both_surfaces() -> None:
    top = np.array([0.0, np.nan, np.nan])
    bottom = np.array([1.0, np.nan, np.nan])
    with pytest.raises(ValueError, match="nan values in both") as error:
        construct_mesh.enforce_mesh_constraints(top, bottom)
    assert "array([1, 2])" in "".join(error.value.__notes__)


def test_interpolate_surface_extends_its_edge(
    capsys: pytest.CaptureFixture[str],
) -> None:
    x, y = np.meshgrid(np.arange(3.0), np.arange(3.0), indexing="ij")
    grid = SurfaceGrid(x, y, 10.0 * x)
    values = construct_mesh.interpolate_surface(
        grid, np.array([[1.0, 1.0], [5.0, 1.0], [-1.0, 1.0]]), label="plane"
    )
    np.testing.assert_allclose(values, [10.0, 20.0, 0.0])
    assert "2 of 3 vertices fell outside the extent of the plane" in (
        capsys.readouterr().out
    )


def test_retain_connected_keeps_pieces_touching_the_basin() -> None:
    inner = shapely.box(0.0, 0.0, 1.0, 1.0)
    assert construct_mesh.retain_connected(inner, inner) is inner
    touching = shapely.box(0.5, 0.5, 2.0, 2.0)
    stray = shapely.box(5.0, 5.0, 6.0, 6.0)
    kept = construct_mesh.retain_connected(
        shapely.MultiPolygon([touching, stray]), inner
    )
    assert kept.equals(touching)
    with pytest.raises(TypeError, match="Invalid geometry"):
        construct_mesh.retain_connected(shapely.Point(0.0, 0.0), inner)


def test_samples_cover_the_grid_when_no_node_is_near_the_outline() -> None:
    """An outline between the nodes of a coarse grid samples the whole grid."""
    x, y = np.meshgrid([0.0, 2 * SIDE], [0.0, 2 * SIDE])
    grid = SurfaceGrid(x, y, np.zeros_like(x))
    outline = shapely.box(0.4 * SIDE, 0.4 * SIDE, 0.6 * SIDE, 0.6 * SIDE)
    points, spacing = surface_samples(grid, outline, per_cell=4)
    # The lattice spans the one cell at a quarter of its edge, and only the
    # sample at its centre lies inside the outline.
    assert spacing == pytest.approx(SIDE / 2)
    np.testing.assert_allclose(points, [[SIDE / 2, SIDE / 2]])


def _basin(smoothing: float = 0.0) -> construct_mesh.Basin:
    inner = shapely.box(0.0, 0.0, 0.5 * SIDE, SIDE)
    return construct_mesh.Basin(
        construct_mesh.BasinOutline(inner, SQUARE, smoothing),
        _square(),
        topography_range=(0.0, 0.0),
        crs="EPSG:2193",
    )


def test_mesh_layer_slices_a_layered_basin(tmp_path: Path) -> None:
    top = np.array([0.0, np.nan, 0.0, 0.0])
    layer = construct_mesh.BasinLayer(
        top,
        np.full(4, 400.0),
        PROFILE,
        priority=2,
        output=tmp_path / "slices.zarr",
        pad_top=False,
    )
    mesh = construct_mesh.mesh_layer(
        _basin(), layer, construct_mesh.MeshOptions(1e-3, layered=True)
    )
    # The constraints work on copies.
    assert np.isnan(layer.top[1])
    assert mesh.attrs["name"] == "slices"
    assert (mesh.model_type.values == ModelType.INTERPOLATE).all()
    assert (mesh.priority.values == 2).all()
    assert not mesh.has_depth_profile
    # The missing top crimps to the bottom, so the column at (SIDE, 0) has no
    # thickness and keeps only vertices at the bottom.
    pinched = (mesh.x.values == SIDE) & (mesh.y.values == 0.0)
    assert pinched.any()
    np.testing.assert_array_equal(mesh.z.values[pinched], 400.0)
    np.testing.assert_array_equal(np.unique(mesh.vs.values), PROFILE["vs"])


def test_smoothing_band_fades_alpha_with_distance() -> None:
    mesh = _mesh()
    construct_mesh.fade_smoothing_band(mesh, _basin(smoothing=0.0).outline)
    assert (mesh.alpha.values == 1.0).all()
    construct_mesh.fade_smoothing_band(mesh, _basin(smoothing=SIDE).outline)
    # The inner outline covers x <= SIDE / 2, so the far corners are half way
    # across the band.
    expected = np.where(mesh.x.values > 0.0, 0.5, 1.0)
    np.testing.assert_allclose(mesh.alpha.values, expected)


def test_validate_rejects_degenerate_tetrahedra(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    good = tmp_path / "good.zarr"
    mesh = _mesh()
    mesh.to_zarr(good, encoding=mesh_encoding(mesh))
    result = CliRunner().invoke(construct_mesh.app, ["validate", str(good)])
    assert result.exit_code == 0, result.output
    assert "good Minimum tetra volume" in result.output
    assert "Total dataset in-memory requirements" in result.output

    flat = tmp_path / "flat.zarr"
    mesh["z"].loc[:] = 0.0
    mesh.to_zarr(flat, encoding=mesh_encoding(mesh))
    result = CliRunner().invoke(construct_mesh.app, ["validate", str(good), str(flat)])
    assert result.exit_code != 0
    assert "Total dataset" not in result.output
