"""Shared fixtures for the nzcvm test suite."""

import gc
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import shapely
import xarray as xr
from hypothesis import HealthCheck, settings
from typer.testing import CliRunner

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import Coordinate
from nzcvm.grids.grid import Grid, GridSchema
from nzcvm.layers.core import Layer
from nzcvm.models.mesh import surface_mesh
from nzcvm.models.model import ModelTree
from nzcvm.qualities import Qualities, QualitiesSchema
from nzcvm.query import ModelRange
from nzcvm.scripts.nzcvm_cli import app
from nzcvm.velocity_model import VelocityModel

# ---------------------------------------------------------------------------
# Hypothesis profiles
#
# ``deadline=None`` matters here: several property tests build a fresh
# xarray Dataset per example, which is slow enough to trip the default
# deadline on a loaded machine.
# ---------------------------------------------------------------------------

settings.register_profile(
    "default",
    deadline=None,
    max_examples=50,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
settings.register_profile("ci", deadline=None, max_examples=300)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "default"))

# ---------------------------------------------------------------------------
# Rust-level helpers
# ---------------------------------------------------------------------------


def _mesh_model(
    rho: float = 2700.0,
    vp: float = 6000.0,
    vs: float = 3500.0,
    qp: float = 200.0,
    qs: float = 100.0,
    alpha: float = 1.0,
    priority: int = 0,
    name: str | None = None,
):
    """Return a raw PyMeshModel wrapping one unit tetrahedron."""
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2, 3]], dtype=np.uint64)
    qualities = np.tile(
        np.array([rho, vp, vs, qp, qs, alpha], dtype=np.float32), (4, 1)
    )
    bounds = [*vertices.min(axis=0), *vertices.max(axis=0)]
    builder = _nzcvm.MeshModelBuilder(
        vertices, faces, np.uint8(priority), "elevation", bounds
    )
    if name is not None:
        builder.name(name)
    return builder.interpolated(qualities)


@pytest.fixture()
def unit_tetrahedron_mesh():
    """Raw PyMeshModel for one unit tetrahedron."""
    return _mesh_model()


@pytest.fixture()
def unit_tetrahedron_tree():
    """Raw PyModelTree containing one unit tetrahedron."""
    return _nzcvm.model_tree([_mesh_model()])


# ---------------------------------------------------------------------------
# Grid fixture
# ---------------------------------------------------------------------------


def make_grid(
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    x0: float = 0.1,
    depth0: float = 0.0,
) -> Grid:
    """Construct a minimal concrete (non-dask) Grid for layer tests."""
    x = np.full((nx, ny, nz), x0, dtype=np.float32)
    y = np.full((nx, ny, nz), x0, dtype=np.float32)
    z = np.full((nx, ny, nz), x0, dtype=np.float32)
    depth = np.zeros((nx, ny, nz), dtype=np.float32) + depth0

    return GridSchema.new(
        x=x,
        y=y,
        z=z,
        depth=depth,
        nominal_depth=np.zeros(nz, dtype=np.float32) + depth0,
        name="test",
        resolution=100.0,
        solver="physical",
        geometry=shapely.box(171.9, -43.6, 172.1, -43.4),
        origin_lon=np.float32(172.0),
        origin_lat=np.float32(-43.5),
        azimuth=np.float32(0.0),
        grid_azimuth=np.float32(0.0),
        bottom_left_lon=np.float32(172.0),
        bottom_left_lat=np.float32(-43.5),
        crs="EPSG:2193",
    )


@pytest.fixture()
def unit_grid() -> Grid:
    """2×2×2 concrete Grid with all points inside the unit tetrahedron."""
    return make_grid()


@dataclass
class TerminalConfig(LayerConfig):
    type: Literal["_terminal"] = "_terminal"


class Terminal(Layer[TerminalConfig]):
    """A terminal layer that keeps the coordinates of the grid it receives.

    `nzcvm.layers.dummy.constant` builds its output from `np.ones`, so it hands
    back no coordinates at all, which `map_blocks` rejects for any grid that
    carries them. Building from `xarray.ones_like` keeps them.

    Passing no `config_cls` keeps this out of `Layer.registry`, the same way
    `nzcvm.layers.pipeline._SentinelLayer` does.
    """

    def __init__(self) -> None:
        super().__init__(TerminalConfig(), None, None)  # ty: ignore[invalid-argument-type]

    def __call__(
        self, grid: Grid, model_range: ModelRange = ModelRange.ALL
    ) -> Qualities:
        ones = xr.ones_like(grid.x)
        return QualitiesSchema.new(
            rho=ones * 2700.0,
            vp=ones * 6000.0,
            vs=ones * 3500.0,
            qp=ones * 200.0,
            qs=ones * 100.0,
            alpha=ones,
        )


# ---------------------------------------------------------------------------
# The synthetic dataset, as `just synthetic` builds it, at a lower resolution
# ---------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]


def _invoke(*args: str | Path) -> None:
    result = CliRunner().invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output


def build_synthetic_root(root: Path, crs: str | None = None) -> Path:
    """Build the synthetic root in *root*, as ``just synthetic`` does.

    Parameters
    ----------
    root :
        Directory to build it in.
    crs :
        Projected CRS to build every file in, passed to each tool's
        ``--crs``.  Without it, the tools use their default, NZTM2000.

    Returns
    -------
    Path
        ``examples/synthetic.toml`` over the root, with its grid in *crs*.
    """
    samples = ("--samples", "32")
    in_crs = () if crs is None else ("--crs", crs)
    _invoke("synthetic", "dem", root / "dem.h5", *samples)
    _invoke("surface", "convert", root / "dem.h5", root / "dem.zarr", *in_crs)
    _invoke("synthetic", "vs30", root / "vs30.h5", *samples)
    _invoke(
        "surface",
        "convert",
        root / "vs30.h5",
        root / "vs30.zarr",
        "--scalar-key",
        "vs30",
        "--no-flip",
        *in_crs,
    )
    _invoke("synthetic", "coastline", root / "coastline.wkb.gz", *in_crs)
    _invoke("synthetic", "tomography", root / "tomography.csv")
    _invoke(
        "tomography",
        "convert",
        root / "tomography.csv",
        root / "models" / "tomography.zarr",
        *in_crs,
    )
    _invoke("synthetic", "profile", root / "profile.fd_modfile")
    for basin in ("gully", "terrace"):
        _invoke("synthetic", "basin", basin, root, *samples)
        _invoke(
            "basin",
            "main",
            root / f"{basin}_outline.geojson",
            root / "dem.h5",
            root / "dem.h5",
            root / f"{basin}_basement.h5",
            "--topography",
            root / "dem.zarr",
            "--output",
            root / "models" / f"{basin}.zarr",
            "--priority",
            "1",
            "--model",
            root / "profile.fd_modfile",
            *in_crs,
        )

    text = (REPO / "examples" / "synthetic.toml").read_text()
    text = text.replace('"./synthetic/', f'"{root}/').replace(
        '"synthetic/', f'"{root}/'
    )
    if crs is not None:
        text = text.replace("crs = 'EPSG:2193'", f"crs = '{crs}'")
    path = root / "synthetic.toml"
    path.write_text(text)
    return path


@pytest.fixture(scope="session")
def synthetic_config(tmp_path_factory: pytest.TempPathFactory) -> VelocityModelConfig:
    """``examples/synthetic.toml`` over a freshly built synthetic root."""
    root = tmp_path_factory.mktemp("synthetic")
    return VelocityModelConfig.read_config(build_synthetic_root(root))


@pytest.fixture(scope="session")
def models_path(synthetic_config: VelocityModelConfig) -> Path:
    """The directory of the synthetic root's models."""
    query = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    )
    return Path(query.model_path)


@pytest.fixture(scope="session")
def model_tree(models_path: Path) -> ModelTree:
    """The synthetic root's models."""
    return ModelTree.load_models(sorted(models_path.glob("*.zarr")))


@pytest.fixture(scope="session")
def synthetic_velocity_model(synthetic_config: VelocityModelConfig) -> VelocityModel:
    return VelocityModel.from_config(synthetic_config)


# Where mashumaro caches discriminator value -> subclass for ``LayerConfig``.
_SUBTYPE_VARIANTS = "__mashumaro_subtype_variants__"


@pytest.fixture()
def isolated_layer_registry() -> Iterator[None]:
    """Snapshot and restore ``Layer.registry`` after the test.

    A layer defined in a test also leaves its config class in mashumaro's
    ``type`` -> class cache on ``LayerConfig``. The fixture restores that
    cache too. Otherwise a second run of the same test in one process (mutmut
    runs the suite twice) deserialises ``{"type": ...}`` to the first run's
    class.

    Yields
    ------
    None
        Yields control to caller.
    """
    from nzcvm.layers.core import Layer

    original = Layer.registry.copy()
    original_variants = dict(LayerConfig.__dict__.get(_SUBTYPE_VARIANTS, {}))
    yield
    Layer.registry.clear()
    Layer.registry.update(original)
    variants = LayerConfig.__dict__.get(_SUBTYPE_VARIANTS)
    if variants is not None:
        variants.clear()
        variants.update(original_variants)
    # The generated classes form reference cycles; collect them so a later
    # cache miss doesn't find them in LayerConfig.__subclasses__().
    gc.collect()


def get_model_directory() -> Path | None:
    model_path = os.getenv("MODEL_PATH")
    return Path(model_path) if model_path else None


@pytest.fixture
def model_directory() -> Path:
    directory = get_model_directory()
    if directory is None:
        pytest.skip("MODEL_PATH is not set")
    return directory


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "model_path" not in metafunc.fixturenames:
        return
    directory = get_model_directory()
    if directory is None:
        metafunc.parametrize(
            "model_path",
            [
                pytest.param(
                    None,
                    marks=[
                        pytest.mark.real_data,
                        pytest.mark.skip(reason="MODEL_PATH is not set"),
                    ],
                )
            ],
        )
        return
    paths = sorted(directory.glob("*.zarr"))
    if not paths:
        raise pytest.UsageError(
            f"MODEL_PATH={directory} contains no *.zarr models; the real-data "
            "suite would otherwise collect zero tests and report green."
        )
    metafunc.parametrize(
        "model_path",
        [pytest.param(p, marks=pytest.mark.real_data) for p in paths],
        ids=[p.stem for p in paths],
    )


def assert_columns_independent(
    layer: Layer, grid: Grid, model_range: ModelRange = ModelRange.ALL
) -> None:
    """Assert each column of *grid* gets from *layer* what it gets alone."""
    result = layer(grid, model_range)
    for i in range(grid.sizes[Coordinate.I]):
        column = {Coordinate.I: [i]}
        xr.testing.assert_equal(
            layer(grid.isel(column), model_range), result.isel(column)
        )


# ---------------------------------------------------------------------------
# Synthetic topography
# ---------------------------------------------------------------------------


def write_surface(path: Path, z) -> Path:
    """Write a surface over all of New Zealand with ``z = z(x, y)``, positive down."""
    n = 200
    xs = np.linspace(1_000_000.0, 3_000_000.0, n, dtype=np.float32)
    ys = np.linspace(4_700_000.0, 6_700_000.0, n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.broadcast_to(np.asarray(z(xx, yy), dtype=np.float32), xx.shape).copy()
    surface_mesh("surface", zz, xs, ys).to_zarr(path, mode="w")
    return path


@pytest.fixture(scope="module")
def bumpy_surface(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Peaks up to 2500 m above sea level and seafloor down to 1500 m."""
    return write_surface(
        tmp_path_factory.mktemp("surfaces") / "bumpy.zarr",
        lambda x, y: -500 + 2000 * np.sin(x / 3e3) * np.cos(y / 5e3),
    )
