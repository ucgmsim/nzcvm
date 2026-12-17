"""Tests for the von Karman perturbation layer and its Fourier modes."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy as sp
import xarray as xr
from mashumaro.exceptions import InvalidFieldValue
from pyproj import CRS

from nzcvm.components import Component
from nzcvm.config.grids.borehole import BoreholeGridConfig, Site
from nzcvm.config.grids.core import GridConfig
from nzcvm.config.grids.model import Model, Projection
from nzcvm.config.grids.regular import RegularGridConfig
from nzcvm.config.grids.sw4 import MeshRefinement, SW4GridConfig
from nzcvm.config.grids.terrain import LinearDecay, SquashedDecay
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.von_karman import Section, VonKarmanConfig
from nzcvm.config.metadata import ModelMetadata
from nzcvm.grids.builder import build_grids_from_config
from nzcvm.grids.grid import Grid
from nzcvm.grids.points import points_grid
from nzcvm.layers.pipeline import execute_model_pipeline
from nzcvm.layers.von_karman import FourierModes, Knot, VonKarmanLayer, knots
from nzcvm.models.mesh import Vertical, surface_mesh
from nzcvm.models.surface import Surface
from nzcvm.query import ModelRange
from nzcvm.velocity_model import VelocityModel
from tests.conftest import Terminal, make_grid

ISOTROPIC = (1000.0, 1000.0, 1000.0)


def _von_karman(lag: np.ndarray, hurst: float) -> np.ndarray:
    """``2^(1-H) / Gamma(H) * r^H * K_H(r)``, with its limit 1 at ``r = 0``."""
    correlation = np.ones_like(lag)
    away = lag > 0
    r = lag[away]
    correlation[away] = (
        2.0 ** (1.0 - hurst)
        / sp.special.gamma(hurst)
        * r**hurst
        * sp.special.kv(hurst, r)
    )
    return correlation


def _config(**overrides: Any) -> VonKarmanConfig:
    kwargs: dict[str, Any] = {
        "seed": 7,
        "std": 0.05,
        "correlation_length": 1000.0,
        "hurst": 0.3,
        "modes": 256,
    } | overrides
    return VonKarmanConfig(**kwargs)


def _scattered_grid(shape=(6, 5, 4), seed: int = 0) -> Grid:
    """A grid with points scattered over 20 km at NZTM-sized coordinates.

    Its depths are its elevations, so they span the same 20 km.
    """
    rng = np.random.default_rng(seed)
    grid = make_grid(*shape)
    for name, offset in (("x", 1.57e6), ("y", 5.18e6), ("z", 0.0)):
        values = (offset + rng.uniform(0.0, 2e4, shape)).astype(np.float32)
        grid[name] = (("i", "j", "k"), values)
    grid["depth"] = grid.z.copy()
    return grid


#: The depth sections of Graves & Pitarka (2016), Table 2.
GRAVES_PITARKA = [
    Section(depth=2000.0),
    Section(depth=2001.0, std=0.05),
    Section(depth=10000.0),
    Section(
        depth=10001.0,
        std=0.02,
        correlation_length=10000.0,
        vertical_correlation_length=2000.0,
    ),
    Section(depth=16000.0),
    Section(depth=16001.0, std=0.01),
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_parses_from_toml_table() -> None:
    config = LayerConfig.from_dict(
        {
            "type": "von_karman",
            "seed": 3,
            "std": 0.1,
            "correlation_length": 5000.0,
            "vertical_correlation_length": 1000.0,
            "hurst": 0.2,
            "components": ["vs"],
            "vertical": "depth",
        }
    )
    assert isinstance(config, VonKarmanConfig)
    assert config.components == [Component.VS]
    assert config.vertical is Vertical.DEPTH
    assert config.min_wavelength is None


def test_sections_parse_from_toml_table() -> None:
    config = LayerConfig.from_dict(
        {
            "type": "von_karman",
            "seed": 3,
            "std": 0.1,
            "correlation_length": 5000.0,
            "hurst": 0.2,
            "sections": [
                {"depth": 2000.0, "std": 0.05},
                {"depth": 10000.0, "correlation_length": 10000.0},
            ],
        }
    )
    assert isinstance(config, VonKarmanConfig)
    assert config.sections == [
        Section(depth=2000.0, std=0.05),
        Section(depth=10000.0, correlation_length=10000.0),
    ]


def test_unset_section_values_carry_on_from_above() -> None:
    """The surface's vertical length defaults to its horizontal one; a
    section's carries on from the knot above, whatever it sets horizontally."""
    config = _config(
        std=0.1,
        correlation_length=5000.0,
        sections=[
            Section(depth=1000.0, std=0.05),
            Section(depth=2000.0, correlation_length=8000.0),
            Section(depth=3000.0, vertical_correlation_length=1000.0),
        ],
    )
    assert knots(config) == [
        Knot(0.0, 0.1, (5000.0, 5000.0, 5000.0)),
        Knot(1000.0, 0.05, (5000.0, 5000.0, 5000.0)),
        Knot(2000.0, 0.05, (8000.0, 8000.0, 5000.0)),
        Knot(3000.0, 0.05, (8000.0, 8000.0, 1000.0)),
    ]


@pytest.mark.parametrize(
    "sections",
    [
        [Section(depth=2000.0), Section(depth=1000.0)],
        [Section(depth=1000.0), Section(depth=1000.0)],
    ],
    ids=["decreasing", "repeated"],
)
def test_config_rejects_unordered_sections(sections: list[Section]) -> None:
    with pytest.raises(InvalidFieldValue, match="increase strictly"):
        _config(sections=sections)


@pytest.mark.parametrize(
    "overrides",
    [
        {"depth": 0.0},
        {"depth": -100.0},
        {"std": 0.0},
        {"correlation_length": -1.0},
        {"vertical_correlation_length": 0.0},
    ],
)
def test_section_rejects_invalid_values(overrides: dict) -> None:
    with pytest.raises(InvalidFieldValue):
        Section(**({"depth": 1000.0} | overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"hurst": 0.0},
        {"hurst": 1.5},
        {"std": -0.1},
        {"correlation_length": 0.0},
        {"vertical_correlation_length": -1.0},
        {"min_wavelength": 0.0},
        {"modes": 0},
        {"seed": -1},
        {"components": []},
    ],
)
def test_config_rejects_invalid_values(overrides: dict) -> None:
    with pytest.raises(InvalidFieldValue):
        _config(**overrides)


# ---------------------------------------------------------------------------
# Fourier modes
# ---------------------------------------------------------------------------


def test_cutoff_drops_short_modes_and_keeps_the_rest() -> None:
    """A cutoff low-passes the same field: the modes it keeps don't move."""
    full = FourierModes.von_karman(np.random.default_rng(2), 512, ISOTROPIC, 0.3)
    cut = FourierModes.von_karman(
        np.random.default_rng(2), 512, ISOTROPIC, 0.3, min_wavelength=500.0
    )
    kept = np.linalg.norm(full.wavenumbers, axis=1) <= 2.0 * np.pi / 500.0
    np.testing.assert_array_equal(cut.wavenumbers, full.wavenumbers[kept])
    np.testing.assert_array_equal(cut.phases, full.phases[kept])
    np.testing.assert_array_equal(cut.amplitudes, full.amplitudes[kept])
    assert cut.drawn == full.drawn
    assert 0 < len(cut.phases) < cut.drawn


def test_vertical_correlation_length_scales_the_vertical_wavenumbers() -> None:
    isotropic = FourierModes.von_karman(np.random.default_rng(3), 64, ISOTROPIC, 0.5)
    layered = FourierModes.von_karman(
        np.random.default_rng(3), 64, (1000.0, 1000.0, 250.0), 0.5
    )
    assert layered.wavenumbers[:, :2] == pytest.approx(isotropic.wavenumbers[:, :2])
    assert layered.wavenumbers[:, 2] == pytest.approx(4.0 * isotropic.wavenumbers[:, 2])


@pytest.mark.parametrize("hurst", [0.3, 0.75])
def test_covariance_matches_von_karman(hurst: float) -> None:
    """Over realisations, ``E[f(x) f(x + r)]`` is the von Karman correlation.

    Averaging 1000 points over 100 seeds gives an error well under 0.03.
    """
    lags = np.array([0.0, 250.0, 500.0, 1000.0, 2000.0])
    points = np.random.default_rng(0).uniform(0.0, 1e5, (1000, 3))
    total = np.zeros_like(lags)
    seeds = 100
    for seed in range(seeds):
        modes = FourierModes.von_karman(
            np.random.default_rng(seed), 512, ISOTROPIC, hurst
        )
        here = modes(*points.T)[:, 0]
        for i, lag in enumerate(lags):
            there = modes(points[:, 0] + lag, *points[:, 1:].T)[:, 0]
            total[i] += np.mean(here * there)
    assert total / seeds == pytest.approx(_von_karman(lags / 1000.0, hurst), abs=0.03)


def test_one_realisation_has_unit_variance() -> None:
    modes = FourierModes.von_karman(np.random.default_rng(4), 1024, ISOTROPIC, 0.5)
    points = np.random.default_rng(5).uniform(1.5e6, 1.6e6, (200_000, 3))
    field = modes(*points.T)
    assert field.shape == (len(points), 1)
    assert field.dtype == np.float32
    assert abs(field.mean()) < 0.05
    assert field.std() == pytest.approx(1.0, abs=0.05)


def test_field_is_continuous() -> None:
    """Moving a point 1 cm moves the unit-variance field by under 0.01."""
    modes = FourierModes.von_karman(
        np.random.default_rng(8), 1024, ISOTROPIC, 0.3, min_wavelength=50.0
    )
    points = np.random.default_rng(9).uniform(1.5e6, 1.6e6, (1000, 3))
    step = modes(points[:, 0] + 0.01, *points[:, 1:].T) - modes(*points.T)
    assert np.abs(step).max() < 0.01


def test_section_amplitudes_reweight_the_same_modes() -> None:
    """Each section is a column of amplitudes with mean square one over
    every mode drawn.  The surface's column is exactly one."""
    modes = FourierModes.von_karman(
        np.random.default_rng(2),
        512,
        ISOTROPIC,
        0.3,
        min_wavelength=500.0,
        sections=[(2000.0, 2000.0, 400.0)],
    )
    full = FourierModes.von_karman(
        np.random.default_rng(2),
        512,
        ISOTROPIC,
        0.3,
        sections=[(2000.0, 2000.0, 400.0)],
    )
    assert modes.amplitudes.shape == (len(modes.phases), 2)
    assert np.all(modes.amplitudes[:, 0] == 1.0)
    # The cutoff drops modes after the normalisation, not before.
    assert np.mean(full.amplitudes**2, axis=0) == pytest.approx(1.0, abs=0.02)
    np.testing.assert_array_equal(modes.gram, modes.gram.T)
    assert np.diag(modes.gram) == pytest.approx(
        np.sum(modes.amplitudes**2, axis=0) / 512
    )


def test_unit_amplitudes_take_the_plain_sum_bitwise() -> None:
    """A second column of ones goes through the weighted kernel and gives
    the plain sum's values bit for bit."""
    modes = FourierModes.von_karman(np.random.default_rng(4), 256, ISOTROPIC, 0.5)
    doubled = FourierModes(
        modes.wavenumbers,
        modes.phases,
        np.ones((len(modes.phases), 2)),
        modes.drawn,
    )
    points = np.random.default_rng(5).uniform(1.5e6, 1.6e6, (2000, 3))
    plain = modes(*points.T)
    np.testing.assert_array_equal(doubled(*points.T), np.repeat(plain, 2, axis=1))


@pytest.mark.parametrize(
    ("section", "axis", "length"),
    [
        ((2000.0, 2000.0, 500.0), 0, 2000.0),
        ((2000.0, 2000.0, 500.0), 2, 500.0),
        ((500.0, 500.0, 2000.0), 2, 2000.0),
    ],
    ids=["longer-horizontal", "shorter-vertical", "longer-vertical"],
)
def test_section_covariance_matches_its_own_von_karman(
    section: tuple[float, float, float], axis: int, length: float
) -> None:
    """Over realisations, a section's field has the von Karman correlation of
    its own lengths, though the modes were drawn for the surface's."""
    hurst = 0.5
    lags = np.array([0.0, 0.25, 0.5, 1.0, 2.0]) * length
    points = np.random.default_rng(0).uniform(0.0, 1e5, (1000, 3))
    total = np.zeros_like(lags)
    seeds = 100
    for seed in range(seeds):
        modes = FourierModes.von_karman(
            np.random.default_rng(seed), 512, ISOTROPIC, hurst, sections=[section]
        )
        here = modes(*points.T)[:, 1]
        for i, lag in enumerate(lags):
            moved = points.copy()
            moved[:, axis] += lag
            total[i] += np.mean(here * modes(*moved.T)[:, 1])
    assert total / seeds == pytest.approx(_von_karman(lags / length, hurst), abs=0.04)


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------


def test_layer_scales_the_listed_components_by_one_field() -> None:
    config = _config(components=[Component.VP, Component.VS])
    grid = _scattered_grid()
    background = Terminal()(grid)
    layer = VonKarmanLayer(config, grid.geometry, Terminal())
    qualities = layer(grid)

    field = layer.field(grid.x.to_numpy(), grid.y.to_numpy(), grid.z.to_numpy())[..., 0]
    for perturbed in (Component.VP, Component.VS):
        factor = (qualities[perturbed] / background[perturbed]).to_numpy()
        assert factor == pytest.approx(1.0 + config.std * field, rel=1e-6)
    assert np.abs(field).max() > 0.1
    for unchanged in (Component.RHO, Component.QP, Component.QS, Component.ALPHA):
        xr.testing.assert_identical(qualities[unchanged], background[unchanged])
    assert qualities.vs.dtype == np.float32


@pytest.mark.parametrize(
    ("vertical", "used", "ignored"),
    [(Vertical.ELEVATION, "z", "depth"), (Vertical.DEPTH, "depth", "z")],
)
def test_layer_varies_with_the_configured_vertical_coordinate(
    vertical: Vertical, used: str, ignored: str
) -> None:
    grid = _scattered_grid()
    grid["depth"] = grid.z + np.float32(300.0)
    layer = VonKarmanLayer(_config(vertical=vertical), grid.geometry, Terminal())
    vs = layer(grid).vs

    shifted = grid.copy()
    shifted[ignored] = grid[ignored] + np.float32(500.0)
    xr.testing.assert_identical(layer(shifted).vs, vs)
    shifted[used] = grid[used] + np.float32(500.0)
    assert not np.allclose(layer(shifted).vs, vs)


@pytest.mark.parametrize("model_range", list(ModelRange))
def test_layer_applies_the_same_field_in_every_model_range(
    model_range: ModelRange,
) -> None:
    grid = _scattered_grid()
    layer = VonKarmanLayer(_config(), grid.geometry, Terminal())
    xr.testing.assert_identical(layer(grid, model_range=model_range).vs, layer(grid).vs)


@pytest.mark.parametrize("sections", [[], GRAVES_PITARKA], ids=["stationary", "gp16"])
def test_chunked_pipeline_matches_one_chunk(sections: list[Section]) -> None:
    """Every chunk evaluates the same field, so the chunking can't show."""
    grid = _scattered_grid(shape=(8, 6, 5))
    layer = VonKarmanLayer(_config(sections=sections), grid.geometry, Terminal())

    def run(chunks: dict[str, int]) -> np.ndarray:
        model = VelocityModel(grids={"g": grid.chunk(chunks)}, metadata=ModelMetadata())
        return execute_model_pipeline(model, layer).qualities["g"].vs.values

    np.testing.assert_array_equal(
        run({"i": 3, "j": 4, "k": 2}), run({"i": 8, "j": 6, "k": 5})
    )


# ---------------------------------------------------------------------------
# Depth sections
# ---------------------------------------------------------------------------


def _master_grid() -> Grid:
    """The scattered points the pinned values below were computed on."""
    grid = make_grid(2, 2, 2)
    rng = np.random.default_rng(0)
    for name, offset in (("x", 1.57e6), ("y", 5.18e6), ("z", 0.0)):
        values = (offset + rng.uniform(0.0, 2e4, (2, 2, 2))).astype(np.float32)
        grid[name] = (("i", "j", "k"), values)
    grid["depth"] = grid.z + np.float32(300.0)
    return grid


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {},
            [
                1.1283729076385498,
                1.0288232564926147,
                1.0074430704116821,
                0.9411284923553467,
                1.0205609798431396,
                0.9726914763450623,
                0.9651133418083191,
                0.9843356609344482,
            ],
        ),
        (
            {
                "min_wavelength": 500.0,
                "vertical": Vertical.DEPTH,
                "vertical_correlation_length": 250.0,
            },
            [
                1.0615131855010986,
                1.0521495342254639,
                1.0463520288467407,
                1.0210604667663574,
                1.0941166877746582,
                1.0719574689865112,
                0.9756876826286316,
                0.9793751835823059,
            ],
        ),
    ],
    ids=["elevation", "depth-cutoff"],
)
def test_no_sections_keeps_the_stationary_field_bitwise(
    overrides: dict, expected: list[float]
) -> None:
    """Factors computed before the depth sections existed, pinned bit for bit."""
    grid = _master_grid()
    layer = VonKarmanLayer(_config(**overrides), grid.geometry, Terminal())
    factor = layer(grid).vs / Terminal()(grid).vs
    np.testing.assert_array_equal(
        factor.values.ravel(), np.array(expected, dtype=np.float32)
    )


def test_sections_that_keep_the_lengths_add_no_field() -> None:
    layer = VonKarmanLayer(
        _config(sections=GRAVES_PITARKA), _scattered_grid().geometry, Terminal()
    )
    assert layer.field.amplitudes.shape[1] == 2
    np.testing.assert_array_equal(layer.columns, [0, 0, 0, 0, 1, 1, 1])


def test_a_std_only_section_tapers_the_stationary_field() -> None:
    """Without new lengths, the field doesn't change and its std blends
    linearly from the surface's to the section's, then holds."""
    config = _config(std=0.1, sections=[Section(depth=1000.0, std=0.02)])
    grid = _scattered_grid()
    stationary = VonKarmanLayer(_config(std=1.0), grid.geometry, Terminal())
    tapered = VonKarmanLayer(config, grid.geometry, Terminal())

    x, y, z = (np.full(5, v, dtype=np.float32) for v in (1.58e6, 5.19e6, 500.0))
    depth = np.array([-50.0, 0.0, 250.0, 1000.0, 5000.0], dtype=np.float32)
    field = stationary.perturbation(x, y, z, depth)
    sigma = np.array([0.1, 0.1, 0.08, 0.02, 0.02], dtype=np.float32)
    assert tapered.perturbation(x, y, z, depth) == pytest.approx(
        sigma * field, rel=1e-6
    )


def _variances(
    config: VonKarmanConfig, depths: np.ndarray, seeds: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """The perturbation's variance at each depth over seeds, and the
    variance the knots predict there, ``sigma(d)^2`` times the blend of the
    knots' kept variances, averaged over the same seeds."""
    points = np.random.default_rng(1).uniform(0.0, 1e5, (2000, 3))
    geometry = _scattered_grid().geometry
    measured = np.zeros(len(depths))
    predicted = np.zeros(len(depths))
    for seed in range(seeds):
        layer = VonKarmanLayer(
            dataclasses.replace(config, seed=seed), geometry, Terminal()
        )
        kept = np.diag(layer.field.gram)[layer.columns]
        for i, depth in enumerate(depths):
            perturbation = layer.perturbation(
                *points.T, np.full(len(points), depth, dtype=np.float32)
            )
            measured[i] += np.mean(perturbation.astype(np.float64) ** 2)
            sigma = np.interp(depth, layer.depths, layer.stds)
            predicted[i] += sigma**2 * np.interp(depth, layer.depths, kept)
    return measured / seeds, predicted / seeds


@pytest.mark.parametrize("min_wavelength", [None, 2000.0])
def test_variance_at_each_knot_is_its_std_squared(
    min_wavelength: float | None,
) -> None:
    """At a knot the variance is that knot's ``std^2``, times the fraction
    the cutoff keeps; between knots the std and the kept fraction blend
    linearly."""
    config = _config(
        std=0.1,
        correlation_length=1000.0,
        vertical_correlation_length=500.0,
        hurst=0.5,
        min_wavelength=min_wavelength,
        sections=[
            Section(depth=1000.0, std=0.05),
            Section(
                depth=3000.0,
                std=0.02,
                correlation_length=4000.0,
                vertical_correlation_length=2000.0,
            ),
        ],
    )
    depths = np.array([0.0, 1000.0, 2000.0, 3000.0, 6000.0])
    measured, predicted = _variances(config, depths)
    assert measured == pytest.approx(predicted, rel=0.1)
    if min_wavelength is None:
        assert predicted == pytest.approx(
            [0.1**2, 0.05**2, 0.035**2, 0.02**2, 0.02**2], rel=0.05
        )
    else:
        # Longer lengths put more of the variance above the cutoff.
        kept = predicted / np.array([0.1, 0.05, 0.035, 0.02, 0.02]) ** 2
        assert kept[0] < kept[3] < 1.0


def test_deep_knot_has_its_own_covariance() -> None:
    """At a knot below the surface the perturbation has the von Karman
    covariance of that knot's lengths, horizontally and vertically."""
    hurst = 0.5
    horizontal, vertical = 4000.0, 1000.0
    config = _config(
        std=0.1,
        correlation_length=1000.0,
        vertical_correlation_length=500.0,
        hurst=hurst,
        modes=512,
        sections=[
            Section(
                depth=3000.0,
                std=0.02,
                correlation_length=horizontal,
                vertical_correlation_length=vertical,
            )
        ],
    )
    points = np.random.default_rng(0).uniform(0.0, 1e5, (1000, 3))
    depth = np.full(len(points), 3000.0, dtype=np.float32)
    lags = np.array([0.0, 0.25, 0.5, 1.0, 2.0])
    total = np.zeros((2, len(lags)))
    seeds = 100
    for seed in range(seeds):
        layer = VonKarmanLayer(
            dataclasses.replace(config, seed=seed),
            _scattered_grid().geometry,
            Terminal(),
        )
        # The phases vary with the elevation, so moving z along a level
        # probes the vertical covariance at one depth.
        here = layer.perturbation(*points.T, depth)
        for row, (axis, length) in enumerate(((0, horizontal), (2, vertical))):
            for i, lag in enumerate(lags):
                moved = points.copy()
                moved[:, axis] += lag * length
                total[row, i] += np.mean(here * layer.perturbation(*moved.T, depth))
    expected = _von_karman(lags, hurst)
    assert total[0] / seeds / 0.02**2 == pytest.approx(expected, abs=0.04)
    assert total[1] / seeds / 0.02**2 == pytest.approx(expected, abs=0.04)


# ---------------------------------------------------------------------------
# Boreholes through a grid
# ---------------------------------------------------------------------------

_MODEL = Model(
    origin_lon=172.0, origin_lat=-41.0, azimuth=30.0, crs=CRS.from_epsg(2193)
)


@pytest.fixture(scope="module")
def bumpy_surface(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Peaks up to 2500 m above sea level and seafloor down to 1500 m."""
    xs = np.linspace(1_000_000.0, 3_000_000.0, 200, dtype=np.float32)
    ys = np.linspace(4_700_000.0, 6_700_000.0, 200, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = (-500 + 2000 * np.sin(xx / 3e3) * np.cos(yy / 5e3)).astype(np.float32)
    path = tmp_path_factory.mktemp("surfaces") / "bumpy.zarr"
    surface_mesh("surface", zz, xs, ys).to_zarr(path, mode="w")
    return path


def _volume(kind: str, surface: Path) -> GridConfig:
    if kind == "regular":
        return RegularGridConfig(
            surface=surface,
            extent_x=4000.0,
            extent_y=3000.0,
            thickness=3000.0,
            resolution_x=100.0,
            resolution_y=100.0,
            resolution_z=100.0,
            orientation=_MODEL,
        )
    return SW4GridConfig(
        surface=surface,
        extent_x=4000.0,
        extent_y=3000.0,
        orientation=_MODEL,
        refinements={"a": MeshRefinement(resolution=100.0, bottom=3000.0)},
        decay=LinearDecay() if kind == "sw4-linear" else SquashedDecay(),
    )


def _perturbation(layer: VonKarmanLayer, grid: Grid) -> np.ndarray:
    return (layer(grid).vs / Terminal()(grid).vs).values


@pytest.mark.parametrize("vertical", list(Vertical))
@pytest.mark.parametrize("kind", ["regular", "sw4-squashed"])
def test_borehole_matches_the_grid_it_passes_through_bitwise(
    bumpy_surface: Path, kind: str, vertical: Vertical
) -> None:
    """A borehole through a node of a grid whose levels follow the topography
    gets that column's x, y, z and depth exactly, and so the same factors."""
    grid = next(iter(build_grids_from_config(_volume(kind, bumpy_surface)).values()))
    column = grid.compute().isel(i=[7], j=[11])
    lon, lat = _MODEL.to_wgs84.transform(column.x.item(0), column.y.item(0))
    borehole = build_grids_from_config(
        BoreholeGridConfig(
            surface=bumpy_surface,
            sites=[Site(longitude=lon, latitude=lat)],
            depth=3000.0,
            resolution_z=100.0,
            projection=Projection(crs=_MODEL.crs),
        )
    )["boreholes"].compute()
    levels = min(column.sizes["k"], borehole.sizes["k"])
    column, borehole = column.isel(k=slice(levels)), borehole.isel(k=slice(levels))
    for name in ("x", "y", "z", "depth"):
        np.testing.assert_array_equal(borehole[name].values, column[name].values)

    config = _config(
        std=0.1,
        correlation_length=5000.0,
        vertical_correlation_length=1000.0,
        vertical=vertical,
        sections=[
            Section(depth=1000.0, std=0.05),
            Section(depth=2000.0, correlation_length=10000.0),
        ],
    )
    layer = VonKarmanLayer(config, grid.geometry, Terminal())
    np.testing.assert_array_equal(
        _perturbation(layer, borehole), _perturbation(layer, column)
    )


@pytest.mark.parametrize("kind", ["sw4-squashed", "sw4-linear"])
def test_points_at_terrain_nodes_agree_to_a_rounding(
    bumpy_surface: Path, kind: str
) -> None:
    """Points placed at a terrain grid's nodes get its x, y and z exactly,
    but their depth is ``z - S`` where the grid's is ``A + (B S - S)``: the
    two round differently, by an ulp or two of the depth.  With the phases
    in elevation the depth only places the point between knots, and the
    factors differ by at most an ulp.  (With ``vertical = "depth"`` the
    ulp moves the phases too, sections or not.)"""
    grid = next(
        iter(build_grids_from_config(_volume(kind, bumpy_surface)).values())
    ).compute()
    points = points_grid(
        grid.x.values,
        grid.y.values,
        grid.z.values,
        Surface.load(bumpy_surface),
        Projection(crs=_MODEL.crs),
    )
    depth = points.depth.values.reshape(grid.depth.shape)
    np.testing.assert_array_equal(points.z.values.reshape(grid.z.shape), grid.z.values)
    assert np.any(depth != grid.depth.values)
    assert np.abs(depth - grid.depth.values) == pytest.approx(0.0, abs=5e-4)

    layer = VonKarmanLayer(_config(sections=GRAVES_PITARKA), grid.geometry, Terminal())
    np.testing.assert_allclose(
        _perturbation(layer, points).reshape(grid.depth.shape),
        _perturbation(layer, grid),
        rtol=1e-6,
    )
