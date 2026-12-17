"""Tests for the von Karman perturbation layer and its Fourier modes."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy as sp
import xarray as xr
from mashumaro.exceptions import InvalidFieldValue

from nzcvm.components import Component
from nzcvm.config.grids.borehole import BoreholeGridConfig, Site
from nzcvm.config.grids.core import GridConfig
from nzcvm.config.grids.model import Projection
from nzcvm.config.grids.regular import RegularGridConfig
from nzcvm.config.grids.sw4 import MeshRefinement
from nzcvm.config.grids.terrain import LinearDecay, SquashedDecay
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.von_karman import Knot, Section, VonKarmanConfig
from nzcvm.config.metadata import ModelMetadata
from nzcvm.grids.builder import build_grids_from_config
from nzcvm.grids.grid import Grid
from nzcvm.grids.points import points_grid
from nzcvm.layers.pipeline import execute_model_pipeline
from nzcvm.layers.von_karman import FourierModes, VonKarmanLayer
from nzcvm.models.mesh import Vertical
from nzcvm.models.surface import Surface
from nzcvm.query import ModelRange
from nzcvm.velocity_model import VelocityModel
from tests.conftest import Terminal, make_grid
from tests.test_terrain import _MODEL, _sw4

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


def _covariances[T](
    realisations: Iterable[T],
    evaluate: Callable[[T, np.ndarray], np.ndarray],
    points: np.ndarray,
    shifts: np.ndarray,
) -> np.ndarray:
    """``E[f(x) f(x + s)]`` for each of the ``(S, 3)`` *shifts*, averaged over
    *points* and *realisations*, column by column if ``f`` has several.

    ``evaluate(realisation, points)`` gives ``f`` at ``(P, 3)`` points.
    """

    def covariances(realisation: T) -> np.ndarray:
        here = evaluate(realisation, points)
        return np.array(
            [
                np.mean(here * evaluate(realisation, points + shift), axis=0)
                if shift.any()
                else np.mean(here * here, axis=0)
                for shift in shifts
            ]
        )

    return np.mean([covariances(realisation) for realisation in realisations], axis=0)


def _along(axis: int, lags: np.ndarray) -> np.ndarray:
    """``(S, 3)`` shifts of *lags* along *axis*."""
    shifts = np.zeros((len(lags), 3))
    shifts[:, axis] = lags
    return shifts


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


@pytest.mark.parametrize(
    ("vertical", "sections", "expected"),
    [
        (
            None,
            [Section(depth=1000.0, std=0.05)],
            [(5000.0, 5000.0, 5000.0)],
        ),
        (
            None,
            [Section(depth=1000.0, correlation_length=10000.0)],
            [(10000.0, 10000.0, 10000.0)],
        ),
        (
            None,
            [
                Section(depth=1000.0, vertical_correlation_length=1000.0),
                Section(depth=2000.0, correlation_length=8000.0),
            ],
            [(5000.0, 5000.0, 1000.0), (8000.0, 8000.0, 1000.0)],
        ),
        (
            1000.0,
            [Section(depth=1000.0, correlation_length=10000.0)],
            [(10000.0, 10000.0, 1000.0)],
        ),
    ],
    ids=[
        "std-only",
        "isotropic-stays-isotropic",
        "set-vertical-carries-on",
        "surface-vertical-carries-on",
    ],
)
def test_unset_section_values_carry_on_from_above(
    vertical: float | None,
    sections: list[Section],
    expected: list[tuple[float, float, float]],
) -> None:
    """Unset values carry on from the knot above, except the vertical length,
    which follows the horizontal one until some knot sets it."""
    config = _config(
        std=0.1,
        correlation_length=5000.0,
        vertical_correlation_length=vertical,
        sections=sections,
    )
    knots = config.knots()
    surface = (5000.0, 5000.0, vertical or 5000.0)
    assert knots[0] == Knot(0.0, 0.1, surface)
    assert [knot.correlation_lengths for knot in knots[1:]] == expected
    assert knots[1].std == (sections[0].std or 0.1)


@pytest.mark.parametrize(
    "sections",
    [
        [Section(depth=2000.0), Section(depth=1000.0)],
        [Section(depth=1000.0), Section(depth=1000.0)],
        [Section(elevation=2000.0), Section(elevation=1000.0)],
    ],
    ids=["decreasing", "repeated", "decreasing-elevation"],
)
def test_config_rejects_unordered_sections(sections: list[Section]) -> None:
    with pytest.raises(InvalidFieldValue, match="increase strictly"):
        _config(sections=sections)


def test_config_rejects_sections_in_both_depth_and_elevation() -> None:
    with pytest.raises(InvalidFieldValue, match="all set depth or all set elevation"):
        _config(sections=[Section(depth=1000.0), Section(elevation=2000.0)])


@pytest.mark.parametrize("levels", [{}, {"depth": 1000.0, "elevation": 1000.0}])
def test_section_takes_exactly_one_of_depth_and_elevation(levels: dict) -> None:
    with pytest.raises(InvalidFieldValue, match="exactly one"):
        Section(**levels)


def test_section_rejects_an_elevation_above_sea_level() -> None:
    with pytest.raises(InvalidFieldValue):
        Section(elevation=-100.0)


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
        {"max_depth": 0.0},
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
    modes = (
        FourierModes.von_karman(np.random.default_rng(seed), 512, ISOTROPIC, hurst)
        for seed in range(100)
    )
    covariance = _covariances(
        modes, lambda m, p: m(*p.T)[:, 0], points, _along(0, lags)
    )
    assert covariance == pytest.approx(_von_karman(lags / 1000.0, hurst), abs=0.03)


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
    with pytest.raises(ValueError, match="all ones"):
        dataclasses.replace(modes, amplitudes=modes.amplitudes[:, ::-1])


def test_section_covariance_matches_its_own_von_karman() -> None:
    """Over realisations, a section's field has the von Karman correlation of
    its own lengths, though the modes were drawn for the surface's."""
    hurst = 0.5
    lags = np.array([0.0, 0.25, 0.5, 1.0, 2.0])
    points = np.random.default_rng(0).uniform(0.0, 1e5, (1000, 3))
    sections = [(2000.0, 2000.0, 500.0), (500.0, 500.0, 2000.0)]
    # (column, axis, length): longer horizontally, shorter and longer
    # vertically than the surface's 1000 m.
    cases = [(1, 0, 2000.0), (1, 2, 500.0), (2, 2, 2000.0)]
    modes = (
        FourierModes.von_karman(
            np.random.default_rng(seed), 512, ISOTROPIC, hurst, sections=sections
        )
        for seed in range(100)
    )
    shifts = np.concatenate([_along(axis, lags * length) for _, axis, length in cases])
    covariance = _covariances(modes, lambda m, p: m(*p.T), points, shifts)
    covariance = covariance.reshape(len(cases), len(lags), -1)
    for case, (column, _, _) in enumerate(cases):
        assert covariance[case, :, column] == pytest.approx(
            _von_karman(lags, hurst), abs=0.04
        )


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
    grid = _scattered_grid(shape=(2, 2, 2))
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
    """Factors computed on master at b2a03c0, before the depth sections,
    pinned bit for bit."""
    grid = _master_grid()
    layer = VonKarmanLayer(_config(**overrides), grid.geometry, Terminal())
    factor = layer(grid).vs / Terminal()(grid).vs
    np.testing.assert_array_equal(
        factor.to_numpy().ravel(), np.array(expected, dtype=np.float32)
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


@pytest.mark.parametrize("vertical", list(Vertical))
def test_elevation_sections_follow_z_and_not_depth(vertical: Vertical) -> None:
    """Elevation sections give the factors depth sections would if the depth
    were the elevation, whichever coordinate the field varies with."""
    grid = _scattered_grid()
    grid["depth"] = grid.z + np.float32(3000.0)
    elevation = [
        dataclasses.replace(section, depth=None, elevation=section.depth)
        for section in GRAVES_PITARKA
    ]
    config = _config(std=0.1, vertical=vertical, sections=elevation)
    layer = VonKarmanLayer(config, grid.geometry, Terminal())
    by_depth = VonKarmanLayer(
        dataclasses.replace(config, sections=GRAVES_PITARKA), grid.geometry, Terminal()
    )
    x, y, z, depth = (grid[name].to_numpy() for name in ("x", "y", "z", "depth"))
    phase = z if vertical is Vertical.ELEVATION else depth
    expected = 1.0 + by_depth.perturbation(x, y, phase, z)
    assert _perturbation(layer, grid) == pytest.approx(expected, rel=1e-6)
    assert not np.allclose(_perturbation(by_depth, grid), expected, rtol=1e-4)


# ---------------------------------------------------------------------------
# Maximum depth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sections", [[], GRAVES_PITARKA], ids=["stationary", "gp16"])
def test_max_depth_perturbs_only_the_points_above_it(sections: list[Section]) -> None:
    """Above it the factors don't change by a bit; at and below it the
    values don't."""
    grid = _scattered_grid()
    max_depth = float(np.median(grid.depth))
    grid["depth"][0, 0, 0] = max_depth
    config = _config(sections=sections)
    everywhere = VonKarmanLayer(config, grid.geometry, Terminal())(grid)
    limited = VonKarmanLayer(
        dataclasses.replace(config, max_depth=max_depth), grid.geometry, Terminal()
    )(grid)
    above = grid.depth < max_depth
    assert 0 < above.sum() < above.size
    background = Terminal()(grid)
    for component in config.components:
        xr.testing.assert_identical(
            limited[component],
            everywhere[component].where(above, background[component]),
        )


def test_a_chunk_below_max_depth_skips_the_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = _scattered_grid()
    grid["depth"] = grid.depth + np.float32(1000.0)
    layer = VonKarmanLayer(_config(max_depth=1000.0), grid.geometry, Terminal())

    def fail(*_args: object) -> None:
        raise AssertionError("evaluated the field below max_depth")

    monkeypatch.setattr(layer, "perturbation", fail)
    xr.testing.assert_identical(layer(grid), Terminal()(grid))


def _variances(
    config: VonKarmanConfig, depths: np.ndarray, seeds: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """The perturbation's variance at each depth over seeds, and the
    variance the knots predict there, ``sigma(d)^2`` times the blend of the
    knots' kept variances, averaged over the same seeds."""
    # Each point is at one of the depths, so one call covers them all.
    points = np.random.default_rng(1).uniform(0.0, 1e5, (2000 * len(depths), 3))
    at = np.repeat(np.arange(len(depths)), 2000)
    geometry = _scattered_grid().geometry
    measured = np.zeros(len(depths))
    predicted = np.zeros(len(depths))
    for seed in range(seeds):
        layer = VonKarmanLayer(
            dataclasses.replace(config, seed=seed), geometry, Terminal()
        )
        perturbation = layer.perturbation(*points.T, depths[at].astype(np.float32))
        measured += np.bincount(at, perturbation.astype(np.float64) ** 2) / 2000
        kept = np.diag(layer.field.gram)[layer.columns]
        sigma = np.interp(depths, layer.levels, layer.stds)
        predicted += sigma**2 * np.interp(depths, layer.levels, kept)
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
    geometry = _scattered_grid().geometry
    # The phases vary with the elevation, so moving z along a level probes
    # the vertical covariance at one depth.
    layers = (
        VonKarmanLayer(dataclasses.replace(config, seed=seed), geometry, Terminal())
        for seed in range(100)
    )
    shifts = np.concatenate([_along(0, lags * horizontal), _along(2, lags * vertical)])
    covariance = _covariances(
        layers, lambda layer, p: layer.perturbation(*p.T, depth), points, shifts
    ).reshape(2, len(lags))
    expected = _von_karman(lags, hurst)
    assert covariance / 0.02**2 == pytest.approx(np.stack([expected] * 2), abs=0.04)


# ---------------------------------------------------------------------------
# Boreholes through a grid
# ---------------------------------------------------------------------------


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
    return _sw4(
        surface,
        LinearDecay() if kind == "sw4-linear" else SquashedDecay(),
        a=MeshRefinement(resolution=100.0, bottom=3000.0),
    )


def _perturbation(layer: VonKarmanLayer, grid: Grid) -> np.ndarray:
    return (layer(grid).vs / Terminal()(grid).vs).to_numpy()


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
        np.testing.assert_array_equal(
            borehole[name].to_numpy(), column[name].to_numpy()
        )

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
        grid.x.to_numpy(),
        grid.y.to_numpy(),
        grid.z.to_numpy(),
        Surface.load(bumpy_surface),
        Projection(crs=_MODEL.crs),
    )
    depth = points.depth.to_numpy().reshape(grid.depth.shape)
    np.testing.assert_array_equal(
        points.z.to_numpy().reshape(grid.z.shape), grid.z.to_numpy()
    )
    assert np.abs(depth - grid.depth.to_numpy()) == pytest.approx(0.0, abs=5e-4)

    layer = VonKarmanLayer(_config(sections=GRAVES_PITARKA), grid.geometry, Terminal())
    assert _perturbation(layer, points).reshape(grid.depth.shape) == pytest.approx(
        _perturbation(layer, grid), rel=1e-6
    )
