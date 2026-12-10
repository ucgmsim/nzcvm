"""Tests for the von Karman perturbation layer and its Fourier modes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy as sp
from hypothesis import given, settings
from hypothesis import strategies as st
from mashumaro.exceptions import InvalidFieldValue

from nzcvm.components import Component
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.von_karman import VonKarmanConfig
from nzcvm.config.metadata import ModelMetadata
from nzcvm.grids.grid import Grid
from nzcvm.layers.pipeline import execute_model_pipeline
from nzcvm.layers.von_karman import FourierModes, VonKarmanLayer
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
    """A grid with points scattered over 20 km at NZTM-sized coordinates."""
    rng = np.random.default_rng(seed)
    grid = make_grid(*shape)
    for name, offset in (("x", 1.57e6), ("y", 5.18e6), ("z", 0.0)):
        values = (offset + rng.uniform(0.0, 2e4, shape)).astype(np.float32)
        grid[name] = (("i", "j", "k"), values)
    return grid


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
        }
    )
    assert isinstance(config, VonKarmanConfig)
    assert config.components == [Component.VS]
    assert config.min_wavelength is None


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
    with pytest.raises((InvalidFieldValue, ValueError)):
        _config(**overrides)


# ---------------------------------------------------------------------------
# Fourier modes
# ---------------------------------------------------------------------------


def test_modes_are_reproducible_from_the_seed() -> None:
    a = FourierModes.von_karman(np.random.default_rng(1), 128, ISOTROPIC, 0.5)
    b = FourierModes.von_karman(np.random.default_rng(1), 128, ISOTROPIC, 0.5)
    np.testing.assert_array_equal(a.wavenumbers, b.wavenumbers)
    np.testing.assert_array_equal(a.phases, b.phases)


def test_cutoff_drops_short_modes_and_keeps_the_rest() -> None:
    """A cutoff low-passes the same field: the modes it keeps don't move."""
    full = FourierModes.von_karman(np.random.default_rng(2), 512, ISOTROPIC, 0.3)
    cut = FourierModes.von_karman(
        np.random.default_rng(2), 512, ISOTROPIC, 0.3, min_wavelength=500.0
    )
    kept = np.linalg.norm(full.wavenumbers, axis=1) <= 2.0 * np.pi / 500.0
    np.testing.assert_array_equal(cut.wavenumbers, full.wavenumbers[kept])
    np.testing.assert_array_equal(cut.phases, full.phases[kept])
    assert cut.drawn == full.drawn
    assert cut.variance == pytest.approx(kept.mean())
    assert 0.0 < cut.variance < 1.0


def test_vertical_correlation_length_scales_the_vertical_wavenumbers() -> None:
    isotropic = FourierModes.von_karman(np.random.default_rng(3), 64, ISOTROPIC, 0.5)
    layered = FourierModes.von_karman(
        np.random.default_rng(3), 64, (1000.0, 1000.0, 250.0), 0.5
    )
    np.testing.assert_allclose(layered.wavenumbers[:, :2], isotropic.wavenumbers[:, :2])
    np.testing.assert_allclose(
        layered.wavenumbers[:, 2], 4.0 * isotropic.wavenumbers[:, 2]
    )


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
        here = modes(*points.T)
        for i, lag in enumerate(lags):
            total[i] += np.mean(here * modes(points[:, 0] + lag, *points[:, 1:].T))
    np.testing.assert_allclose(
        total / seeds, _von_karman(lags / 1000.0, hurst), atol=0.03
    )


def test_one_realisation_has_unit_variance() -> None:
    modes = FourierModes.von_karman(np.random.default_rng(4), 1024, ISOTROPIC, 0.5)
    points = np.random.default_rng(5).uniform(1.5e6, 1.6e6, (200_000, 3))
    field = modes(*points.T)
    assert field.dtype == np.float32
    assert abs(field.mean()) < 0.05
    assert field.std() == pytest.approx(1.0, abs=0.05)


@settings(deadline=None, max_examples=25)
@given(split=st.integers(1, 119))
def test_field_is_the_same_however_the_points_are_split(split: int) -> None:
    """Each value is a function of its point alone, bit for bit."""
    modes = FourierModes.von_karman(np.random.default_rng(6), 256, ISOTROPIC, 0.3)
    points = np.random.default_rng(7).uniform(1.5e6, 1.6e6, (120, 3))
    whole = modes(*points.T)
    parts = np.concatenate([modes(*points[:split].T), modes(*points[split:].T)])
    np.testing.assert_array_equal(whole, parts)


def test_field_is_continuous() -> None:
    """Moving a point 1 cm moves the unit-variance field by under 0.01."""
    modes = FourierModes.von_karman(
        np.random.default_rng(8), 1024, ISOTROPIC, 0.3, min_wavelength=50.0
    )
    points = np.random.default_rng(9).uniform(1.5e6, 1.6e6, (1000, 3))
    step = modes(points[:, 0] + 0.01, *points[:, 1:].T) - modes(*points.T)
    assert np.abs(step).max() < 0.01


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------


def test_layer_scales_the_listed_components_by_one_field() -> None:
    config = _config(components=[Component.VP, Component.VS])
    grid = _scattered_grid()
    background = Terminal()(grid)
    qualities = VonKarmanLayer(config, grid.geometry, Terminal())(grid)

    factor = qualities.vs / background.vs
    np.testing.assert_allclose(qualities.vp / background.vp, factor, rtol=1e-6)
    expected = 1.0 + config.std * FourierModes.von_karman(
        np.random.default_rng(config.seed),
        config.modes,
        (1000.0, 1000.0, 1000.0),
        config.hurst,
    )(grid.x.values, grid.y.values, grid.z.values)
    np.testing.assert_allclose(factor, expected, rtol=1e-6)
    assert not np.allclose(factor, 1.0)
    for unchanged in (Component.RHO, Component.QP, Component.QS, Component.ALPHA):
        np.testing.assert_array_equal(qualities[unchanged], background[unchanged])
    assert qualities.vs.dtype == np.float32


@pytest.mark.parametrize("model_range", list(ModelRange))
def test_layer_applies_the_same_field_in_every_model_range(
    model_range: ModelRange,
) -> None:
    grid = _scattered_grid()
    layer = VonKarmanLayer(_config(), grid.geometry, Terminal())
    np.testing.assert_array_equal(
        layer(grid, model_range=model_range).vs, layer(grid).vs
    )


def test_chunked_pipeline_matches_one_chunk() -> None:
    """Every chunk evaluates the same field, so the chunking can't show."""
    grid = _scattered_grid(shape=(8, 6, 5))
    layer = VonKarmanLayer(_config(), grid.geometry, Terminal())

    def run(chunks: dict[str, int]) -> np.ndarray:
        model = VelocityModel(grids={"g": grid.chunk(chunks)}, metadata=ModelMetadata())
        return execute_model_pipeline(model, layer).qualities["g"].vs.values

    np.testing.assert_array_equal(
        run({"i": 3, "j": 4, "k": 2}), run({"i": 8, "j": 6, "k": 5})
    )
