"""Tests for configuration validation logic and config dispatch.

Covers two concerns:

1. The validator functions in :mod:`nzcvm.config.validation`, checked
   with Hypothesis property tests where natural and contract-based unit
   tests otherwise.
2. The layer and grid config dispatch that maps a :class:`LayerConfig`
   subclass to the corresponding :class:`Layer` subclass via
   :func:`~nzcvm.layers.core.layer_from_config`.

These tests leave Mashumaro TOML/YAML/JSON decoding alone, since that's the
library's responsibility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mashumaro.config import BaseConfig
from mashumaro.exceptions import ExtraKeysError, InvalidFieldValue

from nzcvm.components import Component
from nzcvm.config.core import ConfigObject
from nzcvm.config.grids.core import GridConfig
from nzcvm.config.grids.model import Model
from nzcvm.config.grids.regular import RegularGridConfig
from nzcvm.config.layers.clamp import Bound, ClampLayerConfig, Floor
from nzcvm.config.layers.core import LayerConfig
from nzcvm.config.layers.ely import ElyLayerConfig
from nzcvm.config.layers.offshore import OffshoreBasinConfig, VelocityModel1D
from nzcvm.config.metadata import ModelMetadata
from nzcvm.config.validation import (
    CRSStrategy,
    PositiveFloat,
    ge,
    gt,
    in_choices,
    latitude,
    le,
    longitude,
    lt,
    max_len,
    min_len,
    path_type,
    regex,
    resolve_path,
    validate_non_negative,
    validate_path_exists,
    validate_positive,
)
from nzcvm.layers.clamp import ClampLayer
from nzcvm.layers.core import layer_from_config

# ---------------------------------------------------------------------------
# Numeric validators
# ---------------------------------------------------------------------------


@given(st.floats(min_value=1e-9, max_value=1e9, allow_nan=False))
def test_validate_positive_accepts_positive(v: float) -> None:
    assert validate_positive(v) == v


@given(st.floats(max_value=0.0, allow_nan=False))
def test_validate_positive_rejects_non_positive(v: float) -> None:
    with pytest.raises(ValueError):
        validate_positive(v)


@given(st.floats(min_value=0.0, allow_nan=False, allow_infinity=False))
def test_validate_non_negative_accepts(v: float) -> None:
    assert validate_non_negative(v) == v


@given(st.floats(max_value=-1e-9, allow_nan=False))
def test_validate_non_negative_rejects_negative(v: float) -> None:
    with pytest.raises(ValueError):
        validate_non_negative(v)


@given(
    limit=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    v=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
)
def test_gt_accepts_strictly_greater(limit: float, v: float) -> None:
    if v > limit:
        assert gt(limit)(v) == v
    else:
        with pytest.raises(ValueError):
            gt(limit)(v)


@given(
    limit=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    v=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
)
def test_ge_accepts_greater_or_equal(limit: float, v: float) -> None:
    if v >= limit:
        assert ge(limit)(v) == v
    else:
        with pytest.raises(ValueError):
            ge(limit)(v)


@given(
    limit=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    v=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
)
def test_lt_accepts_strictly_less(limit: float, v: float) -> None:
    if v < limit:
        assert lt(limit)(v) == v
    else:
        with pytest.raises(ValueError):
            lt(limit)(v)


@given(
    limit=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    v=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
)
def test_le_accepts_less_or_equal(limit: float, v: float) -> None:
    if v <= limit:
        assert le(limit)(v) == v
    else:
        with pytest.raises(ValueError):
            le(limit)(v)


def test_validate_positive_passes_none() -> None:
    assert validate_positive(None) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# String / sequence validators
# ---------------------------------------------------------------------------


@given(st.integers(min_value=1, max_value=10))
def test_min_len_accepts_long_enough(n: int) -> None:
    v = "x" * n
    assert min_len(n)(v) == v


@given(st.integers(min_value=1, max_value=10))
def test_min_len_rejects_too_short(n: int) -> None:
    with pytest.raises(ValueError):
        min_len(n + 1)("x" * n)


@given(st.integers(min_value=1, max_value=10))
def test_max_len_accepts_short_enough(n: int) -> None:
    v = "x" * n
    assert max_len(n)(v) == v


@given(st.integers(min_value=1, max_value=10))
def test_max_len_rejects_too_long(n: int) -> None:
    with pytest.raises(ValueError):
        max_len(n)("x" * (n + 1))


def test_regex_accepts_match() -> None:
    assert regex(r"^\d+$")("123") == "123"


def test_regex_rejects_non_match() -> None:
    with pytest.raises(ValueError):
        regex(r"^\d+$")("abc")


# ---------------------------------------------------------------------------
# Geographic validators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "validator, value, range_str",
    [
        (latitude, -90.0, "[-90, 90]"),
        (latitude, 0.0, "[-90, 90]"),
        (latitude, 90.0, "[-90, 90]"),
        (longitude, -180.0, "[-180, 180]"),
        (longitude, 0.0, "[-180, 180]"),
        (longitude, 180.0, "[-180, 180]"),
    ],
)
def test_coordinate_accepts_valid(validator, value, range_str) -> None:
    validator(value)


@pytest.mark.parametrize(
    "validator, value, range_str",
    [
        (latitude, -91.0, "[-90, 90]"),
        (latitude, 91.0, "[-90, 90]"),
        (longitude, -181.0, "[-180, 180]"),
        (longitude, 181.0, "[-180, 180]"),
    ],
)
def test_coordinate_rejects_out_of_range(validator, value, range_str) -> None:
    with pytest.raises(
        ValueError, match=range_str.replace("[", r"\[").replace("]", r"\]")
    ):
        validator(value)


def test_model_wiring_origin_lon_lat_validated() -> None:
    from pyproj import CRS

    from nzcvm.config.grids.model import Model

    Model(origin_lon=172.0, origin_lat=-43.5, azimuth=0.0, crs=CRS.from_epsg(2193))


# ---------------------------------------------------------------------------
# in_choices validator
# ---------------------------------------------------------------------------


@given(st.sampled_from(["a", "b", "c"]))
def test_in_choices_accepts_member(v: str) -> None:
    assert in_choices(["a", "b", "c"])(v) == v


def test_in_choices_rejects_non_member() -> None:
    with pytest.raises(ValueError):
        in_choices(["a", "b"])("z")


# ---------------------------------------------------------------------------
# Error messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory, arg, value, msg",
    [
        (gt, 5, 5, "Must be strictly greater than 5, got 5"),
        (ge, 5, 4, "Must be greater than or equal to 5, got 4"),
        (lt, 5, 5, "Must be strictly less than 5, got 5"),
        (le, 5, 6, "Must be less than or equal to 5, got 6"),
        (min_len, 3, "ab", "Minimum allowed length/size is 3, got length 2"),
        (max_len, 2, "abc", "Maximum allowed length/size is 2, got length 3"),
        (
            regex,
            r"^\d+$",
            "abc",
            "String does not match the required pattern: r'^\\d+$'",
        ),
        (in_choices, ["a"], "z", "Value must be one of {'a'}, got 'z'"),
    ],
)
def test_validator_errors_state_limit_and_value(factory, arg, value, msg) -> None:
    # Build the validator inside the test, not at collection time, so the
    # factory call (and the closure it returns) is exercised by this test.
    validator = factory(arg)
    with pytest.raises(ValueError) as excinfo:
        validator(value)
    assert str(excinfo.value) == msg


def test_regex_uses_precompiled_pattern_and_its_flags() -> None:
    validator = regex(re.compile(r"^abc$", re.IGNORECASE))
    assert validator("ABC") == "ABC"
    with pytest.raises(ValueError) as excinfo:
        validator("abcd")
    assert str(excinfo.value) == "String does not match the required pattern: r'^abc$'"


# ---------------------------------------------------------------------------
# Path validators
# ---------------------------------------------------------------------------


def test_validate_path_exists_accepts_existing_and_none(tmp_path: Path) -> None:
    f = tmp_path / "f.txt"
    f.write_text("x")
    assert validate_path_exists(f) == f
    assert validate_path_exists(tmp_path) == tmp_path
    assert validate_path_exists(None) is None  # ty: ignore[invalid-argument-type] None is documented as passing through


def test_validate_path_exists_rejects_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(ValueError) as excinfo:
        validate_path_exists(missing)
    assert str(excinfo.value) == f"Path does not exist: '{missing}'"


def test_resolve_path_expands_user_and_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NZCVM_TEST_DIR", "data")
    assert resolve_path(Path("~/models")) == tmp_path / "models"
    assert resolve_path(Path("/root/$NZCVM_TEST_DIR/x.h5")) == Path("/root/data/x.h5")
    assert resolve_path(Path("plain/rel")) == Path("plain/rel")


@pytest.fixture
def file_and_dir(tmp_path: Path) -> tuple[Path, Path]:
    f = tmp_path / "file.txt"
    f.write_text("x")
    d = tmp_path / "subdir"
    d.mkdir()
    return f, d


def test_path_type_defaults_accept_files_and_dirs(file_and_dir) -> None:
    f, d = file_and_dir
    check = path_type()
    assert check(f) == f
    assert check(d) == d


def test_path_type_defaults_resolve_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_and_dir
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert path_type()(Path("~/file.txt")) == tmp_path / "file.txt"
    assert path_type(resolve=False, exists=False)(Path("~/file.txt")) == Path(
        "~/file.txt"
    )


def test_path_type_dir_only_rejects_file(file_and_dir) -> None:
    f, d = file_and_dir
    check = path_type(file_okay=False, dir_okay=True)
    assert check(d) == d
    with pytest.raises(ValueError) as excinfo:
        check(f)
    assert str(excinfo.value) == f"Path must be a directory, but it is a file: '{f}'"


def test_path_type_file_only_rejects_dir(file_and_dir) -> None:
    f, d = file_and_dir
    check = path_type(file_okay=True, dir_okay=False)
    assert check(f) == f
    with pytest.raises(ValueError) as excinfo:
        check(d)
    assert str(excinfo.value) == f"Path must be a file, but it is a directory: '{d}'"


def test_path_type_defaults_require_existence(tmp_path: Path) -> None:
    missing = tmp_path / "missing.txt"
    with pytest.raises(ValueError) as excinfo:
        path_type()(missing)
    assert str(excinfo.value) == f"Path does not exist: '{missing}'"


def test_path_type_unresolved_checks_literal_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_and_dir
) -> None:
    # With resolve=False the existence check must use the path verbatim, so an
    # unexpanded ``$VAR`` path is missing even though its expansion exists.
    monkeypatch.setenv("NZCVM_TEST_ROOT", str(tmp_path))
    unexpanded = Path("$NZCVM_TEST_ROOT/file.txt")
    assert path_type()(unexpanded) == tmp_path / "file.txt"
    with pytest.raises(ValueError) as excinfo:
        path_type(resolve=False)(unexpanded)
    assert str(excinfo.value) == f"Path does not exist: '{unexpanded}'"


def test_path_type_unresolved_passes_none() -> None:
    assert path_type(resolve=False)(None) is None  # ty: ignore[invalid-argument-type] optional fields pass None through


# ---------------------------------------------------------------------------
# CRS serialisation
# ---------------------------------------------------------------------------


def test_crs_strategy_round_trips_through_model_dict() -> None:
    from pyproj import CRS

    model = Model(
        origin_lon=172.0, origin_lat=-43.5, azimuth=0.0, crs=CRS.from_epsg(2193)
    )
    serialised = model.to_dict()
    assert serialised["crs"] == "EPSG:2193"
    assert Model.from_dict(serialised) == model
    assert CRSStrategy().deserialize(2193) == CRS.from_epsg(2193)


# ---------------------------------------------------------------------------
# ClampLayerConfig cross-field validation
# ---------------------------------------------------------------------------


def test_clamp_bound_rejects_inverted_range() -> None:
    with pytest.raises(InvalidFieldValue):
        Bound(min=5.0, max=1.0)


def test_clamp_bound_rejects_non_positive_max() -> None:
    with pytest.raises(InvalidFieldValue):
        Bound(max=-1.0)


def test_clamp_bound_accepts_min_only() -> None:
    b = Bound(min=1.0)
    assert b.min == 1.0 and b.max is None


def test_clamp_bound_accepts_max_only() -> None:
    b = Bound(max=5.0)
    assert b.max == 5.0 and b.min is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min": 1000.0},
        {"min": 1000.0, "depth": 100.0, "elevation": 100.0},
        {"min": 0.0, "depth": 100.0},
        {"min": 1000.0, "depth": -100.0},
    ],
)
def test_clamp_floor_rejects_invalid(kwargs) -> None:
    with pytest.raises(InvalidFieldValue):
        Floor(**kwargs)


def test_clamp_bound_rejects_floor_above_max() -> None:
    with pytest.raises(InvalidFieldValue):
        Bound(max=800.0, floors=[Floor(min=1000.0, depth=100.0)])


def test_clamp_floors_parse_from_toml() -> None:
    cfg = ClampLayerConfig.from_toml(
        """
type = "clamp"
[clamps.vs]
min = 500.0
[[clamps.vs.floors]]
depth = 2000.0
min = 1000.0
[[clamps.vs.floors]]
elevation = 3000.0
min = 1200.0
"""
    )
    assert cfg.clamps[Component.VS].floors == [
        Floor(min=1000.0, depth=2000.0),
        Floor(min=1200.0, elevation=3000.0),
    ]


def test_clamp_config_rejects_inverted_vp_vs_ratio() -> None:
    with pytest.raises(InvalidFieldValue):
        ClampLayerConfig(min_vp_vs_ratio=3.0, max_vp_vs_ratio=1.0)


@pytest.mark.parametrize(
    "bound",
    [
        # 20 <= Qs <= 0.1 * Vs: the multiplier isn't comparable to the constant.
        Bound(min=20.0, max=0.1, max_ref=Component.VS),
        # 0.1 * Vs <= Qs <= 0.05 * Vp: different references.
        Bound(min=0.1, min_ref=Component.VS, max=0.05, max_ref=Component.VP),
    ],
)
def test_clamp_config_accepts_relative_bounds(bound: Bound) -> None:
    cfg = ClampLayerConfig(clamps={Component.QS: bound})
    assert cfg.clamps[Component.QS] == bound


@pytest.mark.parametrize(
    "clamps",
    [
        # Qs bounded by itself.
        {Component.QS: Bound(min=0.5, min_ref=Component.QS)},
        # Qs and Qp bounded by each other.
        {
            Component.QS: Bound(min=0.5, min_ref=Component.QP),
            Component.QP: Bound(max=4.0, max_ref=Component.QS),
        },
    ],
)
def test_clamp_config_rejects_cyclic_references(clamps: dict) -> None:
    with pytest.raises(InvalidFieldValue, match="cycle"):
        ClampLayerConfig(clamps=clamps)


def test_clamp_config_accepts_acyclic_reference_chain() -> None:
    clamps = {
        Component.VS: Bound(min=500.0),
        Component.QS: Bound(min=0.05, min_ref=Component.VS),
        Component.QP: Bound(min=2.0, min_ref=Component.QS),
    }
    cfg = ClampLayerConfig(clamps=clamps)
    assert cfg.clamps == clamps


def test_clamp_config_accepts_valid_vp_vs_ratio() -> None:
    c = ClampLayerConfig(min_vp_vs_ratio=1.5, max_vp_vs_ratio=2.5)
    assert c.min_vp_vs_ratio == 1.5


# ---------------------------------------------------------------------------
# Clamp config error reporting: which field is blamed, with what value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min": 1000.0},
        {"min": 1000.0, "depth": 100.0, "elevation": 100.0},
    ],
)
def test_clamp_floor_needs_exactly_one_of_depth_or_elevation(kwargs) -> None:
    with pytest.raises(InvalidFieldValue) as excinfo:
        Floor(**kwargs)
    err = excinfo.value
    assert err.field_name == "depth"
    assert err.field_type is float
    assert err.holder_class is Floor
    assert err.field_value == {
        "depth": kwargs.get("depth"),
        "elevation": kwargs.get("elevation"),
    }
    assert err.msg == "Set exactly one of depth or elevation."


def test_clamp_floor_rejects_negative_depth_reporting_the_depth() -> None:
    with pytest.raises(InvalidFieldValue) as excinfo:
        Floor(min=1000.0, depth=-100.0)
    err = excinfo.value
    assert err.field_name == "depth"
    assert err.field_type is float
    assert err.field_value == -100.0
    assert err.holder_class is Floor
    assert err.msg == "Depth must be non-negative (>= 0), got -100.0."


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min": 1000.0, "depth": 0.0},
        # Elevations are positive down, so a negative one is above sea level.
        {"min": 1000.0, "elevation": -500.0},
    ],
)
def test_clamp_floor_accepts_boundary_positions(kwargs) -> None:
    floor = Floor(**kwargs)
    assert floor.depth == kwargs.get("depth")
    assert floor.elevation == kwargs.get("elevation")


@pytest.mark.parametrize(
    "kwargs, field_name, msg",
    [
        # Constant bounds.
        ({"min": 0.0}, "min", "Minimum Component must be > 0, have: 0.0."),
        ({"min": -1.0}, "min", "Minimum Component must be > 0, have: -1.0."),
        ({"max": -1.0}, "max", "Maximum Component must be > 0, have: -1.0."),
        ({"min": -2.0, "max": -3.0}, "min", "bounds make no sense"),
        (
            {"min": 5.0, "max": 1.0},
            "max",
            "bounds make no sense",
        ),
        # Relative bounds.
        (
            {"min": 0.0, "min_ref": Component.VS},
            "min",
            "Minimum multiplier must be > 0, have: 0.0.",
        ),
        (
            {"min": 0.5, "min_ref": Component.VS, "max": -1.0, "max_ref": Component.VP},
            "max",
            "Maximum multiplier must be > 0, have: -1.0.",
        ),
        (
            {"min": 0.5, "min_ref": Component.VS, "max": 0.1, "max_ref": Component.VS},
            "max",
            "Bounds make no sense: min (0.5) must be <= max (0.1).",
        ),
        (
            {"max": -1.0, "max_ref": Component.VS},
            "max",
            "Maximum multiplier must be > 0, have: -1.0.",
        ),
        # A reference without its multiplier.
        (
            {"min_ref": Component.VS},
            "min",
            "min_ref is set but min multiplier is missing.",
        ),
        (
            {"max_ref": Component.VS},
            "max",
            "max_ref is set but max multiplier is missing.",
        ),
        # A floor that can never be satisfied under the max.
        (
            {"max": 800.0, "floors": [Floor(min=1000.0, depth=100.0)]},
            "floors",
            "Floor minimums must be <= max (800.0).",
        ),
    ],
)
def test_clamp_bound_errors_name_the_faulty_field(kwargs, field_name, msg) -> None:
    with pytest.raises(InvalidFieldValue) as excinfo:
        Bound(**kwargs)
    err = excinfo.value
    assert err.field_name == field_name
    assert err.field_type is float
    assert err.holder_class is Bound
    assert msg in str(err)
    # The error reports the whole bound, keyed by its field names.
    assert err.field_value == {
        "min": kwargs.get("min"),
        "max": kwargs.get("max"),
        "min_ref": kwargs.get("min_ref"),
        "max_ref": kwargs.get("max_ref"),
        "floors": kwargs.get("floors", []),
    }


@pytest.mark.parametrize("side", ["min", "max"])
def test_clamp_bound_rejects_unknown_reference(side: str) -> None:
    with pytest.raises(InvalidFieldValue) as excinfo:
        # A misspelt component name, as a TOML/dict value would carry it.
        kwargs: dict[str, Any] = {side: 0.5, f"{side}_ref": "vsx"}
        Bound(**kwargs)
    err = excinfo.value
    assert err.field_name == f"{side}_ref"
    assert err.field_type is float
    # The unparsed reference is reported as given, under its own key.
    assert err.field_value[f"{side}_ref"] == "vsx"
    assert err.field_value[side] == 0.5
    assert "'vsx'" in str(err)
    assert all(f"'{c}'" in str(err) for c in Component)


def test_clamp_bound_coerces_reference_strings_to_components() -> None:
    bound = Bound(min=0.05, min_ref="vs", max=0.5, max_ref="vp")  # ty: ignore[invalid-argument-type] -- a TOML/dict value arrives as a plain string
    assert bound.min_ref is Component.VS
    assert bound.max_ref is Component.VP


def test_clamp_bound_same_reference_allows_equal_multipliers() -> None:
    bound = Bound(min=0.1, min_ref=Component.VS, max=0.1, max_ref=Component.VS)
    assert bound.min == bound.max == 0.1


def test_clamp_bound_relative_max_ignores_floors_above_multiplier() -> None:
    # A relative max is a multiplier, so it can't be compared to a floor's min.
    floors = [Floor(min=1000.0, depth=100.0)]
    bound = Bound(max=2.0, max_ref=Component.VS, floors=floors)
    assert bound.floors == floors


@pytest.mark.parametrize(
    "kwargs, field_name",
    [
        ({"min_vp_vs_ratio": 0.0}, "min_vp_vs_ratio"),
        ({"min_vp_vs_ratio": -1.0, "max_vp_vs_ratio": 2.0}, "min_vp_vs_ratio"),
        ({"max_vp_vs_ratio": 0.0}, "max_vp_vs_ratio"),
        ({"min_vp_vs_ratio": 3.0, "max_vp_vs_ratio": 1.0}, "max_vp_vs_ratio"),
    ],
)
def test_clamp_config_vp_vs_ratio_errors_name_the_faulty_field(
    kwargs, field_name
) -> None:
    with pytest.raises(InvalidFieldValue) as excinfo:
        ClampLayerConfig(**kwargs)
    err = excinfo.value
    assert err.field_name == field_name
    assert err.field_value == kwargs[field_name]
    assert err.holder_class is ClampLayerConfig
    assert "Vp/Vs ratio" in str(err)


def test_clamp_config_accepts_equal_vp_vs_ratio_bounds() -> None:
    c = ClampLayerConfig(min_vp_vs_ratio=1.8, max_vp_vs_ratio=1.8)
    assert c.min_vp_vs_ratio == c.max_vp_vs_ratio == 1.8


# ---------------------------------------------------------------------------
# VelocityModel1D physical constraint
# ---------------------------------------------------------------------------


def test_velocity_model_1d_rejects_vp_less_than_vs() -> None:
    with pytest.raises(ValueError, match="vp > vs"):
        VelocityModel1D(
            bottom_depth=100.0,
            rho=2000.0,
            vp=2000.0,
            vs=3000.0,  # vs > vp: illegal
            qp=100.0,
            qs=50.0,
            alpha=1.0,
        )


def test_velocity_model_1d_rejects_equal_vp_vs() -> None:
    with pytest.raises(ValueError):
        VelocityModel1D(
            bottom_depth=0.0,
            rho=2000.0,
            vp=3000.0,
            vs=3000.0,
            qp=100.0,
            qs=50.0,
            alpha=1.0,
        )


_OFFSHORE_MODEL_ENTRY = {
    "bottom_depth": 100.0,
    "rho": 1820,
    "vp": 1720,
    "vs": 500,
    "qp": 100.0,
    "qs": 50.0,
    "alpha": 1.0,
}
_OFFSHORE_DEPTH_ENTRY = {"distance": 0.0, "bottom_depth": 50.0}


@pytest.mark.parametrize("empty_field", ["model", "basin_depth"])
def test_offshore_basin_config_rejects_empty_lists(empty_field: str) -> None:
    raw = {
        "type": "offshore",
        "model": [_OFFSHORE_MODEL_ENTRY],
        "basin_depth": [_OFFSHORE_DEPTH_ENTRY],
    }
    raw[empty_field] = []
    with pytest.raises(InvalidFieldValue) as excinfo:
        OffshoreBasinConfig.from_dict(raw)
    assert excinfo.value.field_name == empty_field


def test_offshore_basin_config_accepts_non_empty_lists() -> None:
    config = OffshoreBasinConfig.from_dict(
        {
            "type": "offshore",
            "model": [_OFFSHORE_MODEL_ENTRY],
            "basin_depth": [_OFFSHORE_DEPTH_ENTRY],
        }
    )
    assert len(config.model) == 1
    assert len(config.basin_depth) == 1


# ---------------------------------------------------------------------------
# Layer config dispatch
# ---------------------------------------------------------------------------


def test_layer_from_config_clamp() -> None:
    cfg = ClampLayerConfig()
    assert layer_from_config(cfg) is ClampLayer


def _config_of(cls: type) -> type[BaseConfig]:
    """The config class mashumaro resolves for *cls*, however it inherits it."""
    return getattr(cls, "Config", BaseConfig)


@pytest.mark.parametrize(
    "config_cls",
    [ConfigObject, LayerConfig, GridConfig, ClampLayerConfig, RegularGridConfig],
)
def test_mashumaro_sees_the_project_settings(config_cls: type) -> None:
    """The discriminated bases declare their own `Config`, so they have to
    inherit the project one rather than replace it."""
    resolved = _config_of(config_cls)
    assert resolved.forbid_extra_keys is True
    assert resolved.omit_none is True
    assert resolved.serialize_by_alias is True


@pytest.mark.parametrize(
    "config_cls, payload",
    [
        (
            Model,
            {
                "origin_lon": 172.0,
                "origin_lat": -43.5,
                "azimuth": 0.0,
                "crs": 2193,
                "azimuth_deg": 39.0,
            },
        ),
        (ClampLayerConfig, {"type": "clamp", "min_vp_vs_ratio": 1.7, "typo": 1}),
        (LayerConfig, {"type": "clamp", "min_vp_vs_ratio": 1.7, "typo": 1}),
    ],
)
def test_an_unknown_key_is_reported(
    config_cls: type[ConfigObject], payload: dict
) -> None:
    """A misspelled key used to vanish. The default stayed in place."""
    with pytest.raises(ExtraKeysError, match="typo|azimuth_deg"):
        config_cls.from_dict(payload)


_ORIENTATION = {"origin_lon": 172.0, "origin_lat": -43.5, "azimuth": 0.0, "crs": 2193}


@pytest.mark.parametrize(
    "grid",
    [
        {
            "type": "regular",
            "surface": "surface.nc",
            "extent_x": 4000.0,
            "extent_y": 2000.0,
            "thickness": 1000.0,
            "resolution_x": 1000.0,
            "resolution_y": 1000.0,
            "resolution_z": 500.0,
            "orientation": _ORIENTATION,
        },
        {
            "type": "sw4",
            "surface": "surface.nc",
            "extent_x": 4000.0,
            "extent_y": 2000.0,
            "orientation": _ORIENTATION,
            "refinements": {"top": {"resolution": 1000.0, "bottom": 1000.0}},
        },
    ],
    ids=["regular", "sw4"],
)
def test_grid_rejects_transpose(grid: dict) -> None:
    """The config used to accept `transpose` and ignore it. It now rejects it."""
    GridConfig.from_dict(grid)
    with pytest.raises(ExtraKeysError, match="transpose"):
        GridConfig.from_dict({**grid, "transpose": True})


def test_a_known_key_still_decodes() -> None:
    clamp = ClampLayerConfig.from_dict({"type": "clamp", "min_vp_vs_ratio": 1.7})
    assert clamp.min_vp_vs_ratio == pytest.approx(1.7)


def test_derived_layer_fields_survive_a_round_trip() -> None:
    """`provides` and `requires` are `init=False`, so mashumaro can't feed
    them back in. Serialising them would produce output that fails to decode."""
    config = ElyLayerConfig(vs30=Path("vs30.zarr"))
    assert config.requires == ["coastline"]

    serialised = config.to_dict()
    assert "requires" not in serialised
    assert "provides" not in serialised

    assert LayerConfig.from_dict(serialised).requires == ["coastline"]


def test_omit_none_drops_unset_metadata() -> None:
    metadata = ModelMetadata(title="A title").to_dict()
    assert metadata["title"] == "A title"
    assert "creator_name" not in metadata


# ---------------------------------------------------------------------------
# Grid config registration
# ---------------------------------------------------------------------------


def test_register_grid_config_imports_every_grid_submodule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``register_grid_config`` imports each grid config module by full name.

    It must import each submodule of :mod:`nzcvm.config.grids` under its
    fully qualified name, so that the discriminator registers the
    ``GridConfig`` subclasses that submodule defines.
    """
    import importlib
    import sys

    from nzcvm.config import grids

    real_import_module = importlib.import_module
    imported: list[str] = []

    def recording_import_module(name: str, package: str | None = None):
        imported.append(name)
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", recording_import_module)
    grids.register_grid_config()

    expected = {
        f"nzcvm.config.grids.{name}"
        for name in ("borehole", "core", "emod3d", "model", "regular", "sw4", "terrain")
    }
    assert set(imported) == expected
    assert len(imported) == len(expected)
    for name in expected:
        assert name in sys.modules
    # The imported modules register their configs as GridConfig subclasses.
    assert issubclass(RegularGridConfig, grids.GridConfig)


# ---------------------------------------------------------------------------
# Layer config registration
# ---------------------------------------------------------------------------


def test_register_layer_config_imports_every_layer_submodule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``register_layer_config`` imports each layer config module by full name.

    It must import exactly the submodules of :mod:`nzcvm.config.layers`, under
    their fully qualified names, so that each ``LayerConfig`` subclass is
    registered with the ``type`` discriminator.
    """
    import importlib
    import sys

    from nzcvm.config import layers

    real_import_module = importlib.import_module
    imported: list[str] = []

    def recording_import_module(name: str, package: str | None = None):
        imported.append(name)
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", recording_import_module)
    layers.register_layer_config()

    expected = {
        f"nzcvm.config.layers.{name}"
        for name in (
            "backus",
            "clamp",
            "coastline",
            "core",
            "ely",
            "offshore",
            "query",
            "von_karman",
        )
    }
    assert set(imported) == expected
    assert len(imported) == len(expected)
    for name in expected:
        assert name in sys.modules
    # The imported modules register their configs as LayerConfig subclasses.
    assert issubclass(ClampLayerConfig, layers.LayerConfig)
    assert issubclass(ElyLayerConfig, layers.LayerConfig)


@dataclass
class _OptionalLength(ConfigObject):
    length: PositiveFloat | None = None


def test_optional_annotated_field_is_validated() -> None:
    """``PositiveFloat | None`` runs ``PositiveFloat``'s validator on a value."""
    assert _OptionalLength().length is None
    assert _OptionalLength(length=2.0).length == 2.0
    with pytest.raises(InvalidFieldValue):
        _OptionalLength(length=-1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"file_okay": True, "dir_okay": False},
        {"file_okay": False, "dir_okay": True},
        {"resolve": False},
    ],
)
def test_path_type_exists_rejects_missing_path(tmp_path: Path, kwargs: dict[str, Any]):
    """``path_type(exists=True)`` must reject a path that does not exist."""
    missing = tmp_path / "missing.h5"
    with pytest.raises(ValueError, match="Path does not exist"):
        path_type(exists=True, **kwargs)(missing)


def test_path_type_exists_false_accepts_missing_path(tmp_path: Path):
    """``path_type(exists=False)`` lets a missing path through."""
    missing = tmp_path / "missing.h5"
    assert path_type(exists=False)(missing) == missing


def test_path_type_exists_checks_expanded_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The existence check uses the path after ``~`` and ``$VAR`` expansion."""
    (tmp_path / "data.h5").touch()
    monkeypatch.setenv("NZCVM_TEST_DIR", str(tmp_path))
    result = path_type(exists=True, dir_okay=False)(Path("$NZCVM_TEST_DIR/data.h5"))
    assert result == tmp_path / "data.h5"
