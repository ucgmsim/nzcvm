"""Command-line smoke tests.

These tests check that every top-level subcommand accepts ``--help`` and
exits cleanly (exit code 0), that commands reject out-of-range options
as usage errors before any work starts, and that a config that doesn't parse
is reported.  These tests don't read a data file or load a model
configuration.
"""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nzcvm.scripts.nzcvm_cli import app

runner = CliRunner()

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(output: str) -> str:
    """Strip the colour codes Rich adds when CI forces colour."""
    return ANSI.sub("", output)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["generate"],
        ["basin"],
        ["tomography"],
        ["surface"],
        ["view"],
        ["synthetic"],
        ["plugins"],
    ],
)
def test_help_exits_cleanly(args: list[str]) -> None:
    result = runner.invoke(app, args + ["--help"])
    assert result.exit_code == 0


@pytest.mark.parametrize("spacing", ["0", "-5"])
def test_surface_convert_rejects_non_positive_spacing(
    tmp_path: Path, spacing: str
) -> None:
    surface = tmp_path / "surface.h5"
    surface.touch()
    result = runner.invoke(
        app,
        ["surface", "convert", str(surface), str(tmp_path / "out.zarr")]
        + ["--spacing", spacing],
    )
    assert result.exit_code == 2
    assert "--spacing" in plain(result.output)


@pytest.mark.parametrize("downsample", ["0", "-2"])
def test_convert_tiff_rejects_non_positive_downsample(
    tmp_path: Path, downsample: str
) -> None:
    result = runner.invoke(
        app,
        ["convert-tiff", "main", str(tmp_path / "in.tif"), "1"]
        + [str(tmp_path / "out.zarr"), "--downsample", downsample],
    )
    assert result.exit_code == 2
    assert "--downsample" in plain(result.output)


def test_generate_prints_config_syntax_errors(tmp_path: Path) -> None:
    config = tmp_path / "broken.toml"
    config.write_text("[[layers]\ntype = 'query'\n")
    result = runner.invoke(app, ["generate", str(config), str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "Syntax Error" in plain(result.output)


def test_generate_config_error_reason_keeps_value_with_colon(
    tmp_path: Path,
) -> None:
    config = tmp_path / "bad.toml"
    config.write_text(
        '[grid]\ntype = "regular"\nsurface = "dem.zarr"\nextent_x = "12:30"\n'
        "extent_y = 36000.0\nthickness = 2000.0\nresolution_x = 1000.0\n"
        "resolution_y = 1000.0\nresolution_z = 200.0\n\n"
        "[grid.orientation]\ncrs = 'EPSG:2193'\nazimuth = 0.0\n"
        "origin_lon = 172.3\norigin_lat = -43.6\n"
    )
    result = runner.invoke(app, ["generate", str(config), str(tmp_path / "out")])
    assert result.exit_code == 1
    output = " ".join(plain(result.output).replace("│", " ").split())
    assert "has invalid value '12:30'" in output
