"""Checks on the velocity profiles written out in the example configs."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"

# Layer bottoms (m) of the Cant1D_v2 1-D model (`vm1d/Cant1D_v2.fd_modfile`),
# the offshore profile of NZVM and velocity_modelling. The file's depth column
# is each layer's bottom in km, so these are those depths times 1000.
CANT1D_V2_BOTTOM_DEPTHS = [
    50, 100, 150, 200, 300, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000,
    2200, 2400, 2600, 2800, 3000, 3200, 3400, 3600, 3800, 4000, 4200, 4400,
    4600, 4800, 5000, 8000, 12000, 27000, 39000, 9999999,
]  # fmt: skip


@pytest.mark.parametrize(
    "example",
    [
        "canterbury.toml",
        "whole_country.toml",
        "2014p240655.toml",
        "2014p240655_emod3d.toml",
    ],
)
def test_offshore_profile_is_cant1d_v2(example: str) -> None:
    """The examples' offshore `bottom_depth`s are Cant1D_v2's layer bottoms,
    not a running sum of them."""
    config = tomllib.loads((EXAMPLES / example).read_text())
    (offshore,) = (layer for layer in config["layers"] if layer["type"] == "offshore")
    assert [
        layer["bottom_depth"] for layer in offshore["model"]
    ] == CANT1D_V2_BOTTOM_DEPTHS
