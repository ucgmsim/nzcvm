"""Tests for the conversion of the CSN 2019 tomography of Chile.

The source files are small blocks in the Zenodo archive's layout, with a
NonLinLoc header and a binary grid for each of P and S. The tests query the
meshes the command makes of them. The velocities are constant or linear in a
block's own frame, so the expected value at any latitude and longitude follows
by hand.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import shapely
import typer
import xarray as xr
from pyproj import Transformer
from typer.testing import CliRunner

from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.layers.pipeline import build_pipeline
from nzcvm.layers.query import QueryLayer
from nzcvm.models.mesh import read_mesh_attrs
from nzcvm.models.model import ModelTree
from nzcvm.scripts import csn2019
from nzcvm.scripts.csn2019 import BLOCKS, KM_PER_DEGREE, Block, blend_weight

SPACING = 20.0
TO_UTM = Transformer.from_crs("EPSG:4326", csn2019.CHILE_CRS, always_xy=True)

# Two blocks 800 km wide and tall, 400 km of it overlapping. The bottom one is
# 2 degrees (about 190 km) further west, so each has a side inside the other.
TOP = Block((41, 41, 3), (-400.0, -400.0, -20.0), SPACING, -30.0, -69.0)
BOTTOM = Block((41, 41, 3), (-400.0, -400.0, -20.0), SPACING, -33.6, -71.0)


def _write_block(directory: Path, name: str, block: Block, vs: np.ndarray) -> None:
    """Write *block* with the given Vs (km/s) at its nodes, and Vp = 1.8 Vs."""
    (directory / name).mkdir()
    for wave, velocity in (("P", 1.8 * vs), ("S", vs)):
        header = csn2019.header_path(directory, name, wave)
        spacing = " ".join([f"{block.spacing}"] * 3)
        header.write_text(
            f"{' '.join(map(str, block.shape))} {' '.join(map(str, block.start))} "
            f"{spacing} SLOW_LEN FLOAT\n"
            f"TRANSFORM SIMPLE latOrig {block.latitude} longOrig {block.longitude} "
            "rotAngle 0.0\n"
        )
        (block.spacing / velocity).astype("<f4").tofile(header.with_suffix(".buf"))


def _convert(directory: Path, name: str, output: Path, *options: str) -> xr.Dataset:
    result = CliRunner().invoke(
        csn2019.app, [str(directory), name, str(output), *options]
    )
    assert result.exit_code == 0, result.output
    return xr.open_zarr(output)


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The last two blocks converted: Vs 3 km/s on top, 4 km/s underneath."""
    source = tmp_path_factory.mktemp("source")
    output = tmp_path_factory.mktemp("models")
    for name, block, vs in zip(BLOCKS[-2:], (TOP, BOTTOM), (3.0, 4.0), strict=True):
        _write_block(source, name, block, np.full(block.shape, vs))
    for name in BLOCKS[-2:]:
        _convert(source, name, output / f"csn2019_{name}.zarr")
    return output


def _vs(tree: ModelTree, lon: float, lat: float) -> float:
    x, y = TO_UTM.transform(lon, lat)
    quality = tree.query(x, y, 5000.0, 5000.0)
    assert quality is not None
    # The weight is linear within a cell, so one that an edge of the bottom block
    # cuts is slightly under 1 past the edge.
    assert quality.alpha == pytest.approx(1.0, abs=0.02)
    return quality.vs


def test_nodes_are_at_their_latitude_and_longitude(tmp_path: Path) -> None:
    """The frame is NonLinLoc's SIMPLE: x shrinks with the cosine of latitude."""
    x, y, z = np.meshgrid(*(TOP.axis(i) for i in range(3)), indexing="ij")
    vs = 3.0 + 1e-3 * x + 2e-5 * y + 5e-3 * z
    _write_block(tmp_path, BLOCKS[-1], TOP, vs)
    mesh = _convert(tmp_path, BLOCKS[-1], tmp_path / "out.zarr")

    lat = TOP.latitude + y / KM_PER_DEGREE
    lon = TOP.longitude + x / (KM_PER_DEGREE * np.cos(np.radians(lat)))
    easting, northing = TO_UTM.transform(lon, lat)
    expected = np.c_[
        easting.ravel(), northing.ravel(), 1000.0 * z.ravel(), 1000.0 * vs.ravel()
    ]
    nodes = np.c_[mesh.x, mesh.y, mesh.z, mesh.vs]

    def in_order(rows: np.ndarray) -> np.ndarray:
        # By depth, then Vs, which is different at every node of one depth.
        return rows[np.lexsort((rows[:, 3], rows[:, 2]))]

    # float32 holds a northing to 0.5 m.
    np.testing.assert_allclose(in_order(nodes), in_order(expected), atol=0.5)


def test_density_and_q_follow_the_velocities(models: Path) -> None:
    mesh = xr.open_zarr(models / f"csn2019_{BLOCKS[-1]}.zarr")
    np.testing.assert_allclose(mesh.vp, 7200.0, rtol=1e-6)
    np.testing.assert_allclose(mesh.qs, 200.0, rtol=1e-6)
    np.testing.assert_allclose(mesh.qp, 400.0, rtol=1e-6)
    # Brocher (2005), equation 1, at 7.2 km/s.
    vp = 7.2
    rho = 1.6612 * vp - 0.4721 * vp**2 + 0.0671 * vp**3 - 0.0043 * vp**4
    rho += 0.000106 * vp**5
    np.testing.assert_allclose(mesh.rho, 1000.0 * rho, rtol=1e-5)


def test_the_top_block_fades_into_the_bottom_one(models: Path) -> None:
    """Inside both blocks, the weight is the cosine taper in latitude."""
    tree = ModelTree.load_models(sorted(models.glob("*.zarr")))
    south = TOP.latitudes()[0]
    north = BOTTOM.latitudes()[-1]

    assert _vs(tree, -70.0, north + 0.5) == pytest.approx(3000.0)
    assert _vs(tree, -70.0, south - 0.5) == pytest.approx(4000.0)
    for t in (0.25, 0.5, 0.75):
        weight = (1.0 - np.cos(np.pi * t)) / 2.0
        vs = _vs(tree, -70.0, south + t * (north - south))
        assert vs == pytest.approx(4000.0 - 1000.0 * weight, abs=5.0)


@pytest.mark.parametrize("block,side", [(TOP, 0), (BOTTOM, -1)])
def test_no_step_at_a_side_inside_the_other_block(
    models: Path, block: Block, side: int
) -> None:
    """The top's west side and the bottom's east side, halfway up the overlap."""
    tree = ModelTree.load_models(sorted(models.glob("*.zarr")))
    lat = (TOP.latitudes()[0] + BOTTOM.latitudes()[-1]) / 2.0
    lon = block.longitude + block.axis(0)[side] / (
        KM_PER_DEGREE * np.cos(np.radians(lat))
    )
    west, east = _vs(tree, lon - 0.001, lat), _vs(tree, lon + 0.001, lat)
    # The latitude taper alone would step by 500 m/s here. What's left is the
    # change of weight across the one 20 km cell the edge cuts.
    assert west == pytest.approx(east, abs=20.0)


def test_weight_is_one_outside_the_bottom_block() -> None:
    weight = blend_weight(TOP, BOTTOM)
    assert weight.shape == TOP.shape[:2]
    assert weight.min() >= 0.0 and weight.max() <= 1.0
    assert (weight[:, TOP.latitudes() > BOTTOM.latitudes()[-1]] == 1.0).all()
    # The top block's east side is past the bottom block's.
    assert (weight[-1] == 1.0).all()


def test_the_top_block_has_the_higher_precedence(models: Path) -> None:
    top, bottom = (
        xr.open_zarr(models / f"csn2019_{name}.zarr") for name in BLOCKS[-2:]
    )
    assert (top.priority == 254).all()
    assert (bottom.priority == 255).all()
    assert (bottom.alpha == 1.0).all()


def test_a_model_loads_only_the_blocks_it_meets(models: Path) -> None:
    for name, block in zip(BLOCKS[-2:], (TOP, BOTTOM), strict=True):
        mesh = models / f"csn2019_{name}.zarr"
        footprint = shapely.from_wkb(read_mesh_attrs(mesh)["geometry"])
        assert footprint.is_valid
        nodes = xr.open_zarr(mesh)
        points = shapely.points(nodes.x.values, nodes.y.values)
        assert shapely.dwithin(footprint, points, 1.0).all()
        assert footprint.area == pytest.approx(8.0e5**2, rel=0.01)
        assert block.footprint(csn2019.CHILE_CRS).equals(footprint)

    x, y = TO_UTM.transform(-69.0, -27.0)
    pipeline = build_pipeline(
        shapely.Point(x, y).buffer(1000.0),
        [QueryLayerConfig(model_path=models, model_globs=["*.zarr"])],
    )
    assert isinstance(pipeline, QueryLayer)
    assert len(pipeline.model.inner.view()["models"]) == 1


def test_crs_option(tmp_path: Path) -> None:
    _write_block(tmp_path, BLOCKS[-1], TOP, np.full(TOP.shape, 3.0))
    mesh = _convert(tmp_path, BLOCKS[-1], tmp_path / "out.zarr", "--crs", "EPSG:32718")
    assert mesh.attrs["crs"] == "EPSG:32718"


def test_unknown_block_is_rejected(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        csn2019.app, [str(tmp_path), "0_8", str(tmp_path / "out.zarr")]
    )
    assert result.exit_code == typer.BadParameter.exit_code
    assert "No block '0_8'" in result.output


@pytest.mark.parametrize(
    "old,new,match",
    [
        ("SLOW_LEN", "VELOCITY", "SLOW_LEN grid"),
        ("rotAngle 0.0", "rotAngle 12.0", "unrotated"),
    ],
)
def test_other_nonlinloc_grids_are_rejected(
    tmp_path: Path, old: str, new: str, match: str
) -> None:
    _write_block(tmp_path, BLOCKS[-1], TOP, np.full(TOP.shape, 3.0))
    header = csn2019.header_path(tmp_path, BLOCKS[-1], "P")
    header.write_text(header.read_text().replace(old, new))
    with pytest.raises(ValueError, match=match):
        csn2019.read_block(tmp_path, BLOCKS[-1])


def test_different_p_and_s_grids_are_rejected(tmp_path: Path) -> None:
    _write_block(tmp_path, BLOCKS[-1], TOP, np.full(TOP.shape, 3.0))
    header = csn2019.header_path(tmp_path, BLOCKS[-1], "S")
    header.write_text(header.read_text().replace("latOrig -30.0", "latOrig -31.0"))
    with pytest.raises(ValueError, match="P and S grids differ"):
        csn2019.read_block(tmp_path, BLOCKS[-1])


def test_impossible_velocities_are_rejected(tmp_path: Path) -> None:
    _write_block(tmp_path, BLOCKS[-1], TOP, np.full(TOP.shape, 30.0))
    with pytest.raises(ValueError, match="km/s"):
        csn2019.read_block(tmp_path, BLOCKS[-1])
