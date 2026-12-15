"""Tests for the surfaces that go with the tomography of Chile.

The sources here are small stand-ins for the real ones. The tomography is its
headers alone, with few nodes over the real blocks. The shoreline is made up,
and the Vs30 grid is linear in longitude and latitude on land.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import shapely
import xarray as xr
from pyproj import Transformer
from typer.testing import CliRunner

from nzcvm.layers.coastline import read_coastline
from nzcvm.scripts import chile, csn2019

UTM = csn2019.CHILE_CRS
TO_UTM = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)

#: Origin latitude and longitude of each real block, in order.
ORIGINS = (
    (-21.59, -68.0),
    (-26.0, -68.36),
    (-30.09, -69.06),
    (-34.01, -70.52),
    (-38.0, -71.21),
    (-41.97, -72.25),
)
#: A continent east of 71.5°W, which the sources cut.
MAINLAND = shapely.box(-71.5, -60.0, -40.0, 0.0)
#: An island of about 90 km², and one of about 0.01 km².
ISLANDS = [
    shapely.box(-74.1, -40.1, -74.0, -40.0),
    shapely.box(-75, -35, -74.999, -34.999),
]


def _reply(path: Path, land: list[shapely.Geometry], **properties: object) -> Path:
    """Write *land* as the feature service replies with it."""
    features = [
        {"type": "Feature", "geometry": json.loads(shapely.to_geojson(part))}
        for part in land
    ]
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": features,
                "properties": properties,
            }
        )
    )
    return path


@pytest.fixture
def shorelines(tmp_path: Path) -> list[Path]:
    return [
        _reply(tmp_path / "islands.geojson", ISLANDS),
        _reply(tmp_path / "mainlands.geojson", [MAINLAND]),
    ]


@pytest.fixture
def tomography(tmp_path: Path) -> Path:
    """The headers of six blocks, 600 km wide and 800 km tall."""
    directory = tmp_path / "tomography"
    for name, (latitude, longitude) in zip(csn2019.BLOCKS, ORIGINS, strict=True):
        header = csn2019.header_path(directory, name, "P")
        header.parent.mkdir(parents=True)
        header.write_text(
            "7 9 3 -300.0 -400.0 -8.0 100.0 100.0 100.0 SLOW_LEN FLOAT\n"
            f"TRANSFORM SIMPLE latOrig {latitude} longOrig {longitude} rotAngle 0.0\n"
        )
    return directory


def _invoke(*args: object) -> str:
    result = CliRunner().invoke(chile.app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return result.output


def test_extent_holds_every_block_on_whole_spacings(tomography: Path) -> None:
    bounds = [float(bound) for bound in _invoke("extent", tomography, 90).split()]
    assert all(bound % 90.0 == 0.0 for bound in bounds)
    footprints = [
        csn2019.Block.read(csn2019.header_path(tomography, name, "P")).footprint(UTM)
        for name in csn2019.BLOCKS
    ]
    box = shapely.box(*bounds)
    assert all(box.contains(footprint) for footprint in footprints)
    np.testing.assert_allclose(bounds, shapely.total_bounds(footprints), atol=90.0)


def test_extent_outside_the_sources_is_rejected(
    tomography: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chile, "SOURCE_BOUNDS", (-74.0, -47.0, -61.0, -17.0))
    with pytest.raises(ValueError, match="outside"):
        chile.block_bounds(tomography, UTM, 90.0)


def test_coastline_keeps_the_mainland_and_large_islands(
    shorelines: list[Path], tmp_path: Path
) -> None:
    output = tmp_path / "coastline.wkb.gz"
    _invoke("coastline", *shorelines, output)

    land = read_coastline(output)
    assert shapely.get_srid(land) == 32719
    assert len(shapely.get_parts(land)) == 2
    for lon, lat, on_land in (
        (-71, -33, True),
        (-72, -33, False),
        (-74.05, -40.05, True),
    ):
        assert land.contains(shapely.Point(TO_UTM.transform(lon, lat))) == on_land
    # The cut through the continent isn't coast, so it's outside the sources.
    edge = land.boundary.distance(shapely.Point(TO_UTM.transform(-61.0, -33.0)))
    assert edge > 50e3


def test_an_incomplete_shoreline_is_rejected(tmp_path: Path) -> None:
    cut = _reply(tmp_path / "cut.geojson", ISLANDS, exceededTransferLimit=True)
    with pytest.raises(ValueError, match="cut short at 2"):
        chile.read_land([cut])


def test_an_error_reply_is_rejected(tmp_path: Path) -> None:
    error = tmp_path / "error.geojson"
    error.write_text('{"error": {"code": 500, "message": "Timed out"}}')
    with pytest.raises(ValueError, match="Timed out"):
        chile.read_land([error])


def test_water_takes_the_nearest_lands_vs30() -> None:
    land = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=bool)
    vs30 = np.array([[600, 600, 600, 600, 600, 300, 400, 600, 700]], dtype=np.float32)
    # The first land cell has the water's value, since the shorelines differ.
    # The 600 m/s well inland is the land's own.
    expected = [[300, 300, 300, 300, 300, 300, 400, 600, 700]]
    np.testing.assert_array_equal(chile.fill_water(vs30, land), expected)


def test_vs30_is_the_map_on_land_and_has_no_water(
    shorelines: list[Path], tomography: Path, tmp_path: Path
) -> None:
    rasterio = pytest.importorskip("rasterio")
    step = 0.25  # Coarser than the surface, or GDAL averages the map.
    lon = np.arange(-80.0 + step / 2, -58.0, step)
    lat = np.arange(-15.0 - step / 2, -50.0, -step)

    def field(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        return 400.0 + 10.0 * (lon + 70.0) + 5.0 * (lat + 30.0)

    values = field(*np.meshgrid(lon, lat)).astype(np.float32)
    values[:, lon < -71.5] = chile.WATER_VS30
    grid = tmp_path / "vs30.tif"
    with rasterio.open(
        grid,
        "w",
        driver="GTiff",
        width=len(lon),
        height=len(lat),
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=rasterio.transform.from_origin(-80.0, -15.0, step, step),
    ) as raster:
        raster.write(values, 1)

    output = tmp_path / "vs30.zarr"
    _invoke("vs30", grid, tomography, *shorelines, output, "--spacing", 10000)

    surface = xr.open_zarr(output)
    assert surface.attrs["crs"] == UTM
    x, y = np.meshgrid(surface.x, surface.y)
    west, south, east, north = chile.block_bounds(tomography, UTM, 10000.0)
    assert (x.min(), x.max()) == (west + 5000.0, east - 5000.0)
    assert (y.min(), y.max()) == (south + 5000.0, north - 5000.0)

    node_lon, node_lat = TO_UTM.transform(x, y, direction="INVERSE")
    vs30 = surface.z.to_numpy()
    inland = node_lon > -71.5 + 2 * step
    # Bilinear interpolation is exact on a linear map.
    np.testing.assert_allclose(
        vs30[inland], field(node_lon, node_lat)[inland], atol=0.01
    )
    # Off the coast it stays at the coast's value, not the water's.
    offshore = (node_lon < -71.5 - step) & (node_lon > -73.5)
    coast = field(np.array(-71.5), node_lat)
    np.testing.assert_allclose(vs30[offshore], coast[offshore], atol=12.0)
