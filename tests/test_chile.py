"""Tests for the surfaces that go with the tomography of Chile.

The sources here are small stand-ins for the real ones. The tomography is its
headers alone, with few nodes over the real blocks. The land is made up, and
the Vs30 grid is linear in longitude and latitude on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import shapely
import xarray as xr
from pyproj import Transformer
from typer.testing import CliRunner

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
#: A continent east of 71.5°W.
MAINLAND = shapely.box(-71.5, -60.0, -40.0, 0.0)
#: An islet off it, which a model's coastline leaves out.
ISLET = shapely.box(-73.0, -35.0, -72.99, -34.99)


@pytest.fixture
def made_up_land(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make :data:`MAINLAND` and :data:`ISLET` the land of the region the Vs30 reads."""
    region_geo = pytest.importorskip("region_geo")
    geopandas = pytest.importorskip("geopandas")
    path = tmp_path / "coastline.gpkg"
    land = {
        "name": ["", ""],
        "group": ["Mainland", "Small island"],
        "geometry": [MAINLAND, ISLET],
    }
    geopandas.GeoDataFrame(land, crs="EPSG:4326").to_file(path)
    region = region_geo.Region(chile.REGION, "Made-up land", path)
    monkeypatch.setitem(region_geo.regions.REGIONS, chile.REGION, region)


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


def test_water_takes_the_nearest_lands_vs30() -> None:
    land = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=bool)
    vs30 = np.array([[600, 600, 600, 600, 600, 300, 400, 600, 700]], dtype=np.float32)
    # The first land cell has the water's value, since the shorelines differ.
    # The 600 m/s well inland is the land's own.
    expected = [[300, 300, 300, 300, 300, 300, 400, 600, 700]]
    np.testing.assert_array_equal(chile.fill_water(vs30, land), expected)


def test_vs30_is_the_map_on_land_and_has_no_water(
    made_up_land: None, tomography: Path, tmp_path: Path
) -> None:
    rasterio = pytest.importorskip("rasterio")
    step = 0.25  # Coarser than the surface, or GDAL averages the map.
    lon = np.arange(-80.0 + step / 2, -58.0, step)
    lat = np.arange(-15.0 - step / 2, -50.0, -step)

    def field(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        return 400.0 + 10.0 * (lon + 70.0) + 5.0 * (lat + 30.0)

    values = field(*np.meshgrid(lon, lat)).astype(np.float32)
    values[:, lon < -71.5] = chile.WATER_VS30
    # The map has a value of its own on the islet.
    values[np.argmin(abs(lat + 34.995)), np.argmin(abs(lon + 72.995))] = 180.0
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
    _invoke("vs30", grid, tomography, output, "--spacing", 10000)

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
