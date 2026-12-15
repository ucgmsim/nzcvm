"""``nzcvm coastline`` builds a coastline the layer reads from region_geo's polygons.

region_geo carries its coastlines with it, so these work offline. They skip without the ``coastline`` extra.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyproj
import pytest
import shapely
from typer.testing import CliRunner

from nzcvm.config.layers.coastline import CoastlineConfig
from nzcvm.layers.coastline import CoastlineLayer, read_coastline
from nzcvm.scripts.coastline import MIN_ISLAND_AREA, region_coastline
from nzcvm.scripts.nzcvm_cli import app
from tests.conftest import Terminal

pytest.importorskip("region_geo")

#: UTM zone 59S, which covers Canterbury.
UTM = "EPSG:32759"
#: ``(min_lon, min_lat, max_lon, max_lat)`` around Christchurch, Banks
#: Peninsula and Pegasus Bay.
BBOX = (172.0, -44.0, 173.5, -43.0)
#: Cathedral Square, Christchurch, 8 km from the sea: longitude, latitude.
ON_LAND = (172.6362, -43.5309)
#: In Pegasus Bay, 30 km off the coast: longitude, latitude.
AT_SEA = (173.2, -43.3)


def test_main_writes_the_land_in_the_crs_with_its_srid(tmp_path: Path) -> None:
    output = tmp_path / "coastline.wkb.gz"
    result = CliRunner().invoke(
        app,
        ["coastline", "main", str(output), "--crs", UTM]
        + ["--bbox", *(str(bound) for bound in BBOX)],
    )
    assert result.exit_code == 0, result.output

    land = read_coastline(output)
    assert shapely.get_srid(land) == 32759
    # The land is where the box is, in UTM.
    to_utm = pyproj.Transformer.from_crs(4326, UTM, always_xy=True)
    box = shapely.box(*to_utm.transform_bounds(*BBOX))
    assert shapely.covers(shapely.buffer(box, 1.0), land)

    # And the layer reads it: negative distance on land, positive at sea.
    layer = CoastlineLayer(CoastlineConfig(coastline=output), box, Terminal())
    x, y = to_utm.transform(*np.transpose([ON_LAND, AT_SEA]))
    on_land, at_sea = layer.coastline.signed_distance(
        x.astype(np.float32), y.astype(np.float32)
    )
    assert on_land < -5000.0
    assert at_sea > 20000.0


def test_the_land_is_in_nztm_by_default() -> None:
    land = region_coastline(bbox=BBOX)
    assert shapely.get_srid(land) == 2193
    # NZTM eastings and northings of Canterbury, not degrees.
    min_x, min_y, max_x, max_y = land.bounds
    assert 1.4e6 < min_x < max_x < 1.7e6
    assert 5.1e6 < min_y < max_y < 5.3e6


def test_small_islands_are_left_out() -> None:
    land = region_coastline(bbox=BBOX)
    every_island = region_coastline(bbox=BBOX, min_area=0.0)
    areas = shapely.area(shapely.get_parts(land))
    assert (areas >= MIN_ISLAND_AREA).all()
    assert len(shapely.get_parts(every_island)) > len(areas)


def test_the_crs_needs_an_epsg_code() -> None:
    with pytest.raises(ValueError, match="EPSG code"):
        region_coastline("+proj=utm +zone=59 +south +ellps=GRS80", bbox=BBOX)


def test_chiles_land_has_no_coast_at_the_border() -> None:
    """The models of Chile go east of the Andes, so the land has to as well."""
    land = region_coastline("EPSG:32719", "cl", (-74.0, -36.0, -64.0, -30.0))
    to_utm = pyproj.Transformer.from_crs(4326, 32719, always_xy=True)
    # Santiago and Mendoza, either side of the Andes, and off Valparaíso.
    x, y = to_utm.transform([-70.65, -68.84, -72.5], [-33.45, -32.89, -33.0])
    assert shapely.contains_xy(land, x, y).tolist() == [True, True, False]
    assert land.covers(shapely.LineString(np.transpose([x[:2], y[:2]])))
