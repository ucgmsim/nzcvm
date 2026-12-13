"""Build the coastline the coastline layer reads from region_geo's land polygons."""

from pathlib import Path
from typing import Annotated

import shapely
import typer
from pyproj import CRS

from nzcvm.coordinates import DEFAULT_CRS, crs_name, epsg_code
from nzcvm.layers.coastline import write_coastline
from nzcvm.scripts._crs import CRSOption
from nzcvm.scripts._extras import missing_extra

app = typer.Typer(help="Build a coastline from region_geo's land polygons.")

#: The smallest island (m^2) :func:`region_coastline` keeps by default. The
#: static New Zealand coastline that this tool replaced had no island under
#: 1 km^2. A smaller islet would turn the sea around it into coast for the
#: offshore and Ely layers.
MIN_ISLAND_AREA = 1.0e6


def region_coastline(
    crs: CRS | str = DEFAULT_CRS,
    region: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    min_area: float = MIN_ISLAND_AREA,
) -> shapely.Geometry:
    """The land of a region_geo region, projected into *crs*.

    Parameters
    ----------
    crs :
        Projected CRS of the land. It needs an EPSG code, which becomes the
        land's SRID.
    region :
        The region_geo region. Defaults to region_geo's own default, New
        Zealand, whose land is the LINZ 1:50k coastline without the Chatham
        and Kermadec Islands.
    bbox :
        ``(min_lon, min_lat, max_lon, max_lat)`` in WGS84 degrees to clip the
        land to, before it's projected.
    min_area :
        Leave out islands smaller than this, in square metres.

    Returns
    -------
    shapely.Geometry
        One geometry of the land, with the EPSG code of *crs* as its SRID,
        which :func:`~nzcvm.layers.coastline.write_coastline` records.

    Raises
    ------
    ImportError
        If region_geo isn't installed.
    ValueError
        If *crs* isn't exactly an EPSG CRS.
    """
    try:
        import region_geo
    except ImportError as err:
        raise missing_extra("region_geo", "coastline", "coastline") from err

    srid = epsg_code(crs)
    islands = region_geo.get_coastline(region, bbox=bbox, crs=crs_name(crs))
    land = shapely.union_all(islands.geometry.to_numpy())
    kept = [island for island in shapely.get_parts(land) if island.area >= min_area]
    return shapely.set_srid(shapely.multipolygons(kept), srid)


@app.command()
def main(
    output: Annotated[
        Path, typer.Argument(help="Output coastline, gzipped EWKB.", dir_okay=False)
    ],
    crs: CRSOption = DEFAULT_CRS,
    region: Annotated[
        str | None,
        typer.Option(help="region_geo region. Defaults to region_geo's, New Zealand."),
    ] = None,
    bbox: Annotated[
        tuple[float, float, float, float] | None,
        typer.Option(
            help="Clip the land to MIN_LON MIN_LAT MAX_LON MAX_LAT, in WGS84 degrees."
        ),
    ] = None,
    min_area: Annotated[
        float,
        typer.Option(min=0.0, help="Leave out islands smaller than this, in m^2."),
    ] = MIN_ISLAND_AREA,
) -> None:
    """Write the land of a region as the coastline a ``coastline`` layer reads."""
    write_coastline(output, region_coastline(crs, region, bbox, min_area))
