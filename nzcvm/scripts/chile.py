#!/usr/bin/env python3
"""Build the Vs30 and the coastline that go with the tomography of Chile.

Every surface covers the bounding box of the tomography's six blocks (see
:mod:`nzcvm.scripts.csn2019`) in one projected CRS. The ``extent`` command
prints that box, for ``gdalwarp`` to cut the DEM to.
"""

import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import scipy as sp
import shapely
import typer
from pyproj import CRS, Transformer

from nzcvm.coordinates import epsg_code
from nzcvm.layers.coastline import write_coastline
from nzcvm.models.mesh import (
    DEFAULT_STRUCTURED_ENCODING_SETTINGS,
    SURFACE_CHUNK_SIZE,
    surface_mesh,
)
from nzcvm.scripts import csn2019
from nzcvm.scripts._crs import CRSOption
from nzcvm.scripts._extras import missing_extra
from nzcvm.scripts.coastline import MIN_ISLAND_AREA

#: ``(west, south, east, north)`` in degrees of the sources the Justfile
#: downloads. It holds the blocks' bounding box in UTM zones 18S and 19S.
SOURCE_BOUNDS = (-77.0, -47.0, -61.0, -17.0)

#: Degrees of land kept outside :data:`SOURCE_BOUNDS`. The edge of the cut
#: counts as coast, so it has to be away from every model.
COASTLINE_MARGIN = 1.0

#: The Vs30 map's value over water (m/s).
WATER_VS30 = 600.0

app = typer.Typer(help="Build the surfaces that go with the tomography of Chile.")

TomographyDirectory = Annotated[
    Path,
    typer.Argument(
        help="Unpacked Zenodo archive of the tomography.", exists=True, file_okay=False
    ),
]


def block_bounds(
    directory: Path, crs: CRS | str, spacing: float
) -> tuple[float, float, float, float]:
    """The bounding box of every tomography block, on multiples of *spacing*.

    Parameters
    ----------
    directory :
        The unpacked Zenodo archive of the tomography.
    crs :
        The projected CRS of the box.
    spacing :
        Metres between the nodes of the surface that fills it.

    Returns
    -------
    tuple of float
        ``(west, south, east, north)`` in *crs*.

    Raises
    ------
    ValueError
        If the box isn't inside :data:`SOURCE_BOUNDS`. The DEM would be 0 m
        there, as it is at sea.
    """
    footprints = [
        csn2019.Block.read(csn2019.header_path(directory, name, "P")).footprint(crs)
        for name in csn2019.BLOCKS
    ]
    west, south, east, north = shapely.total_bounds(footprints) / spacing
    box = (
        float(np.floor(west) * spacing),
        float(np.floor(south) * spacing),
        float(np.ceil(east) * spacing),
        float(np.ceil(north) * spacing),
    )
    to_degrees = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    degrees = to_degrees.transform_bounds(*box, densify_pts=100)
    if not shapely.box(*SOURCE_BOUNDS).contains(shapely.box(*degrees)):
        raise ValueError(
            f"In {CRS(crs).to_string()} the blocks' bounding box is {degrees} in "
            f"degrees, outside the {SOURCE_BOUNDS} the sources cover."
        )
    return box


def read_land(shorelines: list[Path]) -> shapely.Geometry:
    """Read land polygons in degrees, cut to just outside the sources.

    Parameters
    ----------
    shorelines :
        GeoJSON replies of the Global Islands feature service.

    Returns
    -------
    shapely.Geometry
        The land, in WGS84 longitude and latitude.

    Raises
    ------
    ValueError
        If a reply has no features, or the service cut it short.
    """
    west, south, east, north = SOURCE_BOUNDS
    margin = COASTLINE_MARGIN
    box = shapely.box(west - margin, south - margin, east + margin, north + margin)
    land = []
    for path in shorelines:
        reply: dict[str, Any] = json.loads(path.read_text())
        # An error comes as JSON too, with HTTP status 200.
        if not reply.get("features"):
            raise ValueError(f"{path} has no features: {str(reply)[:200]}")
        if any(
            part.get("exceededTransferLimit")
            for part in (reply, reply.get("properties") or {})
        ):
            raise ValueError(f"{path} is cut short at {len(reply['features'])}.")
        land += [
            shapely.from_geojson(json.dumps(feature["geometry"]))
            for feature in reply["features"]
        ]
    # Simplifying the shoreline can make a ring cross itself.
    return shapely.intersection(shapely.union_all(shapely.make_valid(land)), box)


@app.command()
def extent(
    directory: TomographyDirectory,
    spacing: Annotated[float, typer.Argument(help="Metres between nodes.", min=1.0)],
    crs: CRSOption = csn2019.CHILE_CRS,
) -> None:
    """Print the west, south, east and north of every block, in metres."""
    print(*block_bounds(directory, crs, spacing))


@app.command()
def coastline(
    shorelines: Annotated[
        list[Path],
        typer.Argument(help="GeoJSON land polygons, in degrees.", exists=True),
    ],
    output: Annotated[Path, typer.Argument(help="Output coastline, gzipped EWKB.")],
    crs: CRSOption = csn2019.CHILE_CRS,
) -> None:
    """Write the coastline a ``coastline`` layer reads.

    As for New Zealand, it leaves out islands under 1 km².
    """
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    land = shapely.transform(
        read_land(shorelines), lambda x, y: to_crs.transform(x, y), interleaved=False
    )
    kept = [part for part in shapely.get_parts(land) if part.area >= MIN_ISLAND_AREA]
    write_coastline(
        output, shapely.set_srid(shapely.multipolygons(kept), epsg_code(crs))
    )


def fill_water(vs30: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Give every water cell the Vs30 of the nearest land cell.

    The map has one value over all water. Interpolating next to it would pull
    the coast's Vs30 towards that value.

    Parameters
    ----------
    vs30 :
        The map, ``(y, x)``.
    land :
        Whether each cell touches land.

    Returns
    -------
    numpy.ndarray
        The map with no water in it.
    """
    # The map's shoreline isn't quite the land's, so cells with the water's
    # value within two cells of the sea are water too. Further inland, it's a
    # Vs30 like any other.
    near_sea = sp.ndimage.binary_dilation(~land, iterations=2)
    water = ~land | ((vs30 == WATER_VS30) & near_sea)
    nearest = sp.ndimage.distance_transform_edt(
        water, return_distances=False, return_indices=True
    )
    return vs30[tuple(nearest)]


@app.command()
def vs30(
    grid: Annotated[
        Path, typer.Argument(help="USGS global Vs30 grid, in degrees.", exists=True)
    ],
    directory: TomographyDirectory,
    shorelines: Annotated[
        list[Path],
        typer.Argument(help="GeoJSON land polygons, in degrees.", exists=True),
    ],
    output: Annotated[Path, typer.Argument(help="Output surface (zarr).")],
    spacing: Annotated[
        float, typer.Option(help="Metres between nodes.", min=1.0)
    ] = 500.0,
    crs: CRSOption = csn2019.CHILE_CRS,
) -> None:
    """Write the part of the global Vs30 map under the tomography as a surface."""
    try:
        import rasterio
        import rasterio.features
        from rasterio.enums import Resampling
        from rasterio.transform import from_origin
        from rasterio.warp import reproject
        from rasterio.windows import from_bounds
    except ImportError as err:
        raise missing_extra("rasterio", "raster", "chile vs30") from err

    west, south, east, north = block_bounds(directory, crs, spacing)
    with rasterio.open(grid) as source:
        window = from_bounds(*SOURCE_BOUNDS, source.transform)
        window = window.round_offsets().round_lengths()
        values = source.read(1, window=window)
        transform = source.window_transform(window)
    land = rasterio.features.rasterize(
        [read_land(shorelines)],
        out_shape=values.shape,
        transform=transform,
        all_touched=True,
    )

    shape = (round((north - south) / spacing), round((east - west) / spacing))
    z = np.full(shape, np.nan, dtype=np.float32)
    reproject(
        fill_water(values, land.astype(bool)),
        z,
        src_transform=transform,
        src_crs="EPSG:4326",
        dst_transform=from_origin(west, north, spacing, spacing),
        dst_crs=crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
        # GDAL otherwise places nodes up to an eighth of a source cell off.
        tolerance=0.0,
    )
    if not np.isfinite(z).all():
        raise ValueError(f"{np.sum(~np.isfinite(z))} nodes have no Vs30.")
    surface = surface_mesh(
        output.stem,
        z,
        west + spacing * (np.arange(shape[1]) + 0.5),
        north - spacing * (np.arange(shape[0]) + 0.5),
        crs=crs,
    )
    surface.chunk({"y": SURFACE_CHUNK_SIZE, "x": SURFACE_CHUNK_SIZE}).to_zarr(
        output, encoding=DEFAULT_STRUCTURED_ENCODING_SETTINGS, mode="w"
    )


if __name__ == "__main__":
    app()
