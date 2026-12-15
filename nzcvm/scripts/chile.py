#!/usr/bin/env python3
"""Build the Vs30 that goes with the tomography of Chile.

It and the DEM cover the bounding box of the tomography's six blocks (see
:mod:`nzcvm.scripts.csn2019`) in one projected CRS. The ``extent`` command
prints that box, for ``gdalwarp`` to cut the DEM to.
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import scipy as sp
import shapely
import typer
from pyproj import CRS, Transformer

from nzcvm.models.mesh import (
    DEFAULT_STRUCTURED_ENCODING_SETTINGS,
    SURFACE_CHUNK_SIZE,
    surface_mesh,
)
from nzcvm.scripts import csn2019
from nzcvm.scripts._crs import CRSOption
from nzcvm.scripts._extras import missing_extra

#: ``(west, south, east, north)`` in degrees of the sources the Justfile
#: downloads. It holds the blocks' bounding box in UTM zones 18S and 19S.
SOURCE_BOUNDS = (-77.0, -47.0, -61.0, -17.0)

#: The region_geo region that says what is land. It has all the land around Chile.
REGION = "cl"

#: The Vs30 map's value over water (m/s).
WATER_VS30 = 600.0

app = typer.Typer(help="Build the Vs30 that goes with the tomography of Chile.")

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


@app.command()
def extent(
    directory: TomographyDirectory,
    spacing: Annotated[float, typer.Argument(help="Metres between nodes.", min=1.0)],
    crs: CRSOption = csn2019.CHILE_CRS,
) -> None:
    """Print the west, south, east and north of every block, in metres."""
    print(*block_bounds(directory, crs, spacing))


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
    try:
        import region_geo
    except ImportError as err:
        raise missing_extra("region_geo", "coastline", "chile vs30") from err

    west, south, east, north = block_bounds(directory, crs, spacing)
    with rasterio.open(grid) as source:
        window = from_bounds(*SOURCE_BOUNDS, source.transform)
        window = window.round_offsets().round_lengths()
        values = source.read(1, window=window)
        transform = source.window_transform(window)
    islands = region_geo.get_coastline(REGION, bbox=SOURCE_BOUNDS)
    # The coastline a model reads has no islands under 1 km², so they're sea here.
    islands = islands[islands["group"] != "Small island"]
    land = rasterio.features.rasterize(
        islands.geometry,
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
