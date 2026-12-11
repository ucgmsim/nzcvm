from pathlib import Path
from typing import Annotated

import dask
import numpy as np
import typer
import xarray as xr
from pyproj import CRS

from nzcvm.coordinates import DEFAULT_CRS
from nzcvm.models.mesh import (
    DEFAULT_STRUCTURED_ENCODING_SETTINGS,
    SURFACE_CHUNK_SIZE,
    StructuredMesh,
    surface_mesh,
)
from nzcvm.scripts._extras import missing_extra

app = typer.Typer()

#: Raster block read at once, in pixels along each axis.
READ_CHUNK_SIZE = 4096


def _valid_span(valid: xr.DataArray) -> slice:
    """The span from the first to the last True entry of 1-D *valid*."""
    index = np.flatnonzero(valid.values)
    return slice(index[0], index[-1] + 1)


def convert_tiff(
    name: str,
    tiff_model: xr.DataArray,
    downsample: int,
    flip: bool = False,
    crs: CRS | str = DEFAULT_CRS,
) -> StructuredMesh:
    """Turn a north-up raster into an upright surface.

    The result stays as lazy as *tiff_model*. A chunked raster streams
    through to the output without loading whole.

    Parameters
    ----------
    name :
        Name of the surface.
    tiff_model :
        Raster with 1-D ``x`` and ``y`` pixel-centre coordinates in *crs*.
    downsample :
        Average whole blocks of this many pixels along each axis, dropping
        a partial block at the far edge.
    flip :
        Negate the values, turning elevation (up) into depth (down).
    crs :
        The projected CRS of the raster, which the surface records.

    Returns
    -------
    StructuredMesh
        The surface, indexed ``(y, x)`` by the raster's coordinates.
    """
    # Crop to the bounding box of the data. Dropping every all-NaN row or
    # column instead would leave gaps in the coordinates wherever no-data
    # rows sit inside the raster, and the grid would no longer be uniform.
    valid = tiff_model.notnull()
    rows, columns = dask.compute(valid.any("x"), valid.any("y"))
    clipped = tiff_model.isel(x=_valid_span(columns), y=_valid_span(rows))
    if downsample > 1:
        clipped = clipped.coarsen(x=downsample, y=downsample, boundary="trim").mean()
    z = clipped.transpose("y", "x").astype(np.float32)
    return surface_mesh(
        name, -z.data if flip else z.data, z.x.values, z.y.values, crs=crs
    )


def raster_crs(raster: xr.Dataset) -> CRS:
    """The projected CRS of *raster*, as rioxarray reads it.

    Parameters
    ----------
    raster :
        A raster opened with rioxarray.

    Returns
    -------
    CRS
        The raster's CRS.

    Raises
    ------
    ValueError
        If the raster has no CRS, or its CRS isn't projected.
    """
    if raster.rio.crs is None:
        raise ValueError(
            "The raster has no CRS. Assign it one first, as with gdal_edit.py -a_srs."
        )
    crs = CRS(raster.rio.crs)
    if not crs.is_projected:
        raise ValueError(
            f"The raster is in {crs.name}, which isn't projected. Warp it into a "
            "projected CRS first, as with gdalwarp -t_srs."
        )
    return crs


@app.command()
def main(
    tiff_path: Path,
    band: int,
    output_path: Path,
    downsample: Annotated[
        int, typer.Option(min=1, help="Average blocks of this many pixels.")
    ] = 1,
    flip: Annotated[
        bool, typer.Option(help="Negate the values, as for elevation to depth.")
    ] = False,
) -> None:
    try:
        # Imported for its side effect: it registers xarray's "rasterio" engine.
        import rioxarray  # noqa: F401
    except ImportError as err:
        raise missing_extra("rioxarray", "raster", "convert-tiff") from err

    chunk = READ_CHUNK_SIZE * downsample
    dset = xr.open_dataset(
        tiff_path, engine="rasterio", chunks={"x": chunk, "y": chunk}
    )
    surface = convert_tiff(
        output_path.stem,
        dset["band_data"].sel(band=band),
        downsample,
        flip,
        raster_crs(dset),
    )
    surface = surface.chunk({"y": SURFACE_CHUNK_SIZE, "x": SURFACE_CHUNK_SIZE})
    surface.to_zarr(
        output_path, encoding=DEFAULT_STRUCTURED_ENCODING_SETTINGS, mode="w"
    )


if __name__ == "__main__":
    app()
