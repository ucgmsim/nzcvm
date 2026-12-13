"""Convert an HDF5 surface file into an upright surface on a projected grid."""

from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from pyproj import CRS

from nzcvm.coordinates import DEFAULT_CRS
from nzcvm.models.mesh import (
    DEFAULT_STRUCTURED_ENCODING_SETTINGS,
    SURFACE_CHUNK_SIZE,
    StructuredMesh,
    surface_mesh,
)
from nzcvm.models.surface import SurfaceGrid, median_spacing, read_surface_file
from nzcvm.scripts._crs import CRSOption

app = typer.Typer(
    help="Convert an HDF5 surface into an upright surface on a projected grid."
)


def resample_upright(
    name: str,
    grid: SurfaceGrid,
    spacing: float | None = None,
    crs: CRS | str = DEFAULT_CRS,
) -> StructuredMesh:
    """Sample *grid* on an upright grid in *crs* covering its footprint.

    Projecting a latitude/longitude grid curves it, so it can't
    sit on a regular grid as it stands. This lays an axis-aligned grid over the
    grid's bounding box and interpolates the grid bilinearly at each node.
    Nodes outside it take the nearest edge value.

    Parameters
    ----------
    name :
        Name of the surface.
    grid :
        Values on the source grid, projected into *crs*.
    spacing :
        Node spacing in metres. Defaults to the median spacing of the
        source nodes.
    crs :
        The projected CRS of *grid*, which the surface records.

    Returns
    -------
    StructuredMesh
        The resampled surface, indexed ``(y, x)`` by coordinates in *crs*.
    """
    x = np.asarray(grid.x, dtype=np.float64)
    y = np.asarray(grid.y, dtype=np.float64)
    if spacing is None:
        spacing = median_spacing(grid)
    origin = (x.min(), y.min())
    node_x = origin[0] + spacing * np.arange(
        int(np.ceil((x.max() - origin[0]) / spacing)) + 1
    )
    node_y = origin[1] + spacing * np.arange(
        int(np.ceil((y.max() - origin[1]) / spacing)) + 1
    )
    grid_x, grid_y = np.meshgrid(node_x, node_y)
    # Nodes past the source's curved edge take the nearest edge value, as
    # the source grid would extrapolate them, rather than NaN.
    values, _ = grid(grid_x.ravel(), grid_y.ravel(), clamp=True)
    return surface_mesh(
        name,
        values.reshape(grid_x.shape).astype(np.float32),
        node_x,
        node_y,
        crs=crs,
    )


def _positive_spacing(spacing: float | None) -> float | None:
    """Reject a zero or negative ``--spacing``, which has no grid."""
    if spacing is not None and spacing <= 0.0:
        raise typer.BadParameter(f"{spacing} is not positive.")
    return spacing


@app.command()
def convert(
    surface: Annotated[
        Path,
        typer.Argument(
            help="Input HDF5 surface file.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    output: Annotated[Path, typer.Argument(help="Output surface path (.zarr).")],
    scalar_key: str = "elevation",
    flip: bool = True,
    spacing: Annotated[
        float | None,
        typer.Option(
            help="Grid spacing in metres. Defaults to the source's median spacing.",
            callback=_positive_spacing,
        ),
    ] = None,
    crs: CRSOption = DEFAULT_CRS,
) -> None:
    """Entry point for the conversion."""
    grid = read_surface_file(surface, scalar_key, flip, crs=crs)
    surface_mesh = resample_upright(surface.stem, grid, spacing, crs).chunk(
        {"y": SURFACE_CHUNK_SIZE, "x": SURFACE_CHUNK_SIZE}
    )
    surface_mesh.to_zarr(
        output, encoding=DEFAULT_STRUCTURED_ENCODING_SETTINGS, mode="w"
    )


if __name__ == "__main__":
    app()
