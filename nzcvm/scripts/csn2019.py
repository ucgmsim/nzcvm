#!/usr/bin/env python3
"""Convert the CSN 2019 tomography of Chile to tetrahedral meshes.

The tomography (Potin et al. 2024, https://doi.org/10.5281/zenodo.13146424) is
six blocks from 18 S to 46 S, each overlapping the next by about 4 degrees of
latitude. Each block becomes one mesh. The northern of two neighbours is on top,
and its ``alpha`` fades it into the southern one (see :func:`blend_weight`).

The release has Vp and Vs only. Density follows Vp by Brocher (2005), and Q
follows Vs as in every tomography without its own (Qs = 50 Vs in km/s, Qp = 2 Qs).
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import shapely
import typer
from pyproj import CRS, Transformer

from nzcvm.coordinates import scale
from nzcvm.ely_taper import BROCHER_DENSITY_COEFFS
from nzcvm.models.mesh import mesh_encoding
from nzcvm.scripts._crs import CRSOption
from nzcvm.scripts.convert_tomography import TomographyModel, data_frame_to_mesh

#: Every block, from the top one down. A name is the block's rough latitudes (S).
BLOCKS = ("18_26", "22_30", "26_34", "30_38", "34_42", "38_46")

#: Priority of the bottom block, the lowest there is.
BOTTOM_PRIORITY = 255

#: UTM zone 19S. The blocks span zones 18 to 20, and a mesh has one CRS. In this
#: one the scale is within 0.4 % of 1 everywhere in every block, against 1.3 %
#: in zone 18S.
CHILE_CRS = "EPSG:32719"

#: Kilometres in a degree of latitude, NonLinLoc's ``DEG2KM``.
KM_PER_DEGREE = math.radians(1.0) * 6371.0

#: Width (km) of the fade at a block's east and west edges.
SIDE_FADE_KM = 100.0


@dataclass(frozen=True)
class Block:
    """The grid of one block, from a NonLinLoc header with a ``TRANSFORM SIMPLE``.

    The axes are x (east), y (north) and z (depth below sea level), in km from
    an origin at sea level.
    """

    shape: tuple[int, int, int]
    #: Position of the first node.
    start: tuple[float, float, float]
    spacing: float
    latitude: float
    longitude: float

    @classmethod
    def read(cls, header: Path) -> "Block":
        """Read a header.

        Parameters
        ----------
        header :
            The ``.hdr`` file.

        Returns
        -------
        Block
            The grid it describes.

        Raises
        ------
        ValueError
            If it isn't an unrotated cubic grid of slowness times length.
        """
        grid, transform = header.read_text().strip().splitlines()[:2]
        nx, ny, nz, x, y, z, dx, dy, dz, *kind = grid.split()
        if not (dx == dy == dz and kind == ["SLOW_LEN", "FLOAT"]):
            raise ValueError(f"{header} isn't a cubic FLOAT SLOW_LEN grid: {grid}")
        _, projection, *pairs = transform.split()
        origin = dict(zip(pairs[::2], map(float, pairs[1::2]), strict=True))
        if projection != "SIMPLE" or origin["rotAngle"] != 0.0:
            raise ValueError(f"{header} isn't an unrotated SIMPLE grid: {transform}")
        return cls(
            shape=(int(nx), int(ny), int(nz)),
            start=(float(x), float(y), float(z)),
            spacing=float(dx),
            latitude=origin["latOrig"],
            longitude=origin["longOrig"],
        )

    @property
    def crs(self) -> CRS:
        """The CRS of the block's x and y, in metres.

        NonLinLoc's ``SIMPLE`` transform is ``x = (lon - lon0) k cos(lat)`` and
        ``y = (lat - lat0) k``, with k the length of a degree. That's a
        sinusoidal projection of a sphere. The sphere has no datum, so PROJ
        takes its latitudes and longitudes as WGS84's, as NonLinLoc does.
        """
        radius = math.degrees(KM_PER_DEGREE) * 1000.0
        false_northing = -self.latitude * KM_PER_DEGREE * 1000.0
        return CRS.from_proj4(
            f"+proj=sinu +lon_0={self.longitude} +R={radius!r} "
            f"+y_0={false_northing!r} +units=m +no_defs"
        )

    def axis(self, i: int) -> np.ndarray:
        """Node positions along axis *i*, in km."""
        return self.start[i] + self.spacing * np.arange(self.shape[i])

    def latitudes(self) -> np.ndarray:
        """Latitude of each row of nodes, south to north."""
        return self.latitude + self.axis(1) / KM_PER_DEGREE

    def footprint(self, crs: CRS | str) -> shapely.Polygon:
        """The block's outline in *crs*, through every node on its edge."""
        x, y = self.axis(0) * 1000.0, self.axis(1) * 1000.0
        # Anticlockwise from the south-west corner.
        edge_x = np.r_[x, np.full_like(y, x[-1]), x[::-1], np.full_like(y, x[0])]
        edge_y = np.r_[np.full_like(x, y[0]), y, np.full_like(x, y[-1]), y[::-1]]
        to_crs = Transformer.from_crs(self.crs, crs, always_xy=True)
        return shapely.Polygon(np.column_stack(to_crs.transform(edge_x, edge_y)))


def _cosine_taper(t: np.ndarray) -> np.ndarray:
    """Rise from 0 at ``t = 0`` to 1 at ``t = 1``, and hold those values outside."""
    return (1.0 - np.cos(np.pi * np.clip(t, 0.0, 1.0))) / 2.0


def blend_weight(top: Block, bottom: Block) -> np.ndarray:
    """Weight of *top* where it lies over *bottom*, its neighbour to the south.

    Across the overlap the weight is a cosine taper in latitude (Ajala and
    Persaud 2021, https://doi.org/10.1029/2021JB021915), from 1 at the bottom
    block's north edge to 0 at the top block's south edge.

    Neighbours don't share their east and west edges, so on its own that
    taper leaves a step in velocity along each side of one block that's
    inside the other. So each block also fades over the :data:`SIDE_FADE_KM`
    inside its own sides, and the two weights are scaled to sum to 1.
    Outside the bottom block the weight is 1.

    Parameters
    ----------
    top :
        The northern block.
    bottom :
        The southern block.

    Returns
    -------
    numpy.ndarray
        The weight at the top block's ``(x, y)`` nodes.
    """
    latitude = top.latitudes()
    south, north = latitude[0], bottom.latitudes()[-1]
    taper = _cosine_taper((latitude - south) / (north - south))

    x = top.axis(0)[:, np.newaxis]
    # The same nodes in the bottom block's frame.
    km_per_degree = KM_PER_DEGREE * np.cos(np.radians(latitude))
    bottom_x = x + (top.longitude - bottom.longitude) * km_per_degree

    def side_fade(block: Block, x: np.ndarray) -> np.ndarray:
        west, east = block.axis(0)[[0, -1]]
        return _cosine_taper(np.minimum(x - west, east - x) / SIDE_FADE_KM)

    top_weight = taper * side_fade(top, x)
    bottom_weight = (1.0 - taper) * side_fade(bottom, bottom_x)
    return np.divide(
        top_weight,
        top_weight + bottom_weight,
        out=np.ones_like(bottom_weight),
        where=bottom_weight > 0.0,
    )


def header_path(directory: Path, name: str, wave: str) -> Path:
    return directory / name / f"CHILE_{name}-s4_Simple.{wave}.mod.hdr"


def read_velocity(header: Path, block: Block) -> np.ndarray:
    """Read the velocities (km/s) beside *header*.

    Parameters
    ----------
    header :
        The ``.hdr`` file. Its ``.buf`` holds spacing over velocity at each
        node, with x slowest and z fastest.
    block :
        The grid the header describes.

    Returns
    -------
    numpy.ndarray
        Velocity at the ``(x, y, z)`` nodes.

    Raises
    ------
    ValueError
        If a velocity isn't one a rock can have.
    """
    slow_len = np.fromfile(header.with_suffix(".buf"), dtype="<f4")
    velocity = block.spacing / slow_len.reshape(block.shape)
    if not np.all((velocity > 0.3) & (velocity < 10.0)):
        raise ValueError(
            f"{header} has velocities of {velocity.min()} to {velocity.max()} km/s."
        )
    return velocity


def read_block(directory: Path, name: str) -> tuple[Block, pd.DataFrame]:
    """Read one block as a tomography table.

    Parameters
    ----------
    directory :
        The unpacked Zenodo archive.
    name :
        The block, one of :data:`BLOCKS`.

    Returns
    -------
    tuple of Block and pandas.DataFrame
        The grid, and a row for each node: position (km), velocities (km/s),
        density (g/cm³) and, for all but the bottom block, ``alpha``.

    Raises
    ------
    ValueError
        If the P and S grids differ.
    """
    headers = {wave: header_path(directory, name, wave) for wave in "PS"}
    block = Block.read(headers["P"])
    if Block.read(headers["S"]) != block:
        raise ValueError(f"Block {name}'s P and S grids differ.")

    x, y, z = np.meshgrid(*(block.axis(i) for i in range(3)), indexing="ij")
    table = pd.DataFrame(
        {
            "x": x.ravel(),
            "y": y.ravel(),
            "z": z.ravel(),
            "vp": read_velocity(headers["P"], block).ravel(),
            "vs": read_velocity(headers["S"], block).ravel(),
        }
    )
    vp = table["vp"].to_numpy(dtype=np.float64) * 1000.0
    table["rho"] = np.polyval(BROCHER_DENSITY_COEFFS.astype(np.float64), vp) / 1000.0

    below = BLOCKS[BLOCKS.index(name) + 1 :]
    if below:
        weight = blend_weight(block, Block.read(header_path(directory, below[0], "P")))
        table["alpha"] = np.repeat(weight.ravel(), block.shape[2])
    return block, table


def _known_block(name: str) -> str:
    """Reject a block that :data:`BLOCKS` doesn't have."""
    if name not in BLOCKS:
        raise typer.BadParameter(f"No block {name!r}. Blocks: {', '.join(BLOCKS)}.")
    return name


app = typer.Typer(help="Convert a block of the CSN 2019 tomography of Chile.")


@app.command()
def main(
    directory: Annotated[
        Path,
        typer.Argument(
            help="Unpacked Zenodo archive, with a directory for each block.",
            exists=True,
            file_okay=False,
        ),
    ],
    name: Annotated[
        str,
        typer.Argument(
            help=f"Block to convert: {', '.join(BLOCKS)}.", callback=_known_block
        ),
    ],
    output: Annotated[Path, typer.Argument(help="Output path for the mesh (zarr).")],
    crs: CRSOption = CHILE_CRS,
) -> None:
    """Convert a block of the CSN 2019 tomography of Chile to a zarr mesh.

    Build every block a velocity model touches: where two overlap, the top one
    is partly transparent.
    """
    block, table = read_block(directory, name)
    model = TomographyModel(
        latitude="latitude",
        longitude="longitude",
        x="x",
        y="y",
        z="z",
        rho="rho",
        vp="vp",
        vs="vs",
        affine_inverse=scale(1 / 1000.0, 1 / 1000.0, 1 / 1000.0),
        crs=block.crs,
    )
    mesh = data_frame_to_mesh(
        output.stem,
        table,
        model,
        crs,
        priority=BOTTOM_PRIORITY - (len(BLOCKS) - 1 - BLOCKS.index(name)),
        geometry=block.footprint(crs),
    )
    mesh.to_zarr(output, mode="w", encoding=mesh_encoding(mesh))


if __name__ == "__main__":
    app()
