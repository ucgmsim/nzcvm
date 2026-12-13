"""The ``--crs`` option the data tools share."""

from typing import Annotated

import typer
from pyproj import CRS
from pyproj.exceptions import CRSError


def _projected_crs(value: str) -> str:
    """Reject a ``--crs`` that pyproj can't read, or that isn't projected."""
    try:
        crs = CRS(value)
    except CRSError as e:
        raise typer.BadParameter(f"Can't read the CRS {value!r}: {e}") from e
    if not crs.is_projected:
        raise typer.BadParameter(
            f"{value} ({crs.name}) isn't a projected CRS: data is stored in metres."
        )
    return value


#: A ``--crs`` option: the projected CRS a tool writes its output in, as
#: anything :class:`pyproj.CRS` reads. Pass the default,
#: :data:`~nzcvm.coordinates.DEFAULT_CRS`.
CRSOption = Annotated[
    str,
    typer.Option(
        help="Projected CRS to write the output in, such as EPSG:2193 (NZTM2000) "
        "or EPSG:32760 (UTM zone 60S). Velocity models built from it must use "
        "the same CRS.",
        callback=_projected_crs,
    ),
]
