import functools
import warnings
from dataclasses import dataclass, field

import pyproj
from mashumaro import field_options
from pyproj import CRS, Proj, Transformer

from nzcvm.config.core import ConfigObject
from nzcvm.config.validation import CRSStrategy, Latitude, Longitude
from nzcvm.coordinates import WGS84_EPSG

#: How far (m) a datum may move a point from WGS84 before
#: :attr:`Model.grid_azimuth` warns that the azimuth may skew.
DATUM_SHIFT_TOLERANCE = 1.0


@dataclass(frozen=True)
class Projection(ConfigObject):
    """The projected CRS a grid's coordinates live in.

    Just enough to convert between geographic and projected coordinates.  A
    grid with no origin to rotate about, such as a set of boreholes, takes one
    of these on its own.  A grid placed at a model origin takes a
    :class:`Model` instead.

    Attributes
    ----------
    crs :
        The projected CRS, such as ``EPSG:2193`` for NZTM2000.
    """

    crs: CRS = field(metadata=field_options(serialization_strategy=CRSStrategy()))

    @functools.cached_property
    def from_wgs84(self) -> Transformer:
        return Transformer.from_crs(WGS84_EPSG, self.crs, always_xy=True)

    @functools.cached_property
    def to_wgs84(self) -> Transformer:
        return Transformer.from_crs(self.crs, WGS84_EPSG, always_xy=True)

    def transformer_from(self, crs: CRS) -> Transformer:
        """Return a transformer from *crs* into this projection."""
        return Transformer.from_crs(crs, self.crs, always_xy=True)


@dataclass(frozen=True)
class Model(Projection):
    """A projection plus the origin and azimuth that place a grid.

    Attributes
    ----------
    origin_lon, origin_lat :
        Geographic origin of the local grid, in WGS84 degrees.
    azimuth :
        Clockwise rotation of the grid from true north, in degrees.
    """

    origin_lon: Longitude
    origin_lat: Latitude
    azimuth: float

    @functools.cached_property
    def origin(self) -> tuple[float, float]:
        return tuple(self.from_wgs84.transform(self.origin_lon, self.origin_lat))

    @property
    def grid_origin_x(self) -> float:
        return self.origin[0]

    @property
    def grid_origin_y(self) -> float:
        return self.origin[1]

    @functools.cached_property
    def grid_azimuth(self) -> float:
        projection = Proj(self.crs)

        geodetic_crs = self.crs.geodetic_crs
        if geodetic_crs is None:
            raise ValueError(f"{self.crs.name} has no geodetic CRS.")

        wgs84_to_geodetic = Transformer.from_crs(
            WGS84_EPSG, geodetic_crs, always_xy=True
        )
        native_lon, native_lat = wgs84_to_geodetic.transform(
            self.origin_lon, self.origin_lat
        )

        # National datums tied to the ITRF, such as NZGD2000, GDA2020, ETRS89,
        # NAD83 or SIRGAS, convert to WGS84 with a null transformation, and
        # their north is WGS84's.  An older datum, such as NZGD49, shifts.
        _, _, shift = pyproj.Geod(ellps="WGS84").inv(
            self.origin_lon, self.origin_lat, native_lon, native_lat
        )
        if shift > DATUM_SHIFT_TOLERANCE:
            msg = (
                "Grid azimuth calculations assume a WGS84-compatible geodetic CRS. "
                f"The datum of {self.crs.name} moves the origin {shift:.0f} m from "
                "WGS84, so the calculated grid azimuth may experience slight skew due "
                "to orientation and ellipsoidal geometry differences between WGS84 "
                "and the datum."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)

        meridian_convergence = projection.get_factors(
            native_lon, native_lat
        ).meridian_convergence

        return (self.azimuth - meridian_convergence) % 360
