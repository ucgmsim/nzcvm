from dataclasses import dataclass, field
from typing import Annotated

from nzcvm.config.core import ConfigObject
from nzcvm.config.validation import (
    NonNegativeFloat,
    PositiveFloat,
    UnitIntervalFloat,
    min_len,
)

from .core import DERIVED, LayerConfig


@dataclass
class VelocityModel1D(ConfigObject):
    """One layer of the offshore 1-D velocity profile.

    Attributes
    ----------
    bottom_depth :
        Depth (m) of the layer's base, below which the next layer starts.
        Not a thickness. The layer's top is the previous layer's
        ``bottom_depth`` (0 for the shallowest), so an ``.fd_modfile``'s depth
        column (km) converts by multiplying by 1000, without summing.
    rho, vp, vs, qp, qs, alpha :
        The layer's qualities.
    """

    bottom_depth: NonNegativeFloat
    rho: PositiveFloat
    vp: PositiveFloat
    vs: PositiveFloat
    qp: PositiveFloat
    qs: PositiveFloat
    alpha: UnitIntervalFloat

    def __post_init__(self):
        super().__post_init__()
        if self.vp <= self.vs:
            raise ValueError(
                f"Physical constraint violation (vp > vs): {self.vp=}, {self.vs=}"
            )


@dataclass
class DepthModel(ConfigObject):
    distance: NonNegativeFloat
    bottom_depth: NonNegativeFloat


@dataclass
class OffshoreBasinConfig(LayerConfig):
    """Configuration DTO for an :class:`~nzcvm.layers.offshore.OffshoreBasinLayer`.

    Attributes
    ----------
    basin_depth :
        List of :class:`DepthModel` entries mapping offshore distance (m) to
        basin bottom depth (m).  The layer interpolates the taper depth at any
        given distance from this table.  Must not be empty.
    model :
        Ordered list of :class:`VelocityModel1D` entries defining the
        velocity-depth profile used in the offshore region.  Must not be
        empty.

    Examples
    --------
    TOML::

        [[layers]]
        type = "offshore"
        model = [
            {"bottom_depth": 100.0, "rho": 1820, "vp": 1720, "vs": 500, "qp": 100.0, "qs": 50.0, "alpha": 1.0}
        ]
        basin_depth = [
            {"distance": 0.0, "bottom_depth": 50.0}
        ]
    """

    basin_depth: Annotated[list[DepthModel], min_len(1)]
    model: Annotated[list[VelocityModel1D], min_len(1)]
    type: str = "offshore"
    requires: list[str] = field(
        default_factory=lambda: ["coastline"], init=False, metadata=DERIVED
    )
