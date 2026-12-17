import itertools
from dataclasses import dataclass, field
from typing import Annotated

from nzcvm.components import Component
from nzcvm.config.core import ConfigObject
from nzcvm.config.validation import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    gt,
    le,
    min_len,
)
from nzcvm.models.mesh import Vertical

from .core import LayerConfig


@dataclass
class Section(ConfigObject):
    """The perturbation's parameters at one depth below the topography.

    A value left unset carries on from the section above, or from the
    surface (the :class:`VonKarmanConfig` itself) for the first, so a
    section changes only what it names.

    Attributes
    ----------
    depth :
        Depth below the topography in metres, whatever the layer's
        ``vertical``.
    std :
        Standard deviation of the fractional perturbation at *depth*.
    correlation_length :
        Horizontal correlation length at *depth*, in metres.
    vertical_correlation_length :
        Vertical correlation length at *depth*, in metres.  Until the surface
        or a section sets one, it follows the horizontal length, so an
        isotropic field stays isotropic.  Once one is set, it carries on
        from above like the others.
    """

    depth: PositiveFloat
    std: PositiveFloat | None = None
    correlation_length: PositiveFloat | None = None
    vertical_correlation_length: PositiveFloat | None = None


def _increasing_depths(sections: list[Section]) -> list[Section]:
    """Raise unless the sections' depths increase strictly."""
    depths = [section.depth for section in sections]
    if any(upper >= lower for upper, lower in itertools.pairwise(depths)):
        raise ValueError(f"Section depths must increase strictly, got {depths}.")
    return sections


@dataclass(frozen=True)
class Knot:
    """The perturbation's parameters at one depth, with any unset filled in.

    Attributes
    ----------
    depth :
        Depth below the topography in metres.
    std :
        Standard deviation of the fractional perturbation.
    correlation_lengths :
        Correlation lengths along ``x``, ``y`` and ``z`` in metres.
    """

    depth: float
    std: float
    correlation_lengths: tuple[float, float, float]


@dataclass
class VonKarmanConfig(LayerConfig):
    """Configuration DTO for a :class:`~nzcvm.layers.von_karman.VonKarmanLayer`.

    The layer scales each of *components* by ``1 + std * f(x, y, z)``, where
    ``f`` is a zero-mean, unit-variance random field with the von Karman
    autocorrelation ``C(r) = 2^(1-H) / Gamma(H) * r^H * K_H(r)``, ``r`` the
    lag in correlation lengths and ``H`` the Hurst exponent.  The same
    ``f`` scales every component.  The perturbation keeps Vp/Vs.

    The top-level ``std`` and correlation lengths hold at the surface.
    *sections* change them with the depth below the topography.  Each
    section's values apply at its ``depth`` and vary linearly to the next
    section's.  Below the last section its values stay.  A step is two
    sections a metre apart.  See
    :class:`~nzcvm.layers.von_karman.VonKarmanLayer` for how the field
    changes its spectrum with depth.

    Attributes
    ----------
    seed :
        Seed for the field.  The same seed and parameters give the same field
        on any grid, chunking or machine.
    std :
        Standard deviation of the fractional perturbation at the surface:
        ``0.05`` is 5 %.  It's the standard deviation of the whole von Karman
        field, before ``min_wavelength`` drops any modes, and so is each
        section's.
    correlation_length :
        Horizontal correlation length ``a`` at the surface, in metres.
    hurst :
        Hurst exponent ``H``, in ``(0, 1]``.  Smaller is rougher: the
        spectrum falls as ``k^-(2H + 3)``.
    vertical_correlation_length :
        Vertical correlation length at the surface, in metres.  Defaults
        to *correlation_length*, an isotropic field, and while unset here and
        in the sections above, a section's vertical length follows its
        horizontal one.
    min_wavelength :
        Drop the modes shorter than this many metres, typically about two grid
        spacings, beyond which a grid aliases them.  The modes it keeps don't
        change, so the field is a low-pass of the one without the cutoff and
        its variance falls by the fraction of modes dropped.  ``None`` keeps
        every mode longer than 1 cm.  With a small *hurst* much of the
        variance lies at wavelengths no grid resolves, so set this.
    modes :
        Number of Fourier modes drawn before the cutoff.  The cost per point
        is linear in the modes kept, and the field is closer to Gaussian, and
        closer to the von Karman spectrum, the more there are.
    components :
        Components to perturb.
    vertical :
        Coordinate the field varies with vertically.  ``"elevation"`` fixes
        the field in space; ``"depth"`` (below the topography) bends it to
        follow the terrain, so every point at one depth samples the same
        horizontal slice of the field.  The *sections* use the depth either
        way.
    sections :
        Deeper :class:`Section` s, in strictly increasing ``depth``.  None
        keeps the surface's parameters at every depth.

    Examples
    --------
    TOML, a 5 % perturbation correlated over 5 km horizontally and 1 km
    vertically::

        [[layers]]
        type = "von_karman"
        seed = 2026
        std = 0.05
        correlation_length = 5000.0
        vertical_correlation_length = 1000.0
        hurst = 0.2
        min_wavelength = 200.0

    The depth sections of Graves & Pitarka (2016), Table 2.  The std falls
    from 10 % at the surface to 5 % at 2 km, 2 % at 10 km and 1 % at 16 km,
    and the correlation lengths double at 10 km::

        [[layers]]
        type = "von_karman"
        seed = 2026
        std = 0.10
        correlation_length = 5000.0
        vertical_correlation_length = 1000.0
        hurst = 0.2
        min_wavelength = 200.0
        sections = [
            {depth = 2000.0},
            {depth = 2001.0, std = 0.05},
            {depth = 10000.0},
            {depth = 10001.0, std = 0.02, correlation_length = 10000.0, vertical_correlation_length = 2000.0},
            {depth = 16000.0},
            {depth = 16001.0, std = 0.01},
        ]
    """

    seed: NonNegativeInt
    std: PositiveFloat
    correlation_length: PositiveFloat
    hurst: Annotated[float, gt(0.0), le(1.0)]
    vertical_correlation_length: PositiveFloat | None = None
    min_wavelength: PositiveFloat | None = None
    modes: PositiveInt = 1024
    components: Annotated[list[Component], min_len(1)] = field(
        default_factory=lambda: [Component.VP, Component.VS, Component.RHO]
    )
    vertical: Vertical = Vertical.ELEVATION
    sections: Annotated[list[Section], _increasing_depths] = field(default_factory=list)
    type: str = "von_karman"

    def knots(self) -> list[Knot]:
        """The surface and each section, with unset values carried down.

        Returns
        -------
        list[Knot]
            The surface at depth 0, then a knot for each section.
        """
        std, horizontal = self.std, self.correlation_length
        # The vertical length follows the horizontal one until a knot sets it.
        vertical = self.vertical_correlation_length
        found = [Knot(0.0, std, (horizontal, horizontal, vertical or horizontal))]
        for section in self.sections:
            if section.std is not None:
                std = section.std
            if section.correlation_length is not None:
                horizontal = section.correlation_length
            if section.vertical_correlation_length is not None:
                vertical = section.vertical_correlation_length
            lengths = (horizontal, horizontal, vertical or horizontal)
            found.append(Knot(section.depth, std, lengths))
        return found
