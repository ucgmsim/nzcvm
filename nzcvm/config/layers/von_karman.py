from dataclasses import dataclass, field
from typing import Annotated

from nzcvm.components import Component
from nzcvm.config.validation import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    gt,
    le,
    min_len,
    validate_positive,
)
from nzcvm.models.mesh import Vertical

from .core import LayerConfig

# A union isn't Annotated, so the validator has to wrap the whole optional type.
OptionalPositiveFloat = Annotated[float | None, validate_positive]


@dataclass
class VonKarmanConfig(LayerConfig):
    """Configuration DTO for a :class:`~nzcvm.layers.von_karman.VonKarmanLayer`.

    The layer scales each of *components* by ``1 + std * f(x, y, z)``, where
    ``f`` is a zero-mean, unit-variance random field with the von Karman
    autocorrelation ``C(r) = 2^(1-H) / Gamma(H) * r^H * K_H(r)``, ``r`` the
    lag in correlation lengths and ``H`` the Hurst exponent.  The same
    ``f`` scales every component.  The perturbation keeps Vp/Vs.

    Attributes
    ----------
    seed :
        Seed for the field.  The same seed and parameters give the same field
        on any grid, chunking or machine.
    std :
        Standard deviation of the fractional perturbation: ``0.05`` is 5 %.
        It's the standard deviation of the whole von Karman field, before
        ``min_wavelength`` drops any modes.
    correlation_length :
        Horizontal correlation length ``a`` in metres.
    hurst :
        Hurst exponent ``H``, in ``(0, 1]``.  Smaller is rougher: the
        spectrum falls as ``k^-(2H + 3)``.
    vertical_correlation_length :
        Vertical correlation length in metres.  Defaults to
        *correlation_length*, an isotropic field.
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
        horizontal slice of the field.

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
    """

    seed: NonNegativeInt
    std: PositiveFloat
    correlation_length: PositiveFloat
    hurst: Annotated[float, gt(0.0), le(1.0)]
    vertical_correlation_length: OptionalPositiveFloat = None
    min_wavelength: OptionalPositiveFloat = None
    modes: PositiveInt = 1024
    components: Annotated[list[Component], min_len(1)] = field(
        default_factory=lambda: [Component.VP, Component.VS, Component.RHO]
    )
    vertical: Vertical = Vertical.ELEVATION
    type: str = "von_karman"
