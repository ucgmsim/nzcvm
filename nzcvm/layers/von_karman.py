"""Pipeline layer for a von Karman random perturbation of the velocity model.

The perturbation has to agree where two chunks meet, though each worker
computes its chunk alone, in any order.  Seeding a generator per chunk
(or per MPI rank) breaks the field at every chunk boundary, and drawing the
field once on a global grid needs the whole grid in memory and won't serve a
terrain-following or scattered-point grid.

Here the field is a function of position instead.  The seed draws a fixed
set of Fourier modes once, when the layer starts, and the field is their
sum,

    f(x) = sqrt(2 / N) * sum_n cos(k_n . x + phi_n),

with the wavenumbers ``k_n`` from the von Karman spectrum and the phases
``phi_n`` uniform.  Over realisations ``f`` has zero mean, unit variance and
the von Karman covariance (Kraichnan 1970; Shinozuka 1971; the
"randomization method" of Hesse et al. 2014).  It's continuous everywhere,
and a chunk evaluates it at its own points with no halo or shared state.

References
----------
Kraichnan, R. H. (1970). Diffusion by a random velocity field. *Physics of
Fluids* 13(1), 22-31.

Shinozuka, M. (1971). Simulation of multivariate and multidimensional random
processes. *Journal of the Acoustical Society of America* 49(1, part 2), 357-368.

Hesse, F., Prykhodko, V., Schlüter, S. & Attinger, S. (2014). Generating
random fields with a truncated power-law variogram: a comparison of several
numerical methods. *Environmental Modelling & Software* 55, 32-48.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Self

import numpy as np
import numpy.typing as npt
import scipy as sp
import xarray as xr
from shapely import Geometry

from nzcvm.config.layers.von_karman import VonKarmanConfig
from nzcvm.coordinates import Coordinate
from nzcvm.layers.core import Layer
from nzcvm.models.mesh import Vertical
from nzcvm.nzcvm import fourier_field  # ty: ignore[unresolved-import]
from nzcvm.query import ModelRange

if TYPE_CHECKING:
    from nzcvm.grids.grid import Grid
    from nzcvm.qualities import Qualities

logger = logging.getLogger(__name__)

#: Modes shorter than this many metres are always dropped.  No grid samples
#: them, and at a small Hurst exponent the spectrum's tail holds wavelengths
#: far below a nanometre, whose phases exceed the ``2^50`` radians the kernel's
#: cosine reduces exactly.  At 1 cm a phase stays under ``4e9`` radians
#: anywhere in New Zealand.
SHORTEST_WAVELENGTH = 0.01


@dataclasses.dataclass(frozen=True)
class FourierModes:
    """Fourier modes of a unit-variance random field.

    Attributes
    ----------
    wavenumbers :
        ``(n, 3)`` wavenumbers in radians per metre, along ``x``, ``y`` and
        ``z``.
    phases :
        ``(n,)`` phases in radians.
    drawn :
        Number of modes drawn.  A cutoff keeps ``n <= drawn`` of them, and
        each keeps the amplitude ``sqrt(2 / drawn)``.
    """

    wavenumbers: npt.NDArray[np.float64]
    phases: npt.NDArray[np.float64]
    drawn: int

    @classmethod
    def von_karman(
        cls,
        rng: np.random.Generator,
        drawn: int,
        correlation_lengths: tuple[float, float, float],
        hurst: float,
        min_wavelength: float | None = None,
    ) -> Self:
        """Draw modes from the 3-D von Karman spectrum.

        The spectrum of the autocorrelation ``C(r) = 2^(1-H) / Gamma(H) *
        r^H * K_H(r)`` [1]_ is ``P(u) ∝ (1 + |u|^2)^-(H + 3/2)``, over the
        wavenumber ``u`` in inverse correlation lengths.  Substituting
        ``t = |u|^2 / (1 + |u|^2)`` turns the radial density
        ``u^2 P(u)`` into ``t^(1/2) (1 - t)^(H - 1)``, so
        ``t ~ Beta(3/2, H)`` and the inverse regularised incomplete beta
        function samples ``|u|`` exactly.  The spectrum is the 3-D Fourier
        transform of the Matérn covariance [2]_, of which von Karman's is the
        case ``nu = H``.

        The draw stratifies the radial quantiles, one mode to each of *drawn*
        equal-probability bins, so one realisation's spectrum follows the
        von Karman spectrum more closely than independent draws would.  The
        directions are uniform on the sphere.  Dividing ``u`` by the
        correlation lengths, axis by axis, gives the anisotropic field.

        Parameters
        ----------
        rng :
            Generator for the modes.
        drawn :
            Number of modes to draw.
        correlation_lengths :
            Correlation lengths along ``x``, ``y`` and ``z`` in metres.
        hurst :
            Hurst exponent ``H``.
        min_wavelength :
            Drop modes with a wavelength shorter than this, in metres.  It also
            drops any mode shorter than :data:`SHORTEST_WAVELENGTH`.

        Returns
        -------
        FourierModes
            The modes, with wavelengths at least *min_wavelength*.

        References
        ----------
        .. [1] Mai, P. M., & Beroza, G. C. (2002). A spatial random field
           model to characterize complexity in earthquake slip. *Journal of
           Geophysical Research: Solid Earth*, 107(B11), 2308. Equation (1).
        .. [2] Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian
           Processes for Machine Learning*. MIT Press. Section 4.2.1.
        """
        quantile = (np.arange(drawn) + rng.random(drawn)) / drawn
        # 1 - t ~ Beta(H, 3/2). Inverting the complement keeps the far tail,
        # where t rounds to 1 and |u| would overflow.
        one_minus_t = sp.special.betaincinv(hurst, 1.5, 1.0 - quantile)
        radius = np.sqrt((1.0 - one_minus_t) / one_minus_t)

        direction = rng.standard_normal((drawn, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        wavenumbers = (
            radius[:, np.newaxis] * direction / np.asarray(correlation_lengths)
        )
        phases = rng.uniform(0.0, 2.0 * np.pi, drawn)

        shortest = max(min_wavelength or 0.0, SHORTEST_WAVELENGTH)
        kept = np.linalg.norm(wavenumbers, axis=1) <= 2.0 * np.pi / shortest
        wavenumbers, phases = wavenumbers[kept], phases[kept]
        return cls(wavenumbers, phases, drawn)

    @property
    def variance(self) -> float:
        """Variance of the field over realisations: the fraction of modes kept."""
        return len(self.phases) / self.drawn

    def __call__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        z: npt.ArrayLike,
    ) -> npt.NDArray[np.float32]:
        """Evaluate the field at each point ``(x, y, z)``.

        Parameters
        ----------
        x, y, z :
            Coordinates in metres, of one shape.

        Returns
        -------
        np.ndarray
            The field at each point, with the shape of *x*, as float32.
        """
        x, y, z = (np.asarray(c, dtype=np.float32) for c in (x, y, z))
        shape = x.shape
        sums = fourier_field(
            x.ravel(), y.ravel(), z.ravel(), self.wavenumbers, self.phases
        )
        return (np.float32(np.sqrt(2.0 / self.drawn)) * sums).reshape(shape)


class VonKarmanLayer(Layer[VonKarmanConfig], config_cls=VonKarmanConfig):
    """Scale components by a von Karman random field.

    Each of the config's components becomes ``value * (1 + std * f)``, with
    ``f`` from :class:`FourierModes`.  The field is a function of ``(x, y,
    z)`` alone: every chunk, grid and model range gets the same field, so
    it's continuous across chunks and agrees where two grids overlap.  The
    config's ``vertical`` picks whether the field varies with the elevation
    (fixed in space) or the depth below the topography (following it).

    Place a ``clamp`` before this layer in the config to bound the perturbed
    values.
    """

    def __init__(
        self, config: VonKarmanConfig, geometry: Geometry, next_layer: Layer
    ) -> None:
        super().__init__(config, geometry, next_layer)
        horizontal = config.correlation_length
        vertical = config.vertical_correlation_length or horizontal
        self.field = FourierModes.von_karman(
            np.random.default_rng(config.seed),
            config.modes,
            (horizontal, horizontal, vertical),
            config.hurst,
            config.min_wavelength,
        )
        logger.info(
            "von Karman perturbation keeps %d of %d modes, %.1f%% of the variance",
            len(self.field.phases),
            self.field.drawn,
            100.0 * self.field.variance,
        )

    def __call__(
        self,
        grid: Grid,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Qualities:
        """Perturb the next layer's qualities on *grid*.

        Parameters
        ----------
        grid :
            Grid chunk to evaluate.
        model_range :
            Priority range for velocity-model queries.

        Returns
        -------
        Qualities
            The next layer's qualities, with the config's components scaled.
        """
        qualities = self.next_layer(grid, model_range=model_range)
        vertical = (
            Coordinate.Z
            if self.config.vertical == Vertical.ELEVATION
            else Coordinate.DEPTH
        )
        field = self.field(
            grid[Coordinate.X].to_numpy(),
            grid[Coordinate.Y].to_numpy(),
            grid[vertical].to_numpy(),
        )
        # No coordinates, so the factor can't conflict with the qualities'.
        factor = xr.DataArray(
            1.0 + np.float32(self.config.std) * field, dims=grid[Coordinate.X].dims
        )
        for component in self.config.components:
            qualities[component] = qualities[component] * factor
        return qualities
