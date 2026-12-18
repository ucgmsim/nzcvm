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

Graves & Pitarka (2016) make the perturbation weaker and smoother with
depth, as lithostatic pressure closes the cracks and pores that scatter the
shallow crust.  Their depth sections change the standard deviation and the
correlation lengths.  The standard deviation scales the field pointwise.
The correlation lengths change its spectrum, which a stationary sum of modes
can't do.  Instead each mode keeps its wavenumber and phase and takes an
amplitude for each section,

    F_j(x) = sqrt(2 / N) * sum_n a_nj cos(k_n . x + phi_n),
    a_nj^2 ∝ S_j(k_n) / S_0(k_n),

the ratio of section ``j``'s spectrum to the surface's, from which the modes
are drawn.  Over realisations ``F_j`` has section ``j``'s spectrum.  Between
two sections the field blends their sums, so the field is the spectral
representation of a process with an evolutionary spectrum in depth
(Priestley 1965), simulated by a sum of cosines with random phases as
Shinozuka & Jan (1972) and Deodatis (1996) do in time, here with random
wavenumbers.  The sections share their phases, so a long wavelength
continues through them.

References
----------
Kraichnan, R. H. (1970). Diffusion by a random velocity field. *Physics of
Fluids* 13(1), 22-31.

Shinozuka, M. (1971). Simulation of multivariate and multidimensional random
processes. *Journal of the Acoustical Society of America* 49(1, part 2), 357-368.

Hesse, F., Prykhodko, V., Schlüter, S. & Attinger, S. (2014). Generating
random fields with a truncated power-law variogram: a comparison of several
numerical methods. *Environmental Modelling & Software* 55, 32-48.

Priestley, M. B. (1965). Evolutionary spectra and non-stationary processes.
*Journal of the Royal Statistical Society: Series B* 27(2), 204-229.

Shinozuka, M. & Jan, C.-M. (1972). Digital simulation of random processes
and its applications. *Journal of Sound and Vibration* 25(1), 111-128.

Deodatis, G. (1996). Non-stationary stochastic vector processes: seismic
ground motion applications. *Probabilistic Engineering Mechanics* 11(3),
149-167.

Graves, R. & Pitarka, A. (2016). Kinematic ground-motion simulations on rough
faults including effects of 3D stochastic velocity perturbations. *Bulletin
of the Seismological Society of America* 106(5), 2136-2153.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Sequence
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
from nzcvm.nzcvm import (  # ty: ignore[unresolved-import]
    fourier_field,
    weighted_fourier_field,
)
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

#: The grid coordinate that holds each :class:`Vertical`.
VERTICAL_COORDINATES = {
    Vertical.ELEVATION: Coordinate.Z,
    Vertical.DEPTH: Coordinate.DEPTH,
}


@dataclasses.dataclass(frozen=True)
class FourierModes:
    """Fourier modes of unit-variance random fields that share their phases.

    Attributes
    ----------
    wavenumbers :
        ``(n, 3)`` wavenumbers in radians per metre, along ``x``, ``y`` and
        ``z``.
    phases :
        ``(n,)`` phases in radians.
    amplitudes :
        ``(n, J)`` amplitudes, one column for each of ``J`` fields.  The first
        column is all ones.
    drawn :
        Number of modes drawn.  A cutoff keeps ``n <= drawn`` of them, and
        each keeps the amplitude ``sqrt(2 / drawn)`` times its column's, so
        field ``j``'s variance over realisations is :attr:`gram` ``[j, j]``.
    """

    wavenumbers: npt.NDArray[np.float64]
    phases: npt.NDArray[np.float64]
    amplitudes: npt.NDArray[np.float64]
    drawn: int

    @classmethod
    def von_karman(
        cls,
        rng: np.random.Generator,
        drawn: int,
        correlation_lengths: tuple[float, float, float],
        hurst: float,
        min_wavelength: float | None = None,
        sections: Sequence[tuple[float, float, float]] = (),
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

        Each of *sections* adds a column of amplitudes that gives the same
        modes the von Karman spectrum ``S_j`` with that section's correlation
        lengths.  Mode ``n`` takes the power ``p_nj = S_j(k_n) / S_0(k_n)``,
        the importance weight of a mode drawn from ``S_0``, normalised so the
        mean over all *drawn* modes is one.  The section's field then has
        unit variance before the cutoff, like the surface's.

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
        sections :
            Correlation lengths along ``x``, ``y`` and ``z``, in metres, of
            further spectra to weight the modes to, one column each.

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

        # S_j / S_0 up to a constant, which the normalisation removes. The
        # surface's own ratio is exactly one.
        def spectrum(lengths: tuple[float, float, float]) -> np.ndarray:
            u2 = np.sum((wavenumbers * np.asarray(lengths)) ** 2, axis=1)
            return (1.0 + u2) ** -(hurst + 1.5)

        surface = spectrum(correlation_lengths)
        power = np.column_stack(
            [
                spectrum(lengths) / surface
                for lengths in (correlation_lengths, *sections)
            ]
        )
        amplitudes = np.sqrt(power / power.mean(axis=0))

        shortest = max(min_wavelength or 0.0, SHORTEST_WAVELENGTH)
        kept = np.linalg.norm(wavenumbers, axis=1) <= 2.0 * np.pi / shortest
        return cls(wavenumbers[kept], phases[kept], amplitudes[kept], drawn)

    def __post_init__(self) -> None:
        # The J = 1 path takes the plain sum for the first field, so it must be.
        if not np.all(self.amplitudes[:, 0] == 1.0):
            raise ValueError("The first column of amplitudes must be all ones.")

    @functools.cached_property
    def gram(self) -> npt.NDArray[np.float64]:
        """``(J, J)`` covariances of the fields over realisations.

        Entry ``(j, l)`` is ``sum_n a_nj a_nl / drawn``.  The diagonal is the
        fraction of each field's variance the cutoff keeps.
        """
        return self.amplitudes.T @ self.amplitudes / self.drawn

    def __call__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        z: npt.ArrayLike,
    ) -> npt.NDArray[np.float32]:
        """Evaluate the fields at each point ``(x, y, z)``.

        Parameters
        ----------
        x, y, z :
            Coordinates in metres, of one shape.

        Returns
        -------
        np.ndarray
            The ``J`` fields at each point, with the shape of *x* and a last
            axis of ``J``, as float32.
        """
        x, y, z = (np.asarray(c, dtype=np.float32) for c in (x, y, z))
        shape = (*x.shape, self.amplitudes.shape[1])
        x, y, z = x.ravel(), y.ravel(), z.ravel()
        if self.amplitudes.shape[1] == 1:
            # The first column is all ones: the plain sum, without the
            # weighted kernel's extra pass.
            sums = fourier_field(x, y, z, self.wavenumbers, self.phases)
        else:
            sums = weighted_fourier_field(
                x, y, z, self.wavenumbers, self.phases, self.amplitudes
            )
        return (np.float32(np.sqrt(2.0 / self.drawn)) * sums).reshape(shape)


class VonKarmanLayer(Layer[VonKarmanConfig], config_cls=VonKarmanConfig):
    """Scale components by a von Karman random field.

    Each of the config's components becomes ``value * (1 + sigma(d) * f)``,
    with ``f`` from :class:`FourierModes` and ``d`` the depth below the
    topography, or below sea level if the sections set ``elevation``.  The
    field is a function of ``(x, y, z)`` and ``d`` alone: every chunk, grid
    and model range gets the same field, so it's continuous across chunks and
    agrees where two grids overlap.  The config's ``vertical`` picks whether the field varies with the elevation (fixed in
    space) or the depth below the topography (following it).

    With sections, the modes give one field ``F_j`` per distinct pair of
    correlation lengths among the knots (the surface and the sections).  At a
    depth between knots ``j`` and ``j + 1``, with linear weights
    ``w_j + w_{j+1} = 1``, the field is

        f = c * (w_j F_j + w_{j+1} F_{j+1}),
        c = sqrt((w_j G_jj + w_{j+1} G_{j+1,j+1}) / (w^T G w)),

    with ``G`` the fields' covariances, :attr:`FourierModes.gram`.  Its
    variance is then the linear blend of the knots' variances, and ``c`` is 1
    at a knot.  ``sigma`` is the linear blend of the knots' ``std``.  Above
    the surface the surface's values hold, and below the last knot its own.

    The layer leaves the values at and below the config's ``max_depth``
    alone.  It evaluates the field only at the points above, and not at all
    for a chunk wholly below.

    Place a ``clamp`` before this layer in the config to bound the perturbed
    values.

    Attributes
    ----------
    field :
        The modes, with a column of amplitudes per distinct pair of lengths.
    levels :
        Each knot's level in metres, the surface first: its depth below the
        topography, or below sea level if the sections set ``elevation``.
    stds :
        Each knot's standard deviation.
    columns :
        Each knot's column of :attr:`FourierModes.amplitudes`.
    """

    def __init__(
        self, config: VonKarmanConfig, geometry: Geometry, next_layer: Layer
    ) -> None:
        super().__init__(config, geometry, next_layer)
        found = config.knots()
        # One field per distinct pair of lengths: a section that changes only
        # the std reuses the field above it.
        lengths = list(dict.fromkeys(knot.correlation_lengths for knot in found))
        self.field = FourierModes.von_karman(
            np.random.default_rng(config.seed),
            config.modes,
            lengths[0],
            config.hurst,
            config.min_wavelength,
            sections=lengths[1:],
        )
        self.levels = np.array([knot.level for knot in found], dtype=np.float32)
        self.stds = np.array([knot.std for knot in found], dtype=np.float32)
        self.columns = np.array(
            [lengths.index(knot.correlation_lengths) for knot in found]
        )
        kept = np.diag(self.field.gram)[self.columns]
        logger.info(
            "von Karman perturbation keeps %d of %d modes, %s of the variance",
            len(self.field.phases),
            self.field.drawn,
            ", ".join(
                f"{100.0 * fraction:.1f}% at {level:g} m"
                for fraction, level in zip(kept, self.levels, strict=True)
            ),
        )

    def perturbation(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        vertical: npt.ArrayLike,
        level: npt.ArrayLike,
    ) -> npt.NDArray[np.float32]:
        """The fractional perturbation ``sigma(d) * f`` at each point.

        Parameters
        ----------
        x, y, vertical :
            Coordinates the field's phases use, in metres, of one shape.
        level :
            Depth of each point in metres, below the same surface as
            :attr:`levels` and of the same shape as *x*.

        Returns
        -------
        np.ndarray
            The perturbation at each point, as float32.
        """
        sums = self.field(x, y, vertical)
        if len(self.levels) == 1:
            return self.stds[0] * sums[..., 0]
        level = np.asarray(level, dtype=np.float32)
        # The knots either side of each point, the same one above the surface
        # and below the last.
        upper = np.searchsorted(self.levels, level, side="right")
        lower = np.maximum(upper - 1, 0)
        upper = np.minimum(upper, len(self.levels) - 1)
        span = self.levels[upper] - self.levels[lower]
        t = np.divide(
            level - self.levels[lower],
            span,
            out=np.zeros_like(level),
            where=span > 0,
        )
        sigma = (1 - t) * self.stds[lower] + t * self.stds[upper]
        if sums.shape[-1] == 1:
            # Sections that change only the std share the one field.
            return sigma * sums[..., 0]

        top, bottom = self.columns[lower], self.columns[upper]
        top_sum, bottom_sum = (
            np.take_along_axis(sums, column[..., np.newaxis], -1)[..., 0]
            for column in (top, bottom)
        )
        field = (1 - t) * top_sum + t * bottom_sum

        gram = self.field.gram
        top_var, bottom_var = gram[top, top], gram[bottom, bottom]
        blended = (1 - t) * top_var + t * bottom_var
        mixed = (1 - t) ** 2 * top_var + 2 * t * (1 - t) * gram[top, bottom]
        mixed += t**2 * bottom_var
        scale = np.sqrt(
            np.divide(blended, mixed, out=np.ones_like(mixed), where=(top != bottom))
        ).astype(np.float32)
        return sigma * (scale * field)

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
        x, y, vertical, level = (
            grid[coordinate].to_numpy()
            for coordinate in (
                Coordinate.X,
                Coordinate.Y,
                VERTICAL_COORDINATES[self.config.vertical],
                VERTICAL_COORDINATES[self.config.section_vertical],
            )
        )
        max_depth = self.config.max_depth
        if max_depth is None:
            factor = 1.0 + self.perturbation(x, y, vertical, level)
        else:
            above = grid[Coordinate.DEPTH].to_numpy() < max_depth
            if not above.any():
                logger.debug("Chunk below max_depth, skipping the perturbation.")
                return qualities
            factor = np.ones(above.shape, dtype=np.float32)
            factor[above] += self.perturbation(
                x[above], y[above], vertical[above], level[above]
            )
        # No coordinates, so the factor can't conflict with the qualities'.
        factor = xr.DataArray(factor, dims=grid[Coordinate.X].dims)
        for component in self.config.components:
            qualities[component] = qualities[component] * factor
        return qualities
