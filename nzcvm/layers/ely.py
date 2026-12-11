"""Pipeline layer for applying the Ely et al. (2010) GTL taper."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from pyproj import CRS
from shapely import Geometry

from nzcvm import qualities
from nzcvm.config.layers.ely import ElyLayerConfig
from nzcvm.coordinates import Coordinate
from nzcvm.ely_taper import ely_vs_profile
from nzcvm.grids.grid import ColumnSubset, grid_like_at_depth
from nzcvm.layers.core import Layer
from nzcvm.models.surface import Surface
from nzcvm.query import ModelRange

if TYPE_CHECKING:
    from nzcvm.grids.grid import Grid
    from nzcvm.qualities import Qualities

logger = logging.getLogger(__name__)


class ElyLayer(Layer[ElyLayerConfig], config_cls=ElyLayerConfig):
    def __init__(
        self, config: ElyLayerConfig, geometry: Geometry, next_layer: Layer
    ) -> None:
        super().__init__(config, geometry, next_layer)
        # The grids lie in the pipeline's geometry, so hold the Vs30 there in
        # memory rather than reading it again for every chunk. The window
        # grows with the geometry, up to the whole Vs30 grid. A lookup
        # outside the window still reads the store.
        self.interpolator = Surface.load(config.vs30).hold(geometry.bounds)

    def check_crs(self, crs: CRS) -> None:
        """Check that the Vs30 surface is in the grid's CRS, *crs*.

        Raises
        ------
        ValueError
            If it isn't.
        """
        self.interpolator.check_crs(crs)

    def __call__(
        self,
        grid: Grid,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Qualities:
        """Apply the Ely GTL taper to *grid* and return the result.

        Parameters
        ----------
        grid :
            Grid chunk to evaluate.
        model_range :
            Priority range for velocity-model queries.
        """
        logger.debug("Beginning Ely Taper with model_range=%s", model_range)

        # Fast path: basins-only queries skip Ely entirely.
        if model_range == ModelRange.BASINS:
            return self.next_layer(grid, model_range=model_range)

        depth_t = self.config.depth_t
        is_in_taper = (grid.depth < depth_t) & (grid[Coordinate.COASTLINE] <= 1e-6)
        result = self.next_layer(grid, model_range=model_range)
        # If the whole chunk is below the taper, skip Ely entirely.
        if not is_in_taper.any():
            logger.debug("Chunk outside taper, skipping Ely taper calculation.")
            return result

        subset = ColumnSubset.from_mask(is_in_taper)
        columns = subset.select(grid)
        is_in_taper = subset.select(is_in_taper)

        # Basins composite over the tapered tomography, so a column under a
        # basin keeps the basin's own qualities and gets the taper only in
        # the tomography beneath it.
        basins = (
            None
            if model_range == ModelRange.TOMOGRAPHY
            else self.next_layer(columns, model_range=ModelRange.BASINS)
        )

        safe_depth = columns.depth.clip(max=depth_t)

        x_top = columns.x.isel({Coordinate.K: 0}).drop_vars(Coordinate.K.value)
        y_top = columns.y.isel({Coordinate.K: 0}).drop_vars(Coordinate.K.value)

        vs30 = xr.apply_ufunc(
            self.interpolator.transform,
            x_top,
            y_top,
            input_core_dims=[[], []],
            output_core_dims=[[]],
            output_dtypes=[np.float32],
        )
        non_nan_vs30 = ~np.isnan(vs30)
        is_in_taper = non_nan_vs30 & is_in_taper

        # Select a z-layer of the block.
        # The array [0] as the selection is important because it preserves the k
        # axis for downstream layers.
        reference_rock_layer = grid_like_at_depth(columns, depth_t)

        # Calculate bounding taper qualities using *only* the tomography.
        # Squeeze only K: a subset of one column has i and j of length one.
        logger.debug("Calculating taper qualities")
        taper_qualities = self.next_layer(
            reference_rock_layer, model_range=ModelRange.TOMOGRAPHY
        ).squeeze(Coordinate.K, drop=True)

        ely_qualities = ely_vs_profile(
            safe_depth,
            vs30,
            taper_qualities.vp,
            taper_qualities.vs,
            depth_t=depth_t,
        )

        # The tomography on the subset becomes the out buffer. With the
        # tomography range the chunk's result already is the tomography.
        background = (
            subset.select(result)
            if model_range == ModelRange.TOMOGRAPHY
            else self.next_layer(columns, model_range=ModelRange.TOMOGRAPHY)
        )

        qualities.blend(ely_qualities, background, out=background)
        if basins is not None:
            qualities.blend(basins, background, out=background)

        subset.write(background, result, where=is_in_taper)
        return result
