"""The Ely and offshore layers as they were before they ran on column subsets.

Each layer here decides for the whole chunk: once any point of the chunk needs
the layer's extra queries, it runs them on every point and keeps the results
only where the point needs them. ``test_taper_subset.py`` checks the layers in
:mod:`nzcvm.layers` against these. The bodies of ``__call__`` are the previous
code, unchanged.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from shapely import Geometry

from nzcvm import qualities
from nzcvm.components import Component
from nzcvm.config.layers.core import LayerConfig
from nzcvm.coordinates import Coordinate
from nzcvm.ely_taper import ely_vs_profile
from nzcvm.grids.grid import Grid, grid_like_at_depth
from nzcvm.layers.core import Layer, layer_from_config
from nzcvm.layers.ely import ElyLayer
from nzcvm.layers.offshore import OffshoreBasinLayer
from nzcvm.layers.pipeline import _SentinelLayer
from nzcvm.qualities import Qualities
from nzcvm.query import ModelRange


class ReferenceElyLayer(ElyLayer):
    """:class:`~nzcvm.layers.ely.ElyLayer`, tapering whole chunks."""

    def __call__(
        self,
        grid: Grid,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Qualities:
        if model_range == ModelRange.BASINS:
            return self.next_layer(grid, model_range=model_range)

        depth_t = self.config.depth_t
        is_in_taper = (grid.depth < depth_t) & (grid[Coordinate.COASTLINE] <= 1e-6)
        if not is_in_taper.any():
            return self.next_layer(grid, model_range=model_range)

        basins = (
            None
            if model_range == ModelRange.TOMOGRAPHY
            else self.next_layer(grid, model_range=ModelRange.BASINS)
        )

        safe_depth = grid.depth.clip(max=depth_t)

        x_top = grid.x.isel({Coordinate.K: 0}).drop_vars(Coordinate.K.value)
        y_top = grid.y.isel({Coordinate.K: 0}).drop_vars(Coordinate.K.value)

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

        reference_rock_layer = grid_like_at_depth(grid, depth_t)

        taper_qualities = self.next_layer(
            reference_rock_layer, model_range=ModelRange.TOMOGRAPHY
        ).squeeze()

        ely_qualities = ely_vs_profile(
            safe_depth,
            vs30,
            taper_qualities.vp,
            taper_qualities.vs,
            depth_t=depth_t,
        )

        background = self.next_layer(grid, model_range=ModelRange.TOMOGRAPHY)

        qualities.blend(
            ely_qualities, background, out=background, where=is_in_taper.values
        )
        if basins is not None:
            qualities.blend(basins, background, out=background)

        return background


class ReferenceOffshoreBasinLayer(OffshoreBasinLayer):
    """:class:`~nzcvm.layers.offshore.OffshoreBasinLayer`, on whole chunks."""

    def __call__(
        self,
        grid: Grid,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Qualities:
        if model_range == ModelRange.TOMOGRAPHY:
            return self.next_layer(grid, model_range=model_range)

        is_above_model_bottom_depth = grid.depth < self.model.absolute_bottom
        if not is_above_model_bottom_depth.any():
            return self.next_layer(grid, model_range=model_range)

        offshore_distance = grid[Coordinate.COASTLINE]
        is_offshore = offshore_distance > 0

        basin_depth = self.model.depth(offshore_distance)

        if not is_offshore.any():
            return self.next_layer(grid, model_range=model_range)

        is_above_basin = grid.depth < basin_depth

        if not is_above_basin.any():
            return self.next_layer(grid, model_range=model_range)

        surface_layer = grid_like_at_depth(grid, 0.0)
        footprint = (
            self.next_layer(surface_layer, model_range=ModelRange.BASINS)
            .squeeze()
            .alpha
        )

        if np.allclose(footprint, 1.0):
            return self.next_layer(grid, model_range=model_range)

        basins = self.next_layer(grid, model_range=ModelRange.BASINS)

        if np.allclose(basins.alpha, 1.0):
            return basins

        background = self.next_layer(grid, model_range=model_range)
        offshore_qualities = self.model.qualities(grid.depth)

        faded = (footprint - basins.alpha).clip(0.0, 1.0)
        offshore_qualities[Component.ALPHA] = offshore_qualities.alpha * (1.0 - faded)

        mask = (is_above_basin & is_offshore).values
        qualities.blend(offshore_qualities, background, out=background, where=mask)
        qualities.blend(basins, background, out=background, where=mask)

        return background


#: The reference layer to build in place of each registered one.
REFERENCE: dict[type[Layer], type[Layer]] = {
    ElyLayer: ReferenceElyLayer,
    OffshoreBasinLayer: ReferenceOffshoreBasinLayer,
}


def build_reference_pipeline(geometry: Geometry, configs: list[LayerConfig]) -> Layer:
    """:func:`~nzcvm.layers.pipeline.build_pipeline`, with the reference layers."""
    pipeline: Layer = _SentinelLayer()
    for config in reversed(configs):
        layer_type = layer_from_config(config)
        pipeline = REFERENCE.get(layer_type, layer_type)(config, geometry, pipeline)
    return pipeline
