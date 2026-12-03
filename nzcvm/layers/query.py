"""Pipeline layer that queries a :class:`~nzcvm.models.model.ModelTree`."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, cast

import shapely
import xarray as xr
from shapely import Geometry

from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.layers.core import Layer
from nzcvm.models.model import ModelTree
from nzcvm.query import ModelRange

if TYPE_CHECKING:
    from nzcvm.grids.grid import Grid
    from nzcvm.qualities import Qualities

logger = logging.getLogger(__name__)


def _model_intersects_geometry(model_path: Path, geometry: Geometry) -> bool:
    with xr.open_dataset(model_path) as model:
        model_geometry = model.attrs.get("geometry")
        if model_geometry is None:
            # No geometry recorded (say, a whole-domain tomography model) means
            # the model has no bounds to prune against, so always load it.
            return True
        return shapely.intersects(shapely.from_wkb(model_geometry), geometry)


def _find_models(model_path: Path, globs: Sequence[str]) -> list[Path]:
    """Find the paths under `model_path` that match any of `globs`.

    The paths found are those ``model_path.rglob(glob)`` finds for each glob,
    except that the walk doesn't descend into a directory that matches. A
    mesh store is a directory of chunk directories, and a store can't hold
    another, so `rglob` would list every chunk of every store only to throw
    them away.

    Parameters
    ----------
    model_path :
        Directory to search.
    globs :
        Glob patterns, matched against each path relative to `model_path` as
        :meth:`~pathlib.Path.rglob` matches them.

    Returns
    -------
    list of Path
        The matching paths, sorted.
    """
    patterns = [f"**/{glob}" for glob in globs]

    def matches(relative: PurePath) -> bool:
        return any(relative.full_match(pattern) for pattern in patterns)

    found = []
    # Like rglob, os.walk skips directories it can't read and doesn't follow
    # symlinks to directories, though it lists them.
    for directory, subdirectories, files in os.walk(model_path):
        parent = Path(directory)
        relative = parent.relative_to(model_path)
        found.extend(parent / name for name in files if matches(relative / name))
        descend = []
        for name in subdirectories:
            if matches(relative / name):
                found.append(parent / name)
            else:
                descend.append(name)
        subdirectories[:] = descend
    return sorted(found)


class QueryLayer(Layer[QueryLayerConfig], config_cls=QueryLayerConfig):
    def __init__(
        self, config: QueryLayerConfig, geometry: Geometry, next_layer: Layer
    ) -> None:
        super().__init__(config, geometry, next_layer)
        models = [
            p
            for p in _find_models(config.model_path, config.model_globs)
            if _model_intersects_geometry(p, geometry)
        ]
        if not models:
            # An empty model tree queries as zeros everywhere. Fail here so a
            # missing model doesn't pass silently.
            raise ValueError(
                f"No models matching {config.model_globs} found under "
                f"{config.model_path} that intersect the model geometry"
            )
        logger.info(
            f"Loading {len(models)} models ({', '.join(str(m) for m in sorted(models))}) for querying"
        )
        self.model = ModelTree.load_models(models)

    def __call__(
        self,
        grid: Grid,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Qualities:
        """Query the velocity model at every grid point and return the results.

        Parameters
        ----------
        grid :
            Grid chunk with spatial variables ``x``, ``y``, ``z`` and the
            ``depth`` below the topography, which basins read.
        model_range :
            Priority range used for the query.
        """

        logger.debug("Beginning query layer query with model_range=%s", model_range)
        # Grid variables are on (i, j, k), so query_many returns Qualities.
        qualities = cast(
            "Qualities",
            self.model.query_many(
                grid.x, grid.y, grid.z, grid.depth, model_range=model_range
            ),
        )
        logger.debug("Query complete")
        return qualities
