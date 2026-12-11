"""Pipeline layer that queries a :class:`~nzcvm.models.model.ModelTree`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import shapely
from pyproj import CRS
from shapely import Geometry

from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.coordinates import DEFAULT_CRS, check_crs, warn_unrecorded_crs
from nzcvm.layers.core import Layer
from nzcvm.models.mesh import read_mesh_crs, read_mesh_geometry
from nzcvm.models.model import ModelTree
from nzcvm.query import ModelRange

if TYPE_CHECKING:
    from nzcvm.grids.grid import Grid
    from nzcvm.qualities import Qualities

logger = logging.getLogger(__name__)


def _model_intersects_geometry(model_path: Path, geometry: Geometry) -> bool:
    model_geometry = read_mesh_geometry(model_path)
    if model_geometry is None:
        # No geometry recorded (say, a whole-domain tomography model) means
        # the model has no bounds to prune against, so always load it.
        return True
    return shapely.intersects(model_geometry, geometry)


def _find_models(model_path: Path, globs: Sequence[str]) -> list[Path]:
    """Every path under `model_path` matching one of `globs`, sorted.

    The search doesn't descend into a matched directory.

    Parameters
    ----------
    model_path :
        Directory to search.
    globs :
        Glob patterns, as :meth:`~pathlib.Path.rglob` takes them.

    Returns
    -------
    list of Path
        The matching paths, sorted.
    """
    found: set[Path] = set()
    for directory, subdirectories, files in model_path.walk():
        for name in subdirectories + files:
            path = directory / name
            if any(path.relative_to(model_path).match(glob) for glob in globs):
                found.add(path)
        # A store is a directory of chunk directories. Not listing them takes
        # discovery of the 76 real stores (NFS) from about 7,500 directory
        # listings with rglob to 2.
        subdirectories[:] = [
            name for name in subdirectories if directory / name not in found
        ]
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
        #: The CRS each model records, or None for one that records none.
        self.model_crs = {path: read_mesh_crs(path) for path in models}
        self.model = ModelTree.load_models(models)

    def check_crs(self, crs: CRS) -> None:
        """Check that every model this layer loaded is in the grid's CRS, *crs*.

        A model that doesn't record a CRS is read as
        :data:`~nzcvm.coordinates.DEFAULT_CRS`, with a warning.

        Raises
        ------
        ValueError
            If a model is in another CRS.
        """
        unrecorded = sorted(
            str(path) for path, name in self.model_crs.items() if not name
        )
        warn_unrecorded_crs(unrecorded)
        for path, name in sorted(self.model_crs.items()):
            check_crs(name or DEFAULT_CRS, crs, str(path))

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
