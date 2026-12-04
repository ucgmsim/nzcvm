"""Pipeline layer that queries a :class:`~nzcvm.models.model.ModelTree`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import shapely
from shapely import Geometry

from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.layers.core import Layer
from nzcvm.models.mesh import read_mesh_geometry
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
    """Find the paths under `model_path` that match any of `globs`.

    ``model_path.rglob(glob)`` is the union of ``directory.glob(glob)``
    over `model_path` and every directory below it that it can list without
    following a symlink, which is what :meth:`~pathlib.Path.walk` lists.
    This takes the same union, except that the walk doesn't descend into a
    directory a glob matched. A mesh
    store is a directory of chunk directories, and a store can't hold
    another, so `rglob` would list every chunk of every store only to throw
    them away.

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

    Raises
    ------
    NotImplementedError
        If a glob is absolute, as `rglob` raises.
    ValueError
        If a glob is empty.
    """
    for glob in globs:
        # Reject a bad pattern even when there's nothing to walk. Path.glob
        # checks the pattern at once and reads nothing until iterated.
        model_path.glob(glob)

    found: set[Path] = set()
    # Like the "**" of rglob, Path.walk skips directories it can't read and
    # lists symlinks to directories without following them. A glob's own
    # segments, such as "basins" in "basins/*.zarr", still follow them.
    for directory, subdirectories, _ in model_path.walk():
        for glob in globs:
            found.update(directory.glob(glob))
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
