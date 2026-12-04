"""High-level Python wrappers around the compiled Rust velocity-model backend.

The primary public interfaces are :class:`MeshModel` (one tetrahedral mesh) and
:class:`ModelTree` (a priority-ordered collection of meshes with alpha-blended
queries).  Both satisfy the :class:`QueryableModel` protocol, which requires a
:meth:`~QueryableModel.query` method.

:class:`Quality` and the other dataclasses mirror their Rust counterparts, and
query methods return them.

See Also
--------
nzcvm.layers : Pipeline layers for coordinate transforms and model queries.
nzcvm.models.mesh : Mesh I/O utilities used by :meth:`ModelTree.load_models`.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import rich
import xarray as xr
from mashumaro.mixins.dict import DataClassDictMixin
from rich.console import Console, ConsoleOptions, RenderResult
from rich.tree import Tree

from nzcvm import nzcvm, registry  # ty: ignore[unresolved-import]
from nzcvm.components import Component
from nzcvm.models.mesh import (
    ModelType,
    TetrahedralMesh,
    TetrahedralMeshSchema,
    Vertical,
)
from nzcvm.nzcvm import (  # ty: ignore[unresolved-import]
    PyModelTree,
    QueryCoordinates,
    QueryParams,
)
from nzcvm.qualities import COMPONENTS, DIMS, Qualities, Quality, make_qualities
from nzcvm.query import ModelRange

MB = 1 / (1024 * 1024)
logger = logging.getLogger(__name__)


@dataclass
class Point(DataClassDictMixin):
    """A 3D point returned by some query methods.

    Examples
    --------
    >>> p = Point(x=1.5, y=2.5, z=-100.0)
    >>> str(p)
    '(1.5, 2.5, -100)'
    """

    x: float
    y: float
    z: float

    def __str__(self) -> str:
        """Return ``(x, y, z)`` formatted to six decimal digits."""
        return f"({self.x:.6g}, {self.y:.6g}, {self.z:.6g})"


@dataclass
class QueryStats(DataClassDictMixin):
    """Diagnostic counters for one model query.

    Useful for profiling BVH traversal efficiency. Returned by
    :meth:`ModelTree.query_stats`.

    Attributes
    ----------
    aabb_tests :
        Number of axis-aligned bounding-box intersection tests performed.
    simplex_tests :
        Number of simplex (tetrahedron) containment tests performed.
    hit_count :
        Number of simplices that contained the query point.
    output :
        Final blended quality, or ``None`` when the point lies outside the
        model.
    elapsed :
        Wall-clock time for the query in nanoseconds.
    """

    aabb_tests: int
    simplex_tests: int
    hit_count: int
    output: Quality | None
    elapsed: int


@dataclass
class ModelContribution(DataClassDictMixin):
    """One model's contribution to a blended quality result.

    Attributes
    ----------
    priority :
        Integer priority of this model (lower number = higher priority).
    quality :
        Raw (un-blended) quality returned by this model for the query point.
    """

    priority: int
    quality: Quality

    def __str__(self) -> str:
        """Return ``priority=<n>, quality=<Quality>``."""
        return f"priority={self.priority}, quality={self.quality!s}"


@dataclass
class Explanation(DataClassDictMixin):
    """Full audit trail for how :class:`ModelTree` produced a query result.

    Returned by :meth:`ModelTree.get_explanation`. Each element in
    ``contributions`` shows the raw quality from one model; ``output`` is
    the final blended result.

    Attributes
    ----------
    contributions :
        Per-model contributions in priority order.
    output :
        Final blended quality, or ``None`` if no model covered the point.
    termination :
        Index into ``contributions`` at which alpha saturation occurred.
        The query ignored every contribution at or after this index.

    Notes
    -----
    If ``termination`` is ``None`` the blend used every contribution.
    """

    contributions: list[ModelContribution]
    output: Quality | None
    termination: int | None

    def __rich__(self) -> Tree:
        """Return a :class:`rich.tree.Tree` showing per-model contributions."""
        if not self.output:
            return Tree("[red]No model coverage for query point.[/red]")

        root = Tree(f"[bold white]{self.output}[/bold white]")

        for i, contribution in enumerate(self.contributions):
            is_active = self.termination is None or i < self.termination
            colour = "green" if is_active else "red"
            node = root.add(
                f"[{colour}]Model {i} (priority = {contribution.priority})[/{colour}]"
            )
            node.add(f"Quality: {contribution.quality}")

        return root


class MeshModel:
    """One tetrahedral mesh velocity model.

    Wraps a compiled Rust :class:`PyMeshModel` and exposes spatial quality
    queries together with a rich display interface.

    Notes
    -----
    A ``MeshModel`` becomes *consumed* once you pass it to
    :class:`ModelTree`.  Calling :meth:`query` or :attr:`aabb` on a consumed
    instance raises :class:`ValueError`.

    See Also
    --------
    ModelTree : Combines multiple ``MeshModel`` instances with priority blending.
    nzcvm.models.mesh.make_mesh : Build a compatible ``UnstructuredGrid``.
    """

    def __init__(self, raw: Any) -> None:
        """
        Parameters
        ----------
        raw :
            Compiled Rust ``PyMeshModel`` object built by
            :class:`nzcvm.nzcvm.MeshModelBuilder`.
        """
        self._raw = raw

    @classmethod
    def from_path(cls, path: Path) -> Self:
        mesh_dataset = TetrahedralMeshSchema.from_dataset(xr.load_dataset(path))

        return cls(_mesh_model_from_tetra(mesh_dataset))

    @classmethod
    def from_mesh(
        cls,
        mesh: TetrahedralMesh,
        name: str | None = None,
    ) -> Self:
        """Build a :class:`MeshModel` from a :class:`~nzcvm.models.mesh.TetrahedralMesh`.

        Parameters
        ----------
        mesh :
            A :class:`~nzcvm.models.mesh.TetrahedralMesh` with the NZCVM cell and
            field data layout (see :func:`nzcvm.models.mesh.make_mesh`).
        name :
            Optional human-readable name.  Takes precedence over the mesh's
            ``name`` attribute.

        Returns
        -------
        MeshModel
            The model wrapping *mesh*.

        See Also
        --------
        nzcvm.models.mesh.make_mesh : Create a compatible :class:`~nzcvm.models.mesh.TetrahedralMesh`.
        ModelTree : Combine multiple ``MeshModel`` instances for priority-blended queries.
        """
        return cls(_mesh_model_from_tetra(mesh, name=name))

    @property
    def name(self) -> str:
        """Human-readable name assigned at construction time."""
        name = self._raw.name
        assert isinstance(name, str)
        return name

    @property
    def priority(self) -> int:
        """int: Model priority lower number = higher priority in a :class:`ModelTree`."""
        priority = self._raw.priority
        assert isinstance(priority, int)
        return priority

    @property
    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box of this mesh.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            A pair ``(min_xyz, max_xyz)`` of shape-``(3,)`` float32 arrays.
        """
        return self._raw.aabb()  # type: ignore[no-any-return]

    def query(self, x: Any, y: Any, z: Any) -> Quality | None:
        """Query material properties at one point.

        Parameters
        ----------
        x, y, z :
            Coordinates in the model's projected CRS (metres).

        Returns
        -------
        Quality or None
            Quality at ``(x, y, z)``, or ``None`` if outside this mesh.

        Raises
        ------
        ValueError
            If a :class:`ModelTree` has already consumed this ``MeshModel``.
        """
        quality_dict = self._raw.query(x, y, z)
        return Quality.from_dict(quality_dict) if quality_dict is not None else None

    def view(self) -> Tree:
        """Return a :class:`rich.tree.Tree` summary of this mesh model."""
        data = self._raw.view()
        label = data.get("name") or f"MeshModel {data['id']}"
        tree = Tree(f"[bold]MeshModel[/bold] [cyan]{label!r}[/cyan]")
        tree.add(f"Priority: {data['priority']}")
        size_mb = round(data["size"] * MB)
        if size_mb > 1024:
            tree.add(f"[red]Size: {size_mb:,} MB[/red]")
        else:
            tree.add(f"Size: {size_mb:,} MB")
        b = data["bounds"]
        tree.add(
            f"Bounds: [X: {b[0]:.0f}–{b[3]:.0f}, "
            f"Y: {b[1]:.0f}–{b[4]:.0f}, "
            f"Z: {b[2]:.0f}–{b[5]:.0f}]"
        )
        transform_str = "None" if data["transform"] is None else "Active"
        tree.add(f"Transform: {transform_str}")
        return tree

    def __rich_console__(
        self, _console: Console, _options: ConsoleOptions
    ) -> RenderResult:
        """Render this mesh model as a rich tree for ``rich.print``.

        Yields
        ------
        rich.tree.Tree
            The metadata tree rich should display for this model.
        """
        yield self.view()


@dataclass
class ModelTree:
    """A velocity model backed by a Rust BVH tree of tetrahedral meshes.

    Wraps one or more :class:`MeshModel` instances (or zarr mesh stores)
    into a priority-ordered spatial index.  Queries return blended
    :class:`Quality` values at arbitrary 3D coordinates.

    Notes
    -----
    Lower priority numbers take precedence. When multiple models cover the
    same point their qualities are alpha-composited until the cumulative
    alpha reaches 1.0.

    See Also
    --------
    ModelTree.load_models : Build a model tree from a list of paths.
    ModelTree.from_mesh : Build from an in-memory :class:`~nzcvm.models.mesh.TetrahedralMesh`.
    ModelTree.query : Single-point quality query.
    ModelTree.query_many : Vectorised multi-point query returning an xarray Dataset.
    """

    inner: PyModelTree

    @classmethod
    def load_models(cls, models: Iterable[Path]) -> Self:
        """Load a velocity model from one or more mesh stores.

        Parameters
        ----------
        models : iterable of path
            Paths to individual meshes, each an xarray dataset written by
            ``to_zarr`` (see :func:`nzcvm.models.mesh.mesh_encoding`). A
            directory of meshes isn't expanded, so pass each mesh.

        Returns
        -------
        ModelTree
            The model tree built from the paths supplied.

        Examples
        --------
        Load every mesh in a directory (requires data files to exist):

        >>> from pathlib import Path
        >>> ModelTree.load_models(Path("/path/to/models").glob("*.zarr"))  # doctest: +SKIP
        """

        mesh_models = []
        for p in models:
            mesh_models.append(MeshModel.from_path(p)._raw)

        raw = nzcvm.model_tree(mesh_models)
        return cls(raw)

    @classmethod
    def from_mesh(cls, mesh_model: TetrahedralMesh) -> Self:
        """Build a :class:`ModelTree` from one in-memory :class:`~nzcvm.models.mesh.TetrahedralMesh`.

        Parameters
        ----------
        mesh_model :
            A :class:`~nzcvm.models.mesh.TetrahedralMesh` with the NZCVM cell and
            field data layout (see :func:`nzcvm.models.mesh.make_mesh`).

        Returns
        -------
        ModelTree
            A single-mesh tree containing *mesh_model*.

        See Also
        --------
        ModelTree.load_models : Load from zarr mesh stores on disk.
        nzcvm.models.mesh.make_mesh : Create a compatible :class:`~nzcvm.models.mesh.TetrahedralMesh`.
        """
        raw_mesh_model = _mesh_model_from_tetra(mesh_model)
        raw_model_tree = nzcvm.model_tree([raw_mesh_model])
        return cls(raw_model_tree)

    @property
    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box of all meshes in the model.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            A pair ``(min_xyz, max_xyz)`` of shape-``(3,)`` float32 arrays.
            ``z`` holds negated elevation. A depth-queried mesh contributes
            the elevation range it can occupy.
        """
        return self.inner.aabb()

    def query(
        self,
        x: Any,
        y: Any,
        z: Any,
        depth: Any,
        *,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Quality | None:
        """Query material properties at one point.

        Parameters
        ----------
        x, y, z :
            Coordinates in the model's projected CRS, ``z`` positive down.
        depth :
            Depth of the point below the topography, which depth-queried
            meshes read in place of ``z``.
        model_range :
            Restricts the query to models whose priority falls within this
            range.  Defaults to :attr:`ModelRange.ALL`.

        Returns
        -------
        Quality or None
            Blended quality, or ``None`` if the point lies outside all
            mesh models in the requested priority range.

        See Also
        --------
        ModelTree.query_many : Vectorised query for arrays of coordinates.
        ModelTree.query_stats : Query with BVH traversal diagnostics.
        ModelTree.get_explanation : Query with per-model contribution details.
        """
        lo, hi = model_range.value
        quality_dict = self.inner.query(x, y, z, depth, lo, hi)
        return Quality.from_dict(quality_dict) if quality_dict is not None else None

    def query_stats(self, x: Any, y: Any, z: Any, depth: Any) -> QueryStats:
        """Query one point and return traversal diagnostics.

        Parameters
        ----------
        x, y, z :
            Coordinates in the model's projected CRS (metres).
        depth :
            Depth of the point below the topography (metres).

        Returns
        -------
        QueryStats
            Traversal counters and the blended result for the query point.

        See Also
        --------
        ModelTree.query : Query without diagnostics.
        """
        return QueryStats.from_dict(self.inner.query_stats(x, y, z, depth))

    def get_explanation(self, x: Any, y: Any, z: Any, depth: Any) -> Explanation:
        """Return a full :class:`Explanation` for a single-point query.

        Parameters
        ----------
        x, y, z :
            Coordinates in the model's projected CRS (metres).
        depth :
            Depth of the point below the topography (metres).

        Returns
        -------
        Explanation
            Per-model contributions and the blended result for the point.

        See Also
        --------
        ModelTree.explain : Pretty-print the explanation to the terminal.
        """
        return Explanation.from_dict(self.inner.explain(x, y, z, depth))

    def explain(self, x: float, y: float, z: float, depth: float) -> None:
        """Pretty-print the blending explanation for a query point.

        Prints a rich-formatted tree to stdout showing each model's
        contribution and whether the final blend used it.

        Parameters
        ----------
        x, y, z :
            Coordinates in the model's projected CRS (metres).
        depth :
            Depth of the point below the topography (metres).

        See Also
        --------
        ModelTree.get_explanation : Return the explanation as a Python object.
        """
        explanation = self.get_explanation(x, y, z, depth)
        rich.print(explanation)
        if len(explanation.contributions) > 1:
            rich.print(
                "Qualities alpha-blended together until exhaustion "
                "or combined quality alpha ~ 1.0"
            )

    def _query_many_raw(
        self,
        x: Any,
        y: Any,
        z: Any,
        depth: Any,
        model_range: ModelRange = ModelRange.ALL,
    ) -> np.ndarray:
        """Vectorised query returning a raw float32 array.

        Parameters
        ----------
        x, y, z :
            Arrays of coordinates.
        depth :
            Array of depths below the topography, the same shape.
        model_range :
            Restricts the query to models whose priority falls within this
            range.  Defaults to :attr:`ModelRange.ALL`.

        Returns
        -------
        numpy.ndarray
            Float32 array of shape ``(*x.shape, 6)`` with columns ordered as
            ``[rho, vp, vs, qp, qs, alpha]``.  Rows for points outside every
            matching model are zero.

        See Also
        --------
        ModelTree.query_many : Same query returning a labelled xarray Dataset.
        """
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        z = np.asarray(z, dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        if not x.shape == y.shape == z.shape == depth.shape:
            raise ValueError(
                f"x, y, z, depth must have the same shape; "
                f"got x={x.shape}, y={y.shape}, z={z.shape}, depth={depth.shape}"
            )
        orig_shape = x.shape
        n = x.size
        lo, hi = model_range.value
        params = QueryParams(lo, hi)
        # Rust fills a zeroed, C-contiguous (N, 6) buffer in place.
        out = np.zeros((n, 6), dtype=np.float32)
        coords = QueryCoordinates(x.ravel(), y.ravel(), z.ravel(), depth.ravel())
        self.inner.query_many(out, coords, params)
        return out.reshape(orig_shape + (6,))

    def query_many(
        self,
        x: xr.DataArray,
        y: xr.DataArray,
        z: xr.DataArray,
        depth: xr.DataArray,
        *,
        model_range: ModelRange = ModelRange.ALL,
    ) -> Qualities | xr.Dataset:
        """Vectorised query returning a labelled :class:`xarray.Dataset`.

        Parameters
        ----------
        x, y, z :
            Arrays of coordinates, broadcastable to a common shape with any
            dims, such as a 1-D ``point`` dim or the ``(i, j, k)`` grid dims.
        depth :
            Depths below the topography, broadcastable to the same shape.
        model_range :
            Restricts the query to models whose priority falls within this
            range.  Defaults to :attr:`ModelRange.ALL`.

        Returns
        -------
        Qualities or xarray.Dataset
            One variable per component on the broadcast dims of the inputs.
            The result is a :class:`Qualities` dataset when those dims are
            ``(i, j, k)``, and a plain :class:`xarray.Dataset` otherwise.

        See Also
        --------
        ModelTree.query : Same query logic outside of the pipeline
        """
        if not _share_layout(x, y, z, depth):
            return self._query_many_aligned(x, y, z, depth, model_range)
        # The variables of one grid share their dims and coordinates, so
        # broadcasting and aligning them wouldn't change anything.
        values = self._query_many_raw(
            x.data, y.data, z.data, depth.data, model_range=model_range
        )
        # Each component is a strided view of the (..., 6) result.
        components = {
            name: values[..., column] for column, name in enumerate(COMPONENTS)
        }
        # The Qualities dims are (i, j, k), so only grid-shaped queries (as
        # from the pipeline) can become Qualities.
        if x.dims == DIMS:
            return make_qualities(components, x.coords)
        return xr.Dataset(
            {name: (x.dims, array) for name, array in components.items()},
            coords=x.coords,
        )

    def _query_many_aligned(
        self,
        x: xr.DataArray,
        y: xr.DataArray,
        z: xr.DataArray,
        depth: xr.DataArray,
        model_range: ModelRange,
    ) -> Qualities | xr.Dataset:
        """:meth:`query_many` on inputs that need broadcasting or aligning."""
        x, y, z, depth = xr.broadcast(x, y, z, depth)
        darr = xr.apply_ufunc(
            self._query_many_raw,
            x,
            y,
            z,
            depth,
            input_core_dims=[[], [], [], []],
            output_core_dims=[["component"]],
            kwargs={"model_range": model_range},
        )
        dset = darr.assign_coords(component=list(Component)).to_dataset(dim="component")
        if dset.vs.dims == DIMS:
            return make_qualities(dset.data_vars)
        return dset

    def view(self) -> Tree:
        """Return a :class:`rich.tree.Tree` representation of the model tree."""
        data = self.inner.view()

        total_size_mb = round(data["size"] * MB)
        tree = Tree(f"Model Tree (Total Size: {total_size_mb:,} MB)")

        for m in data["models"]:
            m_id = m["id"]
            embedded_name = m.get("name") or ""
            name = embedded_name or f"Model {m_id}"

            branch = tree.add(f"{name} (ID: {m_id})")
            size_mb = round(m["size"] * MB)
            branch.add(f"Priority: {m['priority']}")

            if size_mb > 1024:
                branch.add(f"[red]Size: {size_mb:,} MB[/red]")
            else:
                branch.add(f"Size: {size_mb:,} MB")

            b = m["bounds"]
            branch.add(
                f"Bounds: [X: {b[0]:.0f}-{b[3]:.0f}, Y: {b[1]:.0f}-{b[4]:.0f}, Z: {b[2]:.0f}-{b[5]:.0f}]"
            )

            transform_str = "None" if m["transform"] is None else "Active"
            branch.add(f"Transform: {transform_str}")

        return tree

    def __getstate__(self):
        # When standard pickle hits this object, bypass pickling the Rust object
        state = self.__dict__.copy()

        state["inner"] = registry.pickle_pass(self.inner)
        return state

    def __setstate__(self, state):
        # When unpickling, swap the key back for the live object reference
        self.__dict__.update(state)
        key = state["inner"]
        self.inner = registry.REGISTRY[key]


def _mesh_model_from_tetra(
    mesh_model: TetrahedralMesh,
    name: str | None = None,
) -> Any:
    """Build a PyMeshModel from a :class:`~nzcvm.models.mesh.TetrahedralMesh`."""
    connectivity = mesh_model.connectivity.values
    name = name if name is not None else mesh_model.name

    # A mesh has one field type. The per-cell column predates that.
    model_types = mesh_model.model_type.values
    if len(model_types) == 0:
        raise ValueError(f"Model {name!r} has no cells")
    if not (model_types == model_types[0]).all():
        raise ValueError(
            f"Model {name!r} mixes cell model types {np.unique(model_types).tolist()}. "
            "A mesh must use one."
        )

    try:
        model_type = ModelType(model_types[0])
    except ValueError:
        raise ValueError(
            f"Model {name!r} has unknown model type {model_types[0]}"
        ) from None

    if model_type == ModelType.DEPTH_PROFILE and not mesh_model.has_depth_profile:
        raise ValueError(f"Model {name!r} is a depth-profile mesh but has no profile")

    points = np.c_[mesh_model.x.values, mesh_model.y.values, mesh_model.z.values]
    priority = mesh_model.priority.isel(j=0).item()
    vertical = Vertical(mesh_model.attrs["vertical"])
    builder = nzcvm.MeshModelBuilder(
        points, connectivity, priority, str(vertical), mesh_model.attrs["aabb"]
    )
    builder = builder.name(name)
    transform = mesh_model.attrs.get("transform")
    if transform is not None:
        builder.transform(np.array(transform, dtype=np.float32))

    try:
        match model_type:
            case ModelType.INTERPOLATE:
                qualities = np.c_[
                    mesh_model.rho.values,
                    mesh_model.vp.values,
                    mesh_model.vs.values,
                    mesh_model.qp.values,
                    mesh_model.qs.values,
                    mesh_model.alpha.values,
                ]
                return builder.interpolated(qualities)
            case ModelType.DEPTH_PROFILE:
                layers = np.c_[
                    mesh_model.profile_rho.values,
                    mesh_model.profile_vp.values,
                    mesh_model.profile_vs.values,
                    mesh_model.profile_qp.values,
                    mesh_model.profile_qs.values,
                ]
                return builder.depth_profile(
                    mesh_model.alpha.values,
                    mesh_model.depth.values,
                    mesh_model.profile_top.values,
                    layers,
                )
    except ValueError as e:
        e.add_note(f"While building model: {mesh_model.name!r}")
        raise


def _share_layout(*arrays: Any) -> bool:
    """Whether *arrays* are data arrays on the same dims, shape and coordinates.

    The variables of one dataset are, so a query on them needs no
    broadcasting or aligning.
    """
    first = arrays[0]
    if not all(isinstance(array, xr.DataArray) for array in arrays):
        return False
    coords = first.coords.variables
    return all(
        array.dims == first.dims
        and array.shape == first.shape
        and array.coords.variables.keys() == coords.keys()
        and all(array.coords.variables[name] is coords[name] for name in coords)
        for array in arrays[1:]
    )
