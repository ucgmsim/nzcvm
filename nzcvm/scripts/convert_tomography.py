"""Convert a CSV tomography model to a zarr tetrahedral mesh."""

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import shapely
import typer
from pyproj import CRS, Transformer
from scipy.spatial.transform import Rotation

from nzcvm import plugins
from nzcvm.coordinates import (
    DEFAULT_CRS,
    Affine,
    affine,
    reflect_x,
    scale,
    translate,
)
from nzcvm.models.mesh import ModelType as CellModel
from nzcvm.models.mesh import TetrahedralMesh, Vertical, make_mesh, mesh_encoding
from nzcvm.nzcvm import morton_encode  # ty: ignore[unresolved-import]
from nzcvm.scripts._crs import CRSOption

CRS_NZTM = CRS.from_epsg(2193)
CRS_WGS = CRS.from_epsg(4326)
CRS_NZGD49 = CRS.from_epsg(4272)
CRS_UTM60S = CRS.from_epsg(32760)
CRS_NZGD2000 = CRS.from_epsg(4167)


def _project_origin(
    lon: float, lat: float, from_crs: CRS, to_crs: CRS
) -> tuple[float, float]:
    """Project a lon/lat origin into *to_crs* using ``always_xy=True``."""
    tr = Transformer.from_crs(from_crs, to_crs, always_xy=True)
    return tr.transform(lon, lat)


def _ep_affine(origin_crs: CRS) -> Affine:
    ox, oy = _project_origin(172.9037, -41.7638, origin_crs, CRS_NZTM)

    inv = (
        affine(Rotation.from_rotvec([0, 0, 140.0], degrees=True).as_matrix())
        @ reflect_x(dims=3)
        @ scale(1 / 1000.0, 1 / 1000.0, 1 / 1000.0)
        @ translate(-ox, -oy, z=0.0)
    )
    return inv


_EP2010_INV = _ep_affine(CRS_NZGD49)
_EP2020_INV = _ep_affine(CRS_NZGD2000)

_db2025_ox, _db2025_oy = _project_origin(177.0, -39.7499, CRS_WGS, CRS_UTM60S)
DB2025_INV_AFFINE: Affine = (
    affine(Rotation.from_rotvec([0, 0, -35.0], degrees=True).as_matrix())
    @ scale(1 / 1000.0, 1 / 1000.0, 1 / 1000.0)
    @ translate(-_db2025_ox, -_db2025_oy, z=0.0)
)
DB2025_CRS_TRANSFORMER = Transformer.from_crs(CRS_UTM60S, CRS_NZTM, always_xy=True)


@dataclass
class TomographyModel:
    """How to read one tomography model's table, and where its grid lies.

    The string fields give the table's column names.  The grid is rectilinear in
    the model's own frame, in kilometres, with ``z`` the depth below sea level.
    """

    latitude: str
    longitude: str
    x: str
    y: str
    z: str
    rho: str
    vp: str
    vs: str
    #: Explicit analytical inverse of ``affine``; avoids numerical errors from
    #: ``np.linalg.inv``.  Maps :attr:`crs` (metres, ``z`` positive down)
    #: into the model's frame, and populates the ``transform`` field of the
    #: mesh.
    affine_inverse: Affine
    # Some models don't contain a qp/qs column, so prefill where that makes sense.
    qp: str = "qp"
    qs: str = "qs"
    # Opacity, for a model that blends into the one beneath it. Without it, 1.
    alpha: str = "alpha"
    #: The projected CRS :attr:`affine_inverse` maps from.
    crs: CRS = field(default_factory=lambda: CRS(DEFAULT_CRS))
    #: Keyword arguments :func:`pandas.read_csv` reads the table with.
    read_kwargs: dict[str, Any] = field(default_factory=dict)


#: Every tomography model ``nzcvm tomography convert`` reads, by name.  Add one
#: with :func:`register_model`.
MODELS: dict[str, TomographyModel] = {}


def register_model(name: str, model: TomographyModel) -> None:
    """Register a tomography model for ``nzcvm tomography convert`` to read.

    A plugin package registers its models from a module it lists under the
    ``nzcvm.tomography_models`` entry-point group (see :mod:`nzcvm.plugins`).

    Parameters
    ----------
    name :
        The name the command takes the model by.
    model :
        How to read it.

    Raises
    ------
    ValueError
        If a model already has *name*.
    """
    if name in MODELS:
        raise ValueError(f"A tomography model is already registered as {name!r}.")
    MODELS[name] = model


def tet_connectivity(ni: int, nj: int, nk: int) -> np.ndarray:
    """Split each voxel of an ``(ni, nj, nk)`` grid into five tetrahedra.

    Neighbouring voxels have to agree on the diagonal they share, or the
    tetrahedra leave cracks instead of tiling the volume. Alternating the
    split on the parity of ``i + j + k`` is what makes them agree.

    Parameters
    ----------
    ni, nj, nk :
        Number of grid points along each axis.

    Returns
    -------
    numpy.ndarray
        ``(5 * (ni-1) * (nj-1) * (nk-1), 4)`` array of vertex indices into the
        flattened grid.
    """
    i, j, k = (a.ravel() for a in np.indices((ni - 1, nj - 1, nk - 1), dtype=np.int64))

    def vertex(di: int, dj: int, dk: int) -> np.ndarray:
        return (i + di) * (nj * nk) + (j + dj) * nk + (k + dk)

    # fmt: off
    v000, v100, v010, v110 = vertex(0,0,0), vertex(1,0,0), vertex(0,1,0), vertex(1,1,0)
    v001, v101, v011, v111 = vertex(0,0,1), vertex(1,0,1), vertex(0,1,1), vertex(1,1,1)

    even = [
        (v000, v100, v010, v001), (v110, v100, v010, v111),
        (v101, v100, v001, v111), (v011, v010, v001, v111),
        (v100, v010, v001, v111),
    ]
    odd = [
        (v100, v000, v110, v101), (v010, v000, v110, v011),
        (v001, v000, v101, v011), (v111, v110, v101, v011),
        (v000, v110, v101, v011),
    ]
    # fmt: on

    is_even = (i + j + k) % 2 == 0
    # Filled one tetrahedron at a time: stacking all ten patterns first needs
    # room for three copies of the output at once, and a country-sized
    # tomography grid runs to tens of millions of tetrahedra.
    connectivity = np.empty((len(i), 5, 4), dtype=np.int64)
    for slot, (even_tet, odd_tet) in enumerate(zip(even, odd, strict=True)):
        for corner, (e, o) in enumerate(zip(even_tet, odd_tet, strict=True)):
            np.copyto(connectivity[:, slot, corner], o)
            np.copyto(connectivity[:, slot, corner], e, where=is_even)
    return connectivity.reshape(-1, 4)


def _warn_outside_area_of_use(
    name: str, world: np.ndarray, model_crs: CRS, mesh_crs: CRS
) -> None:
    """Warn if some of *world* (in *model_crs*) is outside *mesh_crs*'s area of use.

    The conversion still runs, but a projection is distorted, or plain wrong,
    away from the area it is defined for.
    """
    area = mesh_crs.area_of_use
    if area is None:
        return
    lon, lat = Transformer.from_crs(model_crs, CRS_WGS, always_xy=True).transform(
        world[:, 0], world[:, 1]
    )
    # Measured east from the area's western edge, so an area that crosses the
    # antimeridian doesn't need a special case.
    width = (area.east - area.west) % 360.0 or 360.0
    east = (lon - area.west) % 360.0
    if np.any(east > width) or np.any(lat < area.south) or np.any(lat > area.north):
        warnings.warn(
            f"{name} extends outside the area of use of {mesh_crs.to_string()} "
            f"({area.west}, {area.south}, {area.east}, {area.north}), so its "
            "converted nodes may be distorted there.",
            stacklevel=3,
        )


def data_frame_to_mesh(
    name: str,
    df: pd.DataFrame,
    tomography_model: TomographyModel,
    crs: CRS | str | None = None,
    priority: int = np.iinfo(np.uint8).max,
    geometry: shapely.Geometry | None = None,
) -> TetrahedralMesh:
    """Tetrahedralise a tomography table.

    In the model's own CRS, the vertices stay in its frame and the mesh's
    ``transform`` maps query points into it.  In any other CRS, each vertex is
    converted from the model's CRS into *crs*, at the depth the frame gives
    it, and the mesh has no ``transform``.  A model that extends outside the
    area of use of *crs* still converts, with a :class:`UserWarning`.

    Parameters
    ----------
    name :
        Name of the mesh.
    df :
        The table, with the columns *tomography_model* names.
    tomography_model :
        How to read the table.
    crs :
        Projected CRS of the mesh.  Defaults to the model's,
        :attr:`TomographyModel.crs`.
    priority :
        Priority of the mesh, which is under every mesh with a lower one.
        Defaults to the lowest there is.
    geometry :
        Footprint of the mesh in *crs*. A velocity model that it doesn't meet
        skips the mesh. Without it, every velocity model loads the mesh.

    Returns
    -------
    TetrahedralMesh
        The mesh, which records *crs*.

    Raises
    ------
    ValueError
        If the table isn't a rectilinear grid in the model's frame, or a node
        doesn't convert into *crs*.
    """
    rho = (df[tomography_model.rho] * 1000).to_numpy()
    vp = (df[tomography_model.vp] * 1000).to_numpy()
    vs = (df[tomography_model.vs] * 1000).to_numpy()

    if tomography_model.qs not in df.columns:
        qs = 0.05 * vs
    else:
        qs = df[tomography_model.qs].to_numpy()

    if tomography_model.qp not in df.columns:
        qp = 2.0 * qs
    else:
        qp = df[tomography_model.qp].to_numpy()

    if tomography_model.alpha not in df.columns:
        alpha = np.ones(len(df))
    else:
        alpha = df[tomography_model.alpha].to_numpy()

    model_x = df[tomography_model.x].to_numpy()
    model_y = df[tomography_model.y].to_numpy()
    model_z = df[tomography_model.z].to_numpy()

    nz = len(np.unique_values(model_z))
    ny = len(np.unique_values(model_y))
    nx = len(np.unique_values(model_x))
    n_points = len(model_x)
    if nz * nx * ny != n_points:
        raise ValueError(
            f"Model is not a curvilinear grid, dimensions ({nx}, {ny}, {nz}) inconsistent with number of points ({n_points})."
        )

    modeller_points = np.stack((model_x, model_y, model_z))
    sorter = np.lexsort(modeller_points)

    points = np.c_[model_x, model_y, model_z]
    points = points[sorter]
    rho = rho[sorter]
    vp = vp[sorter]
    vs = vs[sorter]
    qp = qp[sorter]
    qs = qs[sorter]
    alpha = alpha[sorter]

    naive_idx = tet_connectivity(nz, ny, nx)

    z_idx, y_idx, x_idx = np.indices((nz, ny, nx), dtype=np.uint64)
    z_flat = z_idx.flatten()
    y_flat = y_idx.flatten()
    x_flat = x_idx.flatten()

    # z takes the lowest bit of each triple of the code, then y, then x.
    morton_codes = morton_encode(z_flat, y_flat, x_flat)
    morton_sorter = np.argsort(morton_codes)

    inverse_map = np.empty_like(morton_sorter)
    inverse_map[morton_sorter] = np.arange(len(morton_sorter))

    points = points[morton_sorter]
    connectivity = inverse_map[naive_idx]

    field_data = {
        "rho": rho[morton_sorter].astype(np.float32),
        "vp": vp[morton_sorter].astype(np.float32),
        "vs": vs[morton_sorter].astype(np.float32),
        "qp": qp[morton_sorter].astype(np.float32),
        "qs": qs[morton_sorter].astype(np.float32),
        "alpha": alpha[morton_sorter].astype(np.float32),
    }
    num_cells = len(connectivity)
    model_type = np.full(num_cells, CellModel.INTERPOLATE, dtype=np.uint8)

    # The vertices are in the model's local frame. Its bounds go in world
    # coordinates, mapped back through the inverse of the world-to-local map.
    local = np.c_[points, np.ones(len(points))]
    to_local = np.asarray(tomography_model.affine_inverse, dtype=np.float64)
    world = local @ np.linalg.inv(to_local).T

    mesh_crs = tomography_model.crs if crs is None else CRS(crs)
    if mesh_crs == tomography_model.crs:
        field_data["transform"] = tomography_model.affine_inverse.astype(np.float32).T
    else:
        # The frame is affine in the model's CRS only, so convert each vertex
        # into the mesh's CRS and drop the frame.
        _warn_outside_area_of_use(name, world, tomography_model.crs, mesh_crs)
        x, y = Transformer.from_crs(
            tomography_model.crs, mesh_crs, always_xy=True
        ).transform(world[:, 0], world[:, 1])
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(
                f"Some of {name}'s nodes don't convert from "
                f"{tomography_model.crs.to_string()} into {mesh_crs.to_string()}."
            )
        world = np.c_[x, y, world[:, 2]]
        points = world
    aabb = [*world[:, :3].min(axis=0), *world[:, :3].max(axis=0)]

    return make_mesh(
        name=name,
        vertical=Vertical.ELEVATION,
        aabb=aabb,
        points=points,
        connectivity=connectivity,
        cell_data={
            "model_type": model_type,
            "priority": np.full(num_cells, priority, dtype=np.uint8),
        },
        field_data=field_data,
        geometry=geometry,
        crs=mesh_crs,
    )


register_model(
    "ep2020",
    TomographyModel(
        latitude="Latitude",
        longitude="Longitude",
        x="x(km)",
        y="y(km)",
        z="Depth(km_BSL)",
        rho="Density",
        vp="Vp",
        vs="Vs",
        # EP2020 publishes Qp and Qs as separate tables on the velocity grid.
        # ``convert --qp/--qs`` joins them on. Without them, Q follows Vs.
        qp="Qp",
        qs="Qs",
        affine_inverse=_EP2020_INV,
        crs=CRS_NZTM,
        read_kwargs={"header": 1, "sep": r"\s+"},
    ),
)

# After the built-in models, so a plugin can't take their names.
plugins.load_plugins(plugins.TOMOGRAPHY_MODELS)


def join_q_table(
    df: pd.DataFrame,
    q_table: pd.DataFrame,
    column: str,
    tomography_model: TomographyModel,
) -> pd.DataFrame:
    """Join the *column* of a Q table onto the velocity table, node by node.

    EP2020's Qp and Qs tables list the same nodes as the velocity table, in
    the same ``x``, ``y``, ``z`` columns printed to the same precision, so
    the nodes match exactly.

    Raises
    ------
    ValueError
        If the Q table has no *column*, or its nodes don't match the velocity
        table's one to one.
    """
    keys = [tomography_model.x, tomography_model.y, tomography_model.z]
    if column not in q_table.columns:
        raise ValueError(
            f"Q table has no {column!r} column, only {list(q_table.columns)}."
        )
    if q_table.duplicated(keys).any():
        raise ValueError(f"Q table lists some {column} nodes more than once.")
    joined = df.merge(q_table[[*keys, column]], on=keys, how="left", validate="1:1")
    missing = int(joined[column].isna().sum())
    if missing:
        raise ValueError(
            f"Q table has no {column} at {missing} of {len(df)} velocity nodes."
        )
    return joined


def _registered_model(name: str) -> str:
    """Reject a model name that :data:`MODELS` doesn't have."""
    if name not in MODELS:
        raise typer.BadParameter(
            f"No tomography model {name!r}. Registered: {', '.join(sorted(MODELS))}."
        )
    return name


app = typer.Typer(
    help="Convert a CSV-like tomography model to a zarr tetrahedral mesh."
)


@app.command()
def convert(
    model: Annotated[
        Path,
        typer.Argument(
            help="CSV-like readable tomography model.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    output: Annotated[
        Path, typer.Argument(help="Output path for the converted model.")
    ],
    model_type: Annotated[
        str,
        typer.Argument(
            help="Registered model to read the table as, such as ep2020.",
            callback=_registered_model,
        ),
    ] = "ep2020",
    qp: Annotated[
        Path | None,
        typer.Option(
            help="Qp table on the same grid as the model. Without it, Qp = 2 Qs.",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    qs: Annotated[
        Path | None,
        typer.Option(
            help="Qs table on the same grid as the model. Without it, Qs = 50 Vs (Vs in km/s).",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    crs: CRSOption = DEFAULT_CRS,
) -> None:
    """Entry point for the ``nzcvm tomography convert`` command.

    In the model's own CRS the mesh keeps the model's frame.  In another,
    each node is converted into it from the model's CRS.
    """
    column_keys = MODELS[model_type]
    read_kwargs = column_keys.read_kwargs
    df = pd.read_csv(model, **read_kwargs)

    for q_path, column in ((qp, column_keys.qp), (qs, column_keys.qs)):
        if q_path is not None:
            q_table = pd.read_csv(q_path, **read_kwargs)
            df = join_q_table(df, q_table, column, column_keys)

    mesh = data_frame_to_mesh(model.stem, df, column_keys, crs)
    mesh.to_zarr(output, mode="w", encoding=mesh_encoding(mesh))
