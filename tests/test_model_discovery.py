"""Tests for how :class:`~nzcvm.layers.query.QueryLayer` finds and selects models.

The layer used to find models with ``rglob`` and read each one's footprint
through :func:`xarray.open_dataset`. These tests compare the faster walk and the
attribute read with them, with the old code inlined as the reference.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import shapely
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st

from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.layers.query import _find_models, _model_intersects_geometry
from nzcvm.models.mesh import mesh_encoding, read_mesh_geometry
from tests.test_construct_mesh import SIDE, _mesh


def _reference_find_models(model_path: Path, globs: list[str]) -> list[Path]:
    """Model discovery as QueryLayer did it before ``_find_models``."""
    return sorted({p for glob in globs for p in model_path.rglob(glob)})


def _reference_intersects(model_path: Path, geometry: shapely.Geometry) -> bool:
    """The footprint check as QueryLayer did it before ``read_mesh_geometry``."""
    with xr.open_dataset(model_path) as model:
        model_geometry = model.attrs.get("geometry")
        if model_geometry is None:
            return True
        return shapely.intersects(shapely.from_wkb(model_geometry), geometry)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _fake_store(path: Path, chunks: int = 20) -> None:
    """A directory shaped like a zarr store: metadata and chunk directories."""
    path.mkdir(parents=True)
    (path / "zarr.json").write_text("{}")
    for name in ("x", "y", "connectivity"):
        for chunk in range(chunks):
            (path / name / "c" / str(chunk)).mkdir(parents=True)
            (path / name / "c" / str(chunk) / "0").write_bytes(b"")


@pytest.fixture()
def model_tree(tmp_path: Path) -> Path:
    """Stores at the top level, in nested and symlinked folders, among other files."""
    root = tmp_path / "models"
    # A folder of stores outside the model path, linked into it.
    _fake_store(tmp_path / "elsewhere" / "Linked.zarr")
    (root / "linked").parent.mkdir(parents=True)
    (root / "linked").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    for store in (
        "tomography.zarr",
        "basins/canterbury/Canterbury.zarr",
        "basins/canterbury/Banks.zarr",
        "basins/wellington/Wellington.zarr",
        "basins/.hidden.zarr",
        "offshore/a/b/c/deep.zarr",
    ):
        _fake_store(root / store)
    (root / "basins" / "notes.txt").write_text("")
    (root / "basins" / "loose.zarr").write_text("")  # a file that matches
    (root / "empty").mkdir()
    # A store reached through a symlink, and a loop back to the root.
    (root / "alias.zarr").symlink_to(root / "tomography.zarr")
    (root / "basins" / "loop").symlink_to(root, target_is_directory=True)
    return root


@pytest.mark.parametrize(
    "globs",
    [
        ["*.zarr"],
        ["Canterbury.zarr"],
        ["*.zarr", "Banks.zarr"],
        ["canterbury/*.zarr"],
        ["basins/*/*.zarr"],
        ["*.txt", "*.zarr"],
        ["*.vtkhdf"],
        # Through a symlinked folder, which rglob follows for a literal segment.
        ["linked/*.zarr"],
        ["loop/*.zarr"],
        ["*/*.zarr"],
        # Parent segments, and a trailing slash for directories only.
        ["../models/*.zarr"],
        ["canterbury/../wellington/*.zarr"],
        ["*.zarr/"],
        ["**/Banks.zarr"],
    ],
)
def test_find_models_matches_rglob(model_tree: Path, globs: list[str]) -> None:
    """The walk finds what rglob found, in the same (sorted) order."""
    assert _find_models(model_tree, globs) == _reference_find_models(model_tree, globs)


@pytest.mark.parametrize("glob", ["/models/*.zarr", ""])
def test_find_models_rejects_bad_globs(tmp_path: Path, glob: str) -> None:
    """An absolute glob raises as rglob did, and so does an empty one.

    rglob("") listed every directory, which is no use as a model glob.
    """
    if glob:
        with pytest.raises(NotImplementedError):
            _reference_find_models(tmp_path, [glob])
    error = NotImplementedError if glob else ValueError
    with pytest.raises(error):
        _find_models(tmp_path, ["*.zarr", glob])
    with pytest.raises(error):
        _find_models(tmp_path / "missing", [glob])


def test_find_models_missing_directory(tmp_path: Path) -> None:
    """A model path that doesn't exist finds nothing, as rglob did."""
    assert _find_models(tmp_path / "missing", ["*.zarr"]) == []


def test_find_models_does_not_enter_stores(
    model_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The walk lists directories outside the stores, never inside one."""
    scanned: list[Path] = []
    scandir = os.scandir

    def counting_scandir(path):
        scanned.append(Path(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", counting_scandir)
    stores = _find_models(model_tree, ["*.zarr"])

    directories = [p for p in stores if p.is_dir()]
    assert len(directories) == 7
    assert scanned, "Path.walk no longer lists through os.scandir"
    for path in scanned:
        assert not any(path.is_relative_to(store) for store in directories), path


def test_find_models_skips_matches_inside_a_store(model_tree: Path) -> None:
    """A matching name inside a matched store isn't found.

    rglob did find one. Stores can't hold stores, so this differs from rglob
    only on a tree that nzcvm's writers never produce.
    """
    decoy = model_tree / "tomography.zarr" / "x" / "decoy.zarr"
    decoy.mkdir()
    assert decoy in _reference_find_models(model_tree, ["*.zarr"])
    assert decoy not in _find_models(model_tree, ["*.zarr"])


# ---------------------------------------------------------------------------
# Footprints
# ---------------------------------------------------------------------------


def _query_model_path(config: VelocityModelConfig) -> Path:
    (query,) = [layer for layer in config.layers if isinstance(layer, QueryLayerConfig)]
    return Path(query.model_path)


def test_footprint_selection_on_synthetic_root(
    synthetic_config: VelocityModelConfig,
) -> None:
    """Each geometry selects the same models as the xarray-based check did."""
    model_path = _query_model_path(synthetic_config)
    stores = _find_models(model_path, ["*.zarr"])
    footprints = {
        store: geometry
        for store in stores
        if (geometry := read_mesh_geometry(store)) is not None
    }
    # The tomography has no footprint, the basins do.
    assert footprints and len(footprints) < len(stores)

    union = shapely.union_all(list(footprints.values()))
    geometries = [
        shapely.box(*union.bounds),
        # A point in one basin and in no other.
        *(
            shapely.Point(*shapely.point_on_surface(footprint).coords[0]).buffer(1.0)
            for footprint in footprints.values()
        ),
        # Nowhere near any basin.
        shapely.box(*union.bounds).buffer(1e6).difference(union.buffer(1e5)),
    ]

    selections = []
    for geometry in geometries:
        selected = [s for s in stores if _model_intersects_geometry(s, geometry)]
        reference = [s for s in stores if _reference_intersects(s, geometry)]
        assert selected == reference
        selections.append(selected)
    # The geometries select different subsets, including all models and some.
    assert selections[0] == stores
    assert any(0 < len(s) < len(stores) for s in selections)


def _without_geometry(mesh: xr.Dataset) -> xr.Dataset:
    mesh = mesh.copy()
    del mesh.attrs["geometry"]
    return mesh


@pytest.mark.filterwarnings("ignore:Failed to open Zarr store with consolidated")
@pytest.mark.parametrize("geometry", [True, False])
@pytest.mark.parametrize(
    "layout",
    ["v3", "v3-unconsolidated", "v2", "v2-unconsolidated", "netcdf"],
)
def test_footprint_read_matches_xarray(
    tmp_path: Path, layout: str, geometry: bool
) -> None:
    """The footprint read agrees with xarray's attrs for each store layout."""
    mesh = _mesh()
    assert "geometry" in mesh.attrs
    if not geometry:
        mesh = _without_geometry(mesh)
    if layout == "netcdf":
        # netCDF can't store a None attribute, such as an unset transform.
        mesh.attrs = {k: v for k, v in mesh.attrs.items() if v is not None}
        path = tmp_path / "mesh.nc"
        mesh.to_netcdf(path, engine="h5netcdf")
    else:
        path = tmp_path / "mesh.zarr"
        zarr_format = 2 if layout.startswith("v2") else 3
        mesh.to_zarr(
            path,
            encoding=mesh_encoding(mesh) if zarr_format == 3 else None,
            zarr_format=zarr_format,
            consolidated=not layout.endswith("unconsolidated"),
        )

    with xr.open_dataset(path) as dataset:
        expected = dataset.attrs.get("geometry")
    footprint = read_mesh_geometry(path)
    if expected is None:
        assert footprint is None
    else:
        assert shapely.equals_exact(footprint, shapely.from_wkb(expected), 0.0)
        assert footprint == shapely.box(0.0, 0.0, SIDE, SIDE)

    inside = shapely.box(0.25 * SIDE, 0.25 * SIDE, 0.5 * SIDE, 0.5 * SIDE)
    outside = shapely.box(2 * SIDE, 2 * SIDE, 3 * SIDE, 3 * SIDE)
    for region in (inside, outside):
        assert _model_intersects_geometry(path, region) == _reference_intersects(
            path, region
        )


def test_footprint_that_is_not_wkb_raises(tmp_path: Path) -> None:
    """A geometry attribute that isn't WKB is an error, as it was before."""
    mesh = _mesh()
    mesh.attrs["geometry"] = "not wkb"
    path = tmp_path / "mesh.zarr"
    mesh.to_zarr(path, encoding=mesh_encoding(mesh))
    region = shapely.box(0.0, 0.0, SIDE, SIDE)
    with pytest.raises(shapely.errors.ShapelyError):
        _reference_intersects(path, region)
    with pytest.raises(shapely.errors.ShapelyError):
        _model_intersects_geometry(path, region)


# Names a random tree draws from: plain folders, stores, a hidden folder.
NAMES = ["a", "b", ".h", "s.zarr", "t.zarr"]
# Each glob matches only names ending in .zarr, so every directory one
# matches is a store, as for real model globs. A glob that matched a plain
# folder would stop the walk short of the stores inside it.
GLOBS = [
    "*.zarr",
    "s.zarr",
    "a/*.zarr",
    "*/*.zarr",
    "*.zarr/",
    "a/../*.zarr",
    "**/t.zarr",
    ".h/*.zarr",
]


@st.composite
def _trees(draw) -> list[tuple[tuple[str, ...], str]]:
    """Paths of up to three segments, each a folder, file, store or symlink."""
    paths = st.lists(st.sampled_from(NAMES), min_size=1, max_size=3).map(tuple)
    kinds = st.sampled_from(["folder", "file", "store", "link"])
    return draw(st.lists(st.tuples(paths, kinds), max_size=12))


def _build(root: Path, tree: list[tuple[tuple[str, ...], str]]) -> None:
    root.mkdir()
    folders = [root]
    for parts, kind in tree:
        path = root.joinpath(*parts)
        # Skip a path inside a store, a file or a symlink, or one that
        # exists already.
        ancestors = [root.joinpath(*parts[:i]) for i in range(1, len(parts))]
        if (
            any(p.endswith(".zarr") for p in parts[:-1])
            # A link named like a store could lead to stores inside it.
            or (kind == "link" and parts[-1].endswith(".zarr"))
            or path.exists(follow_symlinks=False)
            or any(
                a.exists(follow_symlinks=False) and not a.is_dir(follow_symlinks=False)
                for a in ancestors
            )
        ):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "store" or (kind == "folder" and parts[-1].endswith(".zarr")):
            _fake_store(path, chunks=2)
        elif kind == "folder":
            path.mkdir()
            folders.append(path)
        elif kind == "file":
            path.write_text("")
        else:
            path.symlink_to(
                folders[len(parts) % len(folders)], target_is_directory=True
            )


@given(tree=_trees(), globs=st.lists(st.sampled_from(GLOBS), min_size=1, max_size=3))
def test_find_models_matches_rglob_on_random_trees(
    tree: list[tuple[tuple[str, ...], str]], globs: list[str]
) -> None:
    """Without stores inside stores, the walk finds exactly what rglob found."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "models"
        _build(root, tree)
        assert _find_models(root, globs) == _reference_find_models(root, globs)
