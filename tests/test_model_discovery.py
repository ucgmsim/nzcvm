"""Tests for how :class:`~nzcvm.layers.query.QueryLayer` finds and selects models.

The layer used to find models with ``rglob`` and read each one's footprint
through :func:`xarray.open_dataset`. These tests compare the faster walk and the
attribute read with them, with the old code inlined as the reference.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import shapely
import xarray as xr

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
    """Stores at the top level and in nested folders, among other files."""
    root = tmp_path / "models"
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
    ],
)
def test_find_models_matches_rglob(model_tree: Path, globs: list[str]) -> None:
    """The walk finds what rglob found, in the same (sorted) order."""
    assert _find_models(model_tree, globs) == _reference_find_models(model_tree, globs)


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
    assert len(directories) == 6
    assert scanned, "os.walk no longer lists through os.scandir"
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
