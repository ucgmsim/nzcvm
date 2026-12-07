"""How :class:`~nzcvm.layers.query.QueryLayer` finds models and reads their footprints."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import shapely

from nzcvm.layers.query import _find_models
from nzcvm.models.mesh import mesh_encoding, read_mesh_geometry
from tests.test_construct_mesh import SIDE, _mesh

STORES = [
    "tomography.zarr",
    "basins/canterbury/Canterbury.zarr",
    "basins/canterbury/Banks.zarr",
    "offshore/a/b/c/deep.zarr",
]


@pytest.fixture()
def model_tree(tmp_path: Path) -> Path:
    """Stores at several depths, each with chunk directories, among other files."""
    for store in STORES:
        for chunk in range(3):
            (tmp_path / store / "x" / "c" / str(chunk)).mkdir(parents=True)
        (tmp_path / store / "zarr.json").write_text("{}")
    (tmp_path / "basins" / "notes.txt").write_text("")
    return tmp_path


def test_finds_stores_at_any_depth(model_tree: Path) -> None:
    assert _find_models(model_tree, ["*.zarr"]) == sorted(
        model_tree / store for store in STORES
    )


@pytest.mark.parametrize(
    ("globs", "expected"),
    [
        (["Banks.zarr"], ["basins/canterbury/Banks.zarr"]),
        (["canterbury/*.zarr"], STORES[1:3]),
        (["tomography.zarr", "deep.zarr"], [STORES[0], STORES[3]]),
        (["*.nc"], []),
    ],
)
def test_globs_filter_stores(
    model_tree: Path, globs: list[str], expected: list[str]
) -> None:
    assert _find_models(model_tree, globs) == sorted(model_tree / p for p in expected)


def test_does_not_enter_stores(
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

    assert scanned, "Path.walk no longer lists through os.scandir"
    for path in scanned:
        assert not any(path.is_relative_to(store) for store in stores), path


@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
def test_read_mesh_geometry_returns_the_written_footprint(
    tmp_path: Path, suffix: str
) -> None:
    mesh = _mesh()
    # netCDF can't store a None attribute, such as an unset transform.
    mesh.attrs = {k: v for k, v in mesh.attrs.items() if v is not None}
    path = tmp_path / f"mesh{suffix}"
    if suffix == ".zarr":
        mesh.to_zarr(path, encoding=mesh_encoding(mesh))
    else:
        mesh.to_netcdf(path, engine="h5netcdf")
    assert read_mesh_geometry(path) == shapely.box(0.0, 0.0, SIDE, SIDE)


def test_read_mesh_geometry_without_footprint(tmp_path: Path) -> None:
    mesh = _mesh()
    del mesh.attrs["geometry"]
    path = tmp_path / "mesh.zarr"
    mesh.to_zarr(path, encoding=mesh_encoding(mesh))
    assert read_mesh_geometry(path) is None
