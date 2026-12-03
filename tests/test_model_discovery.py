"""Tests for how :class:`~nzcvm.layers.query.QueryLayer` finds models.

The layer used to find models with ``rglob``. These tests compare the faster
walk with it, with the old code inlined as the reference.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nzcvm.layers.query import _find_models


def _reference_find_models(model_path: Path, globs: list[str]) -> list[Path]:
    """Model discovery as QueryLayer did it before ``_find_models``."""
    return sorted({p for glob in globs for p in model_path.rglob(glob)})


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
