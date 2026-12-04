"""Tests for the Rust Morton kernel, :func:`nzcvm.nzcvm.morton_encode`.

The kernel replaced NumPy code in the tomography converter, kept
in ``morton_reference.py``. It must give the same codes, so that converted
tomographies keep their vertex order byte for byte.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]
from nzcvm.scripts import convert_tomography
from nzcvm.scripts.convert_tomography import TomographyModel, data_frame_to_mesh
from tests.morton_reference import morton_map

AXIS_MAX = (1 << 21) - 1


@pytest.mark.parametrize("high", [AXIS_MAX + 1, 1 << 40, np.iinfo(np.int64).max])
def test_codes_match_the_numpy_formula(high: int) -> None:
    """Random cells, within 21 bits and beyond, where both drop the high bits."""
    rng = np.random.default_rng(0)
    a, b, c = (rng.integers(0, high, 10_000, dtype=np.int64) for _ in range(3))
    expected = morton_map(a, b, c)
    codes = _nzcvm.morton_encode(*(v.astype(np.uint64) for v in (a, b, c)))
    assert codes.dtype == np.uint64
    np.testing.assert_array_equal(codes, expected.astype(np.uint64))


def test_codes_match_the_numpy_formula_at_the_extremes() -> None:
    values = np.array([0, 1, 2, AXIS_MAX - 1, AXIS_MAX], dtype=np.int64)
    a, b, c = (v.ravel() for v in np.meshgrid(values, values, values))
    codes = _nzcvm.morton_encode(*(v.astype(np.uint64) for v in (a, b, c)))
    np.testing.assert_array_equal(codes, morton_map(a, b, c).astype(np.uint64))
    assert codes.max() == (1 << 63) - 1


def test_distinct_cells_have_distinct_codes() -> None:
    """So sorting by code has no ties for the sort's stability to decide."""
    a, b, c = (v.ravel() for v in np.indices((17, 9, 33), dtype=np.uint64))
    assert len(np.unique(_nzcvm.morton_encode(a, b, c))) == a.size


def test_empty_input() -> None:
    empty = np.empty(0, dtype=np.uint64)
    assert _nzcvm.morton_encode(empty, empty, empty).shape == (0,)


def test_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="same length"):
        _nzcvm.morton_encode(
            np.zeros(2, np.uint64), np.zeros(3, np.uint64), np.zeros(2, np.uint64)
        )


_TOMOGRAPHY = TomographyModel(
    latitude="lat",
    longitude="lon",
    x="x",
    y="y",
    z="z",
    rho="rho",
    vp="vp",
    vs="vs",
    affine_inverse=np.eye(4, dtype=np.float32),
)


def _grid(nx: int, ny: int, nz: int) -> pd.DataFrame:
    rng = np.random.default_rng(nx * ny * nz)
    z, y, x = (
        v.ravel().astype(np.float64)
        for v in np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    )
    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "z": z,
            **{k: rng.uniform(1, 3, x.size) for k in ("rho", "vp", "vs")},
        }
    )
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def _numpy_morton_encode(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The converter's old call: ``morton_map`` on int64 grid indices."""
    return morton_map(*(v.astype(np.int64) for v in (a, b, c)))


@pytest.mark.parametrize("shape", [(2, 2, 2), (4, 3, 5), (33, 17, 9), (7, 40, 3)])
def test_converted_mesh_is_unchanged(
    shape: tuple[int, int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The converter orders vertices as it did with the NumPy formula."""
    df = _grid(*shape)
    mesh = data_frame_to_mesh("test", df, _TOMOGRAPHY)
    with monkeypatch.context() as m:
        m.setattr(convert_tomography, "morton_encode", _numpy_morton_encode)
        reference = data_frame_to_mesh("test", df, _TOMOGRAPHY)
    xr.testing.assert_identical(mesh, reference)
    for name, variable in reference.variables.items():
        assert mesh[name].dtype == variable.dtype
        assert mesh[name].values.tobytes() == variable.values.tobytes()
