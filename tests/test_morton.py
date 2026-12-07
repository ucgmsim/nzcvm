"""Tests for the binding of the Rust Morton kernel,
:func:`nzcvm.nzcvm.morton_encode`. ``src/morton.rs`` tests the encoding."""

from __future__ import annotations

import numpy as np
import pytest

from nzcvm import nzcvm as _nzcvm  # ty: ignore[unresolved-import]


def test_codes_are_uint64() -> None:
    cells = np.arange(5, dtype=np.uint64)
    codes = _nzcvm.morton_encode(cells, cells, cells)
    assert codes.dtype == np.uint64
    assert codes.shape == (5,)


def test_empty_input() -> None:
    empty = np.empty(0, dtype=np.uint64)
    assert _nzcvm.morton_encode(empty, empty, empty).shape == (0,)


def test_lengths_must_match() -> None:
    with pytest.raises(ValueError, match="same length"):
        _nzcvm.morton_encode(
            np.zeros(2, np.uint64), np.zeros(3, np.uint64), np.zeros(2, np.uint64)
        )
