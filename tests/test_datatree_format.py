"""Tests for the netCDF/zarr writers in :mod:`nzcvm.formats.datatree`.

The HDF5 compression translation is checked against :mod:`hdf5plugin`'s own
filter encodings, and end to end by writing the translated dataset to an
``.h5`` file and inspecting its filters with :mod:`h5py`.
"""

from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest
import shapely
import xarray as xr
from numcodecs import ZFPY, Blosc

from nzcvm.config.grids.terrain import Solver
from nzcvm.config.metadata import ModelMetadata
from nzcvm.formats.datatree import (
    _normalise_dataset_attributes,
    _translate_compressor_to_hdf5,
    to_netcdf,
)
from nzcvm.grids.grid import Grid, GridSchema
from nzcvm.qualities import QualitiesSchema
from nzcvm.velocity_model import VelocityModel

ZFP_FILTER = hdf5plugin.ZFP_ID
BLOSC_FILTER = hdf5plugin.BLOSC_ID
SHAPE = (4, 5, 6)
GEOMETRY = shapely.box(170.0, -43.0, 171.0, -42.0)


def _dataset(**compressors: tuple | None) -> xr.Dataset:
    """A dataset with one 2D variable per keyword, carrying those compressors."""
    rng = np.random.default_rng(0)
    variables = {}
    for name, codecs in compressors.items():
        da = xr.DataArray(rng.random((32, 32)), dims=("x", "y"))
        if codecs is not None:
            da.encoding["compressors"] = codecs
        variables[name] = da
    return xr.Dataset(variables)


# ---------------------------------------------------------------------------
# ZFP translation: one ZFP mode, chosen in the order accuracy, rate, precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("codec", "zfp_kwargs"),
    [
        (ZFPY(tolerance=0.5), {"accuracy": 0.5}),
        (ZFPY(tolerance=2.0), {"accuracy": 2.0}),
        # A tolerance of zero is not "fixed accuracy": fall through to rate.
        (ZFPY(mode=2, tolerance=0.0, rate=8), {"rate": 8}),
        (ZFPY(mode=2, rate=1), {"rate": 1}),
        # A rate of zero is not "fixed rate": fall through to precision.
        (ZFPY(mode=3, rate=0, precision=10), {"precision": 10}),
        (ZFPY(mode=3, precision=1), {"precision": 1}),
        (ZFPY(mode=3, precision=9), {"precision": 9}),
        # Nothing positive: the plugin's default (reversible) mode.
        (ZFPY(mode=3, precision=0), {}),
    ],
)
def test_zfp_compressor_becomes_the_matching_hdf5_filter(
    codec: ZFPY, zfp_kwargs: dict
) -> None:
    translated = _translate_compressor_to_hdf5(_dataset(v=(codec,)))

    expected = dict(hdf5plugin.Zfp(**zfp_kwargs))
    encoding = translated["v"].encoding
    assert encoding["compression"] == ZFP_FILTER
    assert encoding["compression_opts"] == expected["compression_opts"]


def test_blosc_compressor_becomes_the_hdf5_blosc_filter() -> None:
    codec = Blosc(cname="zstd", clevel=7, shuffle=Blosc.BITSHUFFLE)
    translated = _translate_compressor_to_hdf5(_dataset(v=(codec,)))

    expected = dict(
        hdf5plugin.Blosc(cname="zstd", clevel=7, shuffle=hdf5plugin.Blosc.BITSHUFFLE)
    )
    encoding = translated["v"].encoding
    assert encoding["compression"] == BLOSC_FILTER
    assert encoding["compression_opts"] == expected["compression_opts"]


def test_only_the_first_compressor_is_translated() -> None:
    first, second = ZFPY(tolerance=0.25), Blosc(cname="lz4", clevel=4)
    translated = _translate_compressor_to_hdf5(_dataset(v=(first, second)))

    assert translated["v"].encoding["compression"] == ZFP_FILTER
    assert (
        translated["v"].encoding["compression_opts"]
        == dict(hdf5plugin.Zfp(accuracy=0.25))["compression_opts"]
    )


def test_variables_without_a_known_compressor_are_left_alone() -> None:
    dset = _dataset(
        plain=None,
        empty_encoding=None,
        other=(object(),),
        zfp=(ZFPY(tolerance=0.5),),
    )
    dset["plain"].encoding["dtype"] = "float32"

    translated = _translate_compressor_to_hdf5(dset)

    assert translated["plain"].encoding == {"dtype": "float32"}
    assert translated["empty_encoding"].encoding == {}
    assert "compression" not in translated["other"].encoding
    # Mixed datasets still translate the variables that can be translated.
    assert translated["zfp"].encoding["compression"] == ZFP_FILTER


def test_translation_returns_a_new_dataset_with_the_same_data() -> None:
    dset = _dataset(v=(ZFPY(tolerance=0.5),))

    translated = _translate_compressor_to_hdf5(dset)

    assert translated is not dset
    xr.testing.assert_identical(translated, dset)
    assert "compression" not in dset["v"].encoding


def test_translated_dataset_is_written_with_hdf5_filters(tmp_path: Path) -> None:
    hdf5plugin.register(("zfp", "blosc"))
    dset = _dataset(
        zfp=(ZFPY(tolerance=0.01),),
        blosc=(Blosc(cname="lz4", clevel=4, shuffle=Blosc.SHUFFLE),),
        plain=None,
    )
    path = tmp_path / "out.h5"

    _translate_compressor_to_hdf5(dset).to_netcdf(path, engine="h5netcdf", mode="w")

    with h5py.File(path) as f:
        assert set(f["zfp"]._filters) == {str(ZFP_FILTER)}
        assert set(f["blosc"]._filters) == {str(BLOSC_FILTER)}
        assert f["plain"]._filters == {}
    with xr.open_dataset(path, engine="h5netcdf") as restored:
        # ZFP is lossy but within the requested tolerance; Blosc is lossless.
        np.testing.assert_allclose(restored["zfp"], dset["zfp"], atol=0.01, rtol=0)
        np.testing.assert_array_equal(restored["blosc"], dset["blosc"])
        np.testing.assert_array_equal(restored["plain"], dset["plain"])


# ---------------------------------------------------------------------------
# Attribute normalisation
# ---------------------------------------------------------------------------


def test_normalise_attributes_coerces_and_drops_unstorable_values() -> None:
    dset = xr.Dataset(
        {"v": ("x", np.arange(3.0))},
        attrs={
            "solver": Solver.NOMINAL,
            "geometry": GEOMETRY,
            "name": "a",
            "resolution": 100.0,
            "azimuth": np.float32(0.0),
            "offset": 0,
            "keywords": [],
            "comment": "",
            "missing": None,
            "refinements": {"top": {"resolution": 100.0}},
        },
    )

    normalised = _normalise_dataset_attributes(dset)

    assert normalised.attrs == {
        "solver": "nominal",
        "geometry": shapely.to_wkt(GEOMETRY),
        "name": "a",
        "resolution": 100.0,
        "azimuth": 0.0,
        "offset": 0,
    }
    assert type(normalised.attrs["solver"]) is str
    # The input dataset keeps its own attributes.
    assert dset.attrs["solver"] is Solver.NOMINAL
    assert "refinements" in dset.attrs


# ---------------------------------------------------------------------------
# to_netcdf
# ---------------------------------------------------------------------------


def _ramp(offset: float) -> np.ndarray:
    ii, jj, kk = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    return (100 * ii + 10 * jj + kk + offset).astype(np.float32)


def _grid(azimuth: float = 30.0) -> Grid:
    ramp = _ramp(0.0)
    return GridSchema.new(
        x=ramp,
        y=ramp + 1000.0,
        z=ramp + 2000.0,
        depth=ramp + 3000.0,
        nominal_depth=np.arange(SHAPE[2], dtype=np.float32) * 10.0,
        name="a",
        resolution=100.0,
        solver=Solver.PHYSICAL,
        geometry=GEOMETRY,
        origin_lon=np.float32(170.0),
        origin_lat=np.float32(-43.0),
        azimuth=np.float32(azimuth),
        grid_azimuth=np.float32(azimuth),
        bottom_left_lon=np.float32(170.0),
        bottom_left_lat=np.float32(-43.0),
        crs="EPSG:2193",
    )


@pytest.fixture
def model() -> VelocityModel:
    return VelocityModel(
        grids={"a": _grid()},
        qualities={
            "a": QualitiesSchema.new(
                rho=_ramp(2000.0),
                vp=_ramp(3000.0),
                vs=_ramp(1500.0),
                qp=_ramp(100.0),
                qs=_ramp(50.0),
                alpha=np.zeros(SHAPE, dtype=np.float32),
            )
        },
        metadata=ModelMetadata(title="test"),
    )


@pytest.mark.parametrize("quantise_arrays", [True, False])
def test_to_netcdf_writes_the_model_with_netcdf_safe_attributes(
    model: VelocityModel, tmp_path: Path, quantise_arrays: bool
) -> None:
    path = tmp_path / "model.h5"

    to_netcdf(model, path, quantise_arrays=quantise_arrays)

    with xr.open_datatree(path, engine="h5netcdf") as tree:
        # Empty metadata lists (keywords, authors, ...) are dropped.
        assert dict(tree.attrs) == {"title": "test"}
        grid_attrs = tree["grids/a"].attrs
        assert grid_attrs["solver"] == "physical"
        assert grid_attrs["geometry"] == shapely.to_wkt(GEOMETRY)
        assert grid_attrs["azimuth"] == pytest.approx(30.0)
        assert grid_attrs["crs"] == "EPSG:2193"
        # The values survive (quantisation tolerances are 0.5 and 9 bits).
        np.testing.assert_allclose(
            np.asarray(tree["grids/a/x"]), model.grids["a"].x.values, atol=0.5
        )
        np.testing.assert_allclose(
            np.asarray(tree["qualities/a/vs"]),
            model.qualities["a"].vs.values,
            rtol=2.0**-7,
        )


def test_to_netcdf_keeps_zero_valued_attributes(
    model: VelocityModel, tmp_path: Path
) -> None:
    # A north-aligned grid has azimuth 0, which must not be dropped (#163).
    model.grids["a"] = _grid(azimuth=0.0)
    path = tmp_path / "model.h5"

    to_netcdf(model, path, quantise_arrays=False)

    with xr.open_datatree(path, engine="h5netcdf") as tree:
        grid_attrs = tree["grids/a"].attrs
        assert grid_attrs["azimuth"] == 0.0
        assert grid_attrs["grid_azimuth"] == 0.0
        read_back = VelocityModel.from_datatree(tree)
        assert read_back.grids["a"].azimuth == 0.0


@pytest.mark.xfail(
    strict=True,
    reason="#162: zarr.codecs wrappers fail the numcodecs isinstance checks",
)
def test_to_netcdf_quantisation_compresses_variables(
    model: VelocityModel, tmp_path: Path
) -> None:
    path = tmp_path / "model.h5"

    to_netcdf(model, path, quantise_arrays=True)

    with h5py.File(path) as f:
        assert str(ZFP_FILTER) in f["grids/a/x"]._filters
        assert str(ZFP_FILTER) in f["qualities/a/vs"]._filters


@pytest.mark.parametrize(
    "codec",
    [ZFPY(tolerance=0.5), Blosc(cname="lz4", clevel=4, shuffle=Blosc.SHUFFLE)],
)
def test_translation_drops_the_zarr_compressor_key(codec: ZFPY | Blosc) -> None:
    dset = _dataset(v=(codec,))
    # Zarr v2 style single-codec key, which has no meaning for HDF5.
    dset["v"].encoding["compressor"] = codec

    translated = _translate_compressor_to_hdf5(dset)

    encoding = translated["v"].encoding
    assert "compressor" not in encoding
    assert encoding["compression"] in (ZFP_FILTER, BLOSC_FILTER)
    # The input's encoding is untouched.
    assert dset["v"].encoding["compressor"] is codec


def test_translation_does_not_copy_the_array_data() -> None:
    dset = _dataset(v=(ZFPY(tolerance=0.5),))

    translated = _translate_compressor_to_hdf5(dset)

    # Only encodings change, so the (potentially large) arrays are shared.
    assert np.shares_memory(translated["v"].values, dset["v"].values)
