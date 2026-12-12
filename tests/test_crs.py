"""Data files record their projected CRS, and a grid refuses data in another.

Every file the data tools write records the CRS its coordinates are in: a
surface or mesh in its ``crs`` attribute, a coastline in the SRID of its
EWKB, a grid in its ``crs`` attribute.  A file that records none doesn't
load.  The layers that read projected data check it against each grid they
are asked about.

The tools take ``--crs``, so the tests at the end build the synthetic root
in UTM zone 59S and make a velocity model from it.
"""

from __future__ import annotations

import dataclasses
import gzip
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
import xarray as xr
from pyproj import CRS
from scipy.spatial import KDTree
from typer.testing import CliRunner

from nzcvm.config.grids.model import Model, Projection
from nzcvm.config.layers.coastline import CoastlineConfig
from nzcvm.config.layers.ely import ElyLayerConfig
from nzcvm.config.layers.query import QueryLayerConfig
from nzcvm.config.velocity_model import VelocityModelConfig
from nzcvm.coordinates import DEFAULT_CRS, check_crs, epsg_code
from nzcvm.grids.grid import Grid, GridSchema
from nzcvm.grids.points import points_grid
from nzcvm.layers import query
from nzcvm.layers.coastline import CoastlineLayer, read_coastline, write_coastline
from nzcvm.layers.ely import ElyLayer
from nzcvm.layers.pipeline import build_pipeline, execute_model_pipeline
from nzcvm.layers.query import QueryLayer
from nzcvm.models.mesh import (
    TetrahedralMeshSchema,
    mesh_encoding,
    read_mesh_attrs,
    read_mesh_crs,
    surface_mesh,
)
from nzcvm.models.model import ModelTree
from nzcvm.models.surface import Surface, read_surface_file, read_surface_window
from nzcvm.query import ModelRange
from nzcvm.scripts import convert_tomography
from nzcvm.scripts.convert_tiff import convert_tiff, raster_crs
from nzcvm.scripts.nzcvm_cli import app
from nzcvm.velocity_model import VelocityModel
from tests.conftest import Terminal, build_synthetic_root, make_grid
from tests.test_construct_mesh import _mesh

#: UTM zone 59S, which covers the synthetic domain around Canterbury.
UTM = "EPSG:32759"
GEOMETRY = shapely.box(-1e8, -1e8, 1e8, 1e8)


def _grid(crs: str) -> Grid:
    """A small grid that says it is in *crs*."""
    return make_grid().assign_attrs(crs=crs)


def _to_wgs84(crs: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(crs, 4326, always_xy=True)


def _from_wgs84(crs: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(4326, crs, always_xy=True)


def _invoke(*args: str | Path) -> str:
    result = CliRunner().invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return result.output


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------


def test_check_crs_accepts_the_same_crs_however_spelt() -> None:
    check_crs("EPSG:32759", CRS.from_epsg(32759), "data")


def test_check_crs_names_the_file_and_both_crss() -> None:
    with pytest.raises(ValueError, match=r"dem\.zarr is in EPSG:32759.*EPSG:2193"):
        check_crs(UTM, DEFAULT_CRS, "dem.zarr")


# ---------------------------------------------------------------------------
# Tetrahedral meshes
# ---------------------------------------------------------------------------


def _write_mesh(path: Path, crs: str | None) -> Path:
    """A basin mesh in *crs*, or one without a CRS attribute if None."""
    mesh = _mesh()
    if crs is None:
        del mesh.attrs["crs"]
    else:
        mesh.attrs["crs"] = crs
    mesh.to_zarr(path, encoding=mesh_encoding(mesh))
    return path


def test_a_written_mesh_records_its_crs(tmp_path: Path) -> None:
    path = _write_mesh(tmp_path / "basin.zarr", UTM)
    assert read_mesh_crs(path) == UTM
    with xr.open_zarr(path) as dataset:
        assert TetrahedralMeshSchema.from_dataset(dataset.load()).attrs["crs"] == UTM


def test_make_mesh_records_nztm_by_default() -> None:
    assert _mesh().attrs["crs"] == DEFAULT_CRS


def test_a_mesh_without_a_crs_is_refused(tmp_path: Path) -> None:
    path = _write_mesh(tmp_path / "basin.zarr", None)
    with pytest.raises(ValueError, match=r"basin\.zarr.*no crs attribute"):
        read_mesh_crs(path)
    with pytest.raises(ValueError, match="no crs attribute") as error:
        ModelTree.load_models([path])
    assert error.value.__notes__ == [f"The mesh is {path}."]
    with pytest.raises(ValueError, match=r"basin\.zarr.*no crs attribute"):
        QueryLayer(QueryLayerConfig(model_path=tmp_path), GEOMETRY, Terminal())


def test_a_query_layer_refuses_a_grid_in_another_crs(tmp_path: Path) -> None:
    _write_mesh(tmp_path / "basin.zarr", UTM)
    layer = QueryLayer(QueryLayerConfig(model_path=tmp_path), GEOMETRY, Terminal())
    layer(_grid(UTM))
    with pytest.raises(ValueError, match=r"basin\.zarr is in EPSG:32759"):
        layer(_grid(DEFAULT_CRS))


def test_a_query_layer_opens_each_store_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The footprint and the CRS come from one read of a store's attributes."""
    stores = [_write_mesh(tmp_path / f"{name}.zarr", UTM) for name in ("a", "b")]
    opened = []

    def counting_read(path: Path) -> dict:
        opened.append(path)
        return read_mesh_attrs(path)

    monkeypatch.setattr(query, "read_mesh_attrs", counting_read)
    layer = QueryLayer(QueryLayerConfig(model_path=tmp_path), GEOMETRY, Terminal())
    assert opened == stores
    assert layer.crs_sources == {UTM: stores[0]}


def test_a_pipeline_refuses_a_grid_in_another_crs(tmp_path: Path) -> None:
    _write_mesh(tmp_path / "basin.zarr", UTM)
    pipeline = build_pipeline(GEOMETRY, [QueryLayerConfig(model_path=tmp_path)])
    pipeline(_grid(UTM))
    with pytest.raises(ValueError, match=r"basin\.zarr is in EPSG:32759"):
        pipeline(_grid(DEFAULT_CRS))


# ---------------------------------------------------------------------------
# Coastlines
# ---------------------------------------------------------------------------

LAND = shapely.box(0.0, 0.0, 1000.0, 1000.0)


def _write_coastline(path: Path, crs: str) -> Path:
    write_coastline(path, shapely.set_srid(LAND, epsg_code(crs)))
    return path


def test_a_written_coastline_records_its_crs(tmp_path: Path) -> None:
    geometry = read_coastline(_write_coastline(tmp_path / "coastline.wkb.gz", UTM))
    assert shapely.get_srid(geometry) == 32759
    assert shapely.equals(geometry, LAND)


def test_a_coastline_without_an_srid_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "coastline.wkb.gz"
    with pytest.raises(ValueError, match="no SRID"):
        write_coastline(path, LAND)
    with gzip.open(path, "wb") as handle:
        handle.write(shapely.to_wkb(LAND))
    with pytest.raises(ValueError, match=r"coastline\.wkb\.gz has no SRID"):
        read_coastline(path)
    with pytest.raises(ValueError, match=r"coastline\.wkb\.gz has no SRID"):
        CoastlineLayer(CoastlineConfig(coastline=path), GEOMETRY, Terminal())


def test_a_coastline_layer_refuses_a_grid_in_another_crs(tmp_path: Path) -> None:
    path = _write_coastline(tmp_path / "coastline.wkb.gz", UTM)
    layer = CoastlineLayer(CoastlineConfig(coastline=path), GEOMETRY, Terminal())
    layer(_grid(UTM))
    with pytest.raises(ValueError, match=r"coastline\.wkb\.gz is in EPSG:32759"):
        layer(_grid(DEFAULT_CRS))


@pytest.mark.parametrize(
    "proj",
    [
        "+proj=tmerc +lon_0=173 +k=0.9996 +x_0=1600000 +y_0=10000000",
        # UTM zone 59S on GRS80 with no datum. pyproj's to_epsg() calls it
        # EPSG:7859, GDA2020 / MGA zone 59, which it resembles but isn't.
        "+proj=utm +zone=59 +south +ellps=GRS80",
    ],
)
def test_a_coastline_crs_needs_an_epsg_code(proj: str) -> None:
    with pytest.raises(ValueError, match="EPSG code"):
        epsg_code(CRS(proj))


# ---------------------------------------------------------------------------
# Surfaces
# ---------------------------------------------------------------------------


def _write_surface(path: Path, crs: str) -> Path:
    mesh = surface_mesh(
        "flat", np.zeros((3, 3), np.float32), [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], crs=crs
    )
    mesh.to_zarr(path)
    return path


def test_a_surface_window_in_another_crs_is_refused(tmp_path: Path) -> None:
    path = _write_surface(tmp_path / "flat.zarr", crs=UTM)
    read_surface_window(path, crs=UTM)
    with pytest.raises(ValueError, match=r"flat\.zarr is in EPSG:32759"):
        read_surface_window(path, crs=DEFAULT_CRS)


def test_an_ely_layer_refuses_a_grid_in_another_crs(tmp_path: Path) -> None:
    path = _write_surface(tmp_path / "vs30.zarr", crs=UTM)
    layer = ElyLayer(ElyLayerConfig(vs30=path), GEOMETRY, Terminal())
    # The basins-only range is the layer's fast path, which needs no
    # coastline coordinate on the grid.
    layer(_grid(UTM), ModelRange.BASINS)
    with pytest.raises(ValueError, match=r"vs30\.zarr is in EPSG:32759"):
        layer(_grid(DEFAULT_CRS), ModelRange.BASINS)


def test_read_surface_file_projects_into_the_crs(tmp_path: Path) -> None:
    lon = np.linspace(172.0, 172.5, 6)
    lat = np.linspace(-43.8, -43.4, 5)
    path = tmp_path / "surface.h5"
    with h5py.File(path, "w") as handle:
        handle["latitude"], handle["longitude"] = lat, lon
        handle["elevation"] = np.zeros((len(lat), len(lon)))

    grid = read_surface_file(path, crs=UTM)
    back_lon, back_lat = _to_wgs84(UTM).transform(grid.x, grid.y)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    np.testing.assert_allclose(back_lon, lon_grid, atol=1e-9)
    np.testing.assert_allclose(back_lat, lat_grid, atol=1e-9)


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------


def test_a_grid_records_its_crs(tmp_path: Path) -> None:
    surface = Surface.load(_write_surface(tmp_path / "flat.zarr", crs=UTM))
    grid = points_grid([1.0], [1.0], [0.0], surface, Projection(crs=CRS(UTM)))
    assert grid.attrs["crs"] == UTM


def test_a_grid_without_a_crs_is_refused() -> None:
    grid = make_grid()
    del grid.attrs["crs"]
    with pytest.raises(ValueError, match="require a crs attribute"):
        GridSchema.from_dataset(grid)


@pytest.mark.parametrize("crs", [DEFAULT_CRS, UTM, "EPSG:3994", "EPSG:7855"])
def test_grid_azimuth_does_not_warn_for_a_modern_datum(crs: str) -> None:
    model = Model(crs=CRS(crs), origin_lon=172.3, origin_lat=-43.6, azimuth=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ = model.grid_azimuth


def test_grid_azimuth_warns_for_a_shifted_datum() -> None:
    # New Zealand Map Grid, on NZGD49, which sits about 200 m off WGS84.
    model = Model(crs=CRS(27200), origin_lon=172.3, origin_lat=-43.6, azimuth=0.0)
    with pytest.warns(UserWarning, match="moves the origin"):
        _ = model.grid_azimuth


# ---------------------------------------------------------------------------
# The tools' --crs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dem_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("dem") / "dem.h5"
    _invoke("synthetic", "dem", path, "--samples", "24")
    return path


def test_surface_convert_writes_in_the_crs(dem_h5: Path, tmp_path: Path) -> None:
    output = tmp_path / "dem.zarr"
    _invoke("surface", "convert", dem_h5, output, "--crs", UTM)

    surface = Surface.load(output)
    assert surface.crs == CRS(UTM)
    with h5py.File(dem_h5) as handle:
        lon, lat = handle["longitude"][:], handle["latitude"][:]
    # The upright grid covers the projected source grid, so its corners come
    # back just outside the source's latitudes and longitudes: within two
    # nodes, as the UTM grid turns a degree from north here.
    corner_lon, corner_lat = _to_wgs84(UTM).transform(*surface.corners.T)
    spacing = max(np.diff(lon).max(), np.diff(lat).max())
    assert lon.min() - 2 * spacing < corner_lon.min() <= lon.min()
    assert lon.max() <= corner_lon.max() < lon.max() + 2 * spacing
    assert lat.min() - 2 * spacing < corner_lat.min() <= lat.min()
    assert lat.max() <= corner_lat.max() < lat.max() + 2 * spacing


def test_a_tool_refuses_a_crs_that_is_not_projected(
    dem_h5: Path, tmp_path: Path
) -> None:
    result = CliRunner().invoke(
        app,
        ["surface", "convert", str(dem_h5), str(tmp_path / "x.zarr")]
        + ["--crs", "EPSG:4326"],
    )
    assert result.exit_code != 0
    assert "projected" in result.output


def test_convert_tiff_records_the_raster_crs() -> None:
    import rioxarray  # noqa: F401

    raster = xr.DataArray(
        np.ones((3, 4), np.float32),
        dims=("y", "x"),
        coords={"y": [30.0, 20.0, 10.0], "x": [0.0, 10.0, 20.0, 30.0]},
    )
    with pytest.raises(ValueError, match="no CRS"):
        raster_crs(raster.to_dataset(name="band_data"))
    dataset = raster.to_dataset(name="band_data").rio.write_crs(UTM)
    assert raster_crs(dataset) == CRS(UTM)
    surface = convert_tiff("dem", raster, 1, crs=raster_crs(dataset))
    assert surface.attrs["crs"] == UTM
    with pytest.raises(ValueError, match="isn't projected"):
        raster_crs(raster.to_dataset(name="band_data").rio.write_crs(4326))


def test_basin_main_writes_in_the_crs(dem_h5: Path, tmp_path: Path) -> None:
    _invoke("synthetic", "basin", "gully", tmp_path, "--samples", "24")
    outline = tmp_path / "gully_outline.geojson"
    output = tmp_path / "gully.zarr"
    _invoke(
        "basin",
        "main",
        outline,
        dem_h5,
        dem_h5,
        tmp_path / "gully_basement.h5",
        *("--topography", dem_h5),
        *("--output", output),
        *("--priority", "1"),
        *("--model", "rho=2000,vp=2000,vs=800,qp=80,qs=40"),
        *("--simplification", "0"),
        *("--crs", UTM),
    )

    assert read_mesh_crs(output) == UTM
    with xr.open_zarr(output) as mesh:
        footprint = shapely.from_wkb(mesh.attrs["geometry"])
        x, y = mesh.x.values, mesh.y.values
    # The footprint is the outline, projected into UTM, and comes back to it.
    expected = np.asarray(
        shapely.from_geojson(outline.read_text()).geoms[0].exterior.coords
    )
    back = np.c_[_to_wgs84(UTM).transform(*shapely.get_coordinates(footprint).T)]
    np.testing.assert_allclose(back, expected, atol=1e-9)
    # Each vertex lies on the footprint, in UTM.
    assert shapely.covers(shapely.buffer(footprint, 1.0), shapely.points(x, y)).all()


def test_basin_main_refuses_a_zarr_surface_in_another_crs(
    dem_h5: Path, tmp_path: Path
) -> None:
    _invoke("synthetic", "basin", "gully", tmp_path, "--samples", "24")
    dem = tmp_path / "dem.zarr"
    _invoke("surface", "convert", dem_h5, dem)
    result = CliRunner().invoke(
        app,
        [
            str(arg)
            for arg in (
                "basin",
                "main",
                tmp_path / "gully_outline.geojson",
                dem,
                dem,
                tmp_path / "gully_basement.h5",
                *("--topography", dem),
                *("--output", tmp_path / "gully.zarr"),
                *("--priority", "1"),
                *("--model", "rho=2000,vp=2000,vs=800,qp=80,qs=40"),
                *("--crs", UTM),
            )
        ],
    )
    assert result.exit_code != 0
    assert "EPSG:2193" in str(result.exception)


@pytest.fixture(scope="module")
def tomography_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tomography") / "tomography.csv"
    _invoke("synthetic", "tomography", path)
    return path


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, **convert_tomography.MODELS["ep2020"].read_kwargs)


def test_tomography_convert_keeps_the_model_frame_by_default(
    tomography_csv: Path, tmp_path: Path
) -> None:
    output = tmp_path / "tomography.zarr"
    _invoke("tomography", "convert", tomography_csv, output)
    with xr.open_zarr(output) as mesh:
        assert mesh.attrs["crs"] == DEFAULT_CRS
        assert mesh.attrs["transform"] is not None


def test_tomography_convert_writes_in_the_crs(
    tomography_csv: Path, tmp_path: Path
) -> None:
    output = tmp_path / "tomography.zarr"
    _invoke("tomography", "convert", tomography_csv, output, "--crs", UTM)

    table = _read_table(tomography_csv)
    with xr.open_zarr(output) as mesh:
        assert mesh.attrs["crs"] == UTM
        assert mesh.attrs.get("transform") is None
        x, y, z = (mesh[name].values.astype(np.float64) for name in ("x", "y", "z"))
        vp = mesh.vp.values
    # Each vertex converts back to its node's position and Vp.  The vertices
    # are float32:
    # about a metre at UTM's northings, or 1e-5 degrees.
    lon, lat = _to_wgs84(UTM).transform(x, y)
    depth = table["Depth(km_BSL)"].to_numpy() * 1000.0
    nodes = KDTree(np.c_[table["Longitude"], table["Latitude"], depth / 1e5])
    distance, node = nodes.query(np.c_[lon, lat, z / 1e5])
    assert distance.max() < 2e-5
    assert len(np.unique(node)) == len(table)
    np.testing.assert_allclose(vp, table["Vp"].to_numpy()[node] * 1000.0, rtol=1e-6)

    # And inside, it answers as the mesh in the model's own frame does at the
    # same latitude, longitude and depth.
    nztm = tmp_path / "nztm.zarr"
    _invoke("tomography", "convert", tomography_csv, nztm)
    lon, lat = table["Longitude"].mean(), table["Latitude"].mean()
    depth = float(np.median(depth))
    qualities = [
        ModelTree.load_models([path]).query(
            *_from_wgs84(crs).transform(lon, lat), depth, depth
        )
        for path, crs in ((output, UTM), (nztm, DEFAULT_CRS))
    ]
    utm, nztm_quality = qualities
    assert utm is not None and nztm_quality is not None
    np.testing.assert_allclose(utm.vp, nztm_quality.vp, rtol=1e-3)


def test_tomography_converts_the_frame_not_the_latlon_columns(
    tomography_csv: Path,
) -> None:
    """The vertices come from the model's frame: the table's latitude and
    longitude columns don't move them."""
    table = _read_table(tomography_csv)
    model = convert_tomography.MODELS["ep2020"]
    mesh = convert_tomography.data_frame_to_mesh("t", table, model, UTM)
    moved = table.assign(Latitude=0.0, Longitude=0.0)
    again = convert_tomography.data_frame_to_mesh("t", moved, model, UTM)
    for axis in ("x", "y", "z"):
        np.testing.assert_array_equal(mesh[axis].values, again[axis].values)


def test_tomography_outside_the_crs_area_of_use_warns_and_converts(
    tomography_csv: Path,
) -> None:
    """The synthetic model is in UTM zone 59S's area, not 60S's."""
    table = _read_table(tomography_csv)
    model = convert_tomography.MODELS["ep2020"]
    with pytest.warns(UserWarning, match="outside the area of use of EPSG:32760"):
        mesh = convert_tomography.data_frame_to_mesh("t", table, model, "EPSG:32760")
    assert mesh.attrs["crs"] == "EPSG:32760"
    lon, lat = _to_wgs84("EPSG:32760").transform(
        mesh.x.values.astype(np.float64), mesh.y.values.astype(np.float64)
    )
    reference = convert_tomography.data_frame_to_mesh("t", table, model, UTM)
    ref_lon, ref_lat = _to_wgs84(UTM).transform(
        reference.x.values.astype(np.float64), reference.y.values.astype(np.float64)
    )
    np.testing.assert_allclose(lon, ref_lon, atol=2e-5)
    np.testing.assert_allclose(lat, ref_lat, atol=2e-5)


def test_tomography_models_are_registered(
    tomography_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered model reads under its name, in its own CRS by default."""
    ep2020 = convert_tomography.MODELS["ep2020"]
    monkeypatch.setattr(convert_tomography, "MODELS", {})
    # EP2020's table under a frame said to be in UTM: wrong, but enough to
    # see which CRS the frame stays in.
    convert_tomography.register_model(
        "in_utm", dataclasses.replace(ep2020, crs=CRS(UTM))
    )
    with pytest.raises(ValueError, match="already registered"):
        convert_tomography.register_model("in_utm", ep2020)

    output = tmp_path / "in_utm.zarr"
    _invoke("tomography", "convert", tomography_csv, output, "in_utm", "--crs", UTM)
    with xr.open_zarr(output) as mesh:
        assert mesh.attrs["crs"] == UTM
        np.testing.assert_array_equal(
            mesh.attrs["transform"], ep2020.affine_inverse.astype(np.float32).T
        )

    result = CliRunner().invoke(
        app, ["tomography", "convert", str(tomography_csv), str(output), "ep2020"]
    )
    assert result.exit_code != 0
    assert "in_utm" in result.output


# ---------------------------------------------------------------------------
# A velocity model in UTM, end to end
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def utm_toml(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic root, built in UTM zone 59S with every tool's --crs."""
    return build_synthetic_root(tmp_path_factory.mktemp("utm"), UTM)


def test_the_synthetic_root_in_utm_records_utm(utm_toml: Path) -> None:
    for surface in ("dem.zarr", "vs30.zarr"):
        assert Surface.load(utm_toml.parent / surface).crs == CRS(UTM)
    for model in ("tomography", "gully", "terrace"):
        assert read_mesh_crs(utm_toml.parent / "models" / f"{model}.zarr") == UTM
    coastline = read_coastline(utm_toml.parent / "coastline.wkb.gz")
    assert shapely.get_srid(coastline) == 32759


def test_a_velocity_model_in_utm(utm_toml: Path, synthetic_config) -> None:
    config = VelocityModelConfig.read_config(utm_toml)
    velocity_model = VelocityModel.from_config(config)
    model_pipeline = build_pipeline(velocity_model.geometry, config.layers)
    utm = execute_model_pipeline(velocity_model, model_pipeline).qualities["grid"]

    nztm_model = VelocityModel.from_config(synthetic_config)
    nztm = execute_model_pipeline(
        nztm_model, build_pipeline(nztm_model.geometry, synthetic_config.layers)
    ).qualities["grid"]

    # The same grid, placed by latitude and longitude, finds the same model.
    # UTM and NZTM place its nodes a few metres apart, which moves a
    # few nodes across a basin edge or a coastline.
    vs_utm, vs_nztm = utm.vs.values, nztm.vs.values
    assert (vs_utm > 0).all()
    close = np.isclose(vs_utm, vs_nztm, rtol=0.05)
    assert close.mean() > 0.95, close.mean()


def test_a_utm_grid_refuses_nztm_models(utm_toml: Path, synthetic_config) -> None:
    config = VelocityModelConfig.read_config(utm_toml)
    nztm_models = next(
        layer
        for layer in synthetic_config.layers
        if isinstance(layer, QueryLayerConfig)
    ).model_path
    text = utm_toml.read_text().replace(
        str(utm_toml.parent / "models"), str(nztm_models)
    )
    path = utm_toml.with_name("mixed.toml")
    path.write_text(text)
    config = VelocityModelConfig.read_config(path)
    velocity_model = VelocityModel.from_config(config)
    model_pipeline = build_pipeline(velocity_model.geometry, config.layers)
    qualities = execute_model_pipeline(velocity_model, model_pipeline).qualities
    # The layers check each chunk as it is computed.
    with pytest.raises(ValueError, match=r"\.zarr is in EPSG:2193"):
        qualities["grid"].vs.compute()


def test_generate_in_utm_writes_a_utm_grid(utm_toml: Path, tmp_path: Path) -> None:
    output = tmp_path / "model.h5"
    _invoke("generate", utm_toml, output)
    with xr.open_datatree(output) as tree:
        assert tree["grids/grid"].attrs["crs"] == UTM
