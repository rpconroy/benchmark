"""Offline tests: build a tiny synthetic ERA5-like fixture in zarr, netCDF and kerchunk,
then check that every case returns identical values for every workload."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from era5bench.config import load_config
from era5bench.openers import kerchunk_combined_url, kerchunk_ref_pairs, kerchunk_storage_options
from era5bench.prep import build_combined_refs, build_single_refs, copy_icechunk, netcdf_chunks, rechunk_netcdf, write_refs
from era5bench.runner import main as runner_main
from era5bench.worker import measure
from era5bench.workloads import WORKLOADS


try:
    import icechunk  # noqa: F401
    HAVE_ICECHUNK = True
except ImportError:
    HAVE_ICECHUNK = False


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("fx")
    time = pd.date_range("2020-01-01", periods=48, freq="h")
    lat = np.arange(90, -90.1, -2.5)
    lon = np.arange(0, 360, 2.5)
    rng = np.random.default_rng(0)
    data = (250 + 30 * rng.random((time.size, lat.size, lon.size))).astype("float32")
    ds = xr.Dataset({"2m_temperature": (("time", "latitude", "longitude"), data)},
                    coords={"time": time, "latitude": lat, "longitude": lon})

    zpath = str(d / "t.zarr")
    ds.chunk({"time": 1}).to_zarr(zpath, zarr_format=2, consolidated=True)

    nc = []
    for i, (_, day) in enumerate(ds.rename({"2m_temperature": "VAR_2T"}).groupby("time.dayofyear")):
        p = str(d / f"t{i}.nc")
        # One chunk shape for every file, as in the rechunked copies: the kerchunk refs are merged into one file.
        cs = (12, 20, 40)
        day.to_netcdf(p, engine="h5netcdf", encoding={"VAR_2T": {"zlib": True, "chunksizes": cs}})
        nc.append(p)

    raw = {
        "subset": {"time": ["2020-01-01T00", "2020-01-02T23"], "global_field_time": "2020-01-01T12",
                   "point": {"latitude": 40, "longitude": -105}, "box": {"latitude": [25, 50],
                                                                          "longitude": [-125, -65]}},
        "dask": {"chunks": None, "scheduler": "synchronous"},
        "run": {"repeats": 1},
        "prep": {"kerchunk_refs_name": "all.json"},
        "cases": [
            {"name": "z", "format": "zarr", "platform": "t", "url": zpath, "variable": "2m_temperature"},
            {"name": "n", "format": "netcdf", "platform": "t", "urls": nc, "variable": "VAR_2T"},
            {"name": "k", "format": "kerchunk", "platform": "t", "netcdf_case": "n",
             "refs_dir": str(d / "refs"), "variable": "VAR_2T"},
        ],
    }
    if HAVE_ICECHUNK:
        raw["cases"].append({"name": "i", "format": "icechunk", "platform": "t",
                             "url": str(d / "t.icechunk"), "variable": "2m_temperature"})
    cpath = d / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(raw))
    c = load_config(cpath)
    per_file = []
    for nc_url, ref_url in kerchunk_ref_pairs(c.case("k"), c):
        per_file.append(build_single_refs(nc_url))
        write_refs(per_file[-1], ref_url)
    write_refs(build_combined_refs(per_file, "VAR_2T", remote_protocol="file"), kerchunk_combined_url(c.case("k"), c),
               tag="combined")
    if HAVE_ICECHUNK:
        copy_icechunk(c.case("z"), c.case("i"), c.subset.time)
    return c


@pytest.mark.parametrize("workload", list(WORKLOADS))
def test_cases_agree(cfg, workload):
    results = {name: measure(cfg, name, workload) for name in cfg.cases}
    checks = {n: r["check"] for n, r in results.items()}
    assert all(r["status"] == "ok" for r in results.values())
    assert all(r["ntime"] == 48 for r in results.values())
    vals = list(checks.values())
    assert np.allclose(vals, vals[0]), checks


def test_timeout_is_per_case_and_not_repeated(cfg, tmp_path):
    import yaml as _yaml

    raw = _yaml.safe_load(cfg.path.read_text())
    next(c for c in raw["cases"] if c["name"] == "z")["timeout_s"] = 0.01  # shorter than Python start-up
    p = tmp_path / "t.yaml"
    p.write_text(_yaml.safe_dump(raw))
    out = tmp_path / "t.csv"
    runner_main(["-c", str(p), "--cases", "z", "n", "--workloads", "global_field", "--repeats", "3", "-o", str(out)])
    df = pd.read_csv(out)
    z, n = df[df["case"] == "z"], df[df["case"] == "n"]
    assert len(z) == 1 and z["status"].iloc[0] == "timeout"  # not retried on repeats 1 and 2
    assert len(n) == 3 and (n["status"] == "ok").all()  # other cases keep the default timeout


def test_runner_end_to_end(cfg, tmp_path):
    out = tmp_path / "r.csv"
    assert runner_main(["-c", str(cfg.path), "--workloads", "global_field", "-o", str(out)]) == 0
    df = pd.read_csv(out)
    assert len(df) == len(cfg.cases) and (df["status"] == "ok").all()


def test_kerchunk_is_one_combined_store_read_without_dask(cfg):
    from era5bench.openers import open_case

    assert len(kerchunk_ref_pairs(cfg.case("k"), cfg)) == 2  # per-file refs are only the input of the combined file
    ds = open_case(cfg.case("k"), cfg)
    assert ds.sizes["time"] == 48 and ds["t2m"].chunks is None  # one store, no dask (dask.chunks is null)
    for name in cfg.cases:
        r = measure(cfg, name, "global_field")
        assert r["status"] == "ok" and r["assemble_s"] >= 0
        assert r["total_s"] == pytest.approx(r["open_s"] + r["read_s"])


def test_kerchunk_remote_fs_async_only_for_remote_data(cfg):
    """An s3 remote fs must be created async (fsspec's ReferenceFileSystem insists); local files must not be."""
    from dataclasses import replace

    local = kerchunk_storage_options(cfg.case("k"), cfg, "refs.json")
    assert local["remote_protocol"] == "file" and "asynchronous" not in local["remote_options"]
    remote_nc = replace(cfg.case("n"), urls=["s3://bucket/a.nc"], storage_options={"anon": True})
    cfg2 = replace(cfg, cases={**cfg.cases, "n": remote_nc})
    remote = kerchunk_storage_options(cfg2.case("k"), cfg2, "s3://bucket/refs/a.nc.json")
    assert remote["remote_protocol"] == "s3"
    assert remote["remote_options"] == {"anon": True, "asynchronous": True}
    assert remote["target_protocol"] == "s3"


def test_rechunk_netcdf_keeps_data_and_compression(cfg, tmp_path):
    import h5py

    src = cfg.case("n").urls[0]
    dst = str(tmp_path / "out" / "re.nc")
    nlat, nlon = 73, 144
    assert netcdf_chunks(src, "VAR_2T") == (12, 20, 40)
    rechunk_netcdf(src, dst, "VAR_2T", (1, nlat, nlon))
    assert netcdf_chunks(dst, "VAR_2T") == (1, nlat, nlon)
    assert not (tmp_path / "out" / "re.nc.tmp").exists()
    with h5py.File(src) as a, h5py.File(dst) as b:
        assert (a["VAR_2T"][:] == b["VAR_2T"][:]).all()                      # exact values
        assert (a["time"][:] == b["time"][:]).all()
        for name in ("VAR_2T", "time", "latitude"):                           # attributes copied unchanged
            skip = {"DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME"}  # HDF5 dimension-scale bookkeeping
            ka = {k for k in a[name].attrs if not k.startswith("_") and k not in skip}
            kb = {k for k in b[name].attrs if not k.startswith("_") and k not in skip}
            assert ka == kb and all(np.array_equal(a[name].attrs[k], b[name].attrs[k]) for k in ka)
        assert b["VAR_2T"].compression == a["VAR_2T"].compression == "gzip"   # compression kept
        assert b["VAR_2T"].shuffle == a["VAR_2T"].shuffle
    rechunk_netcdf(src, dst, "VAR_2T", (1, nlat, nlon))                      # already right: skipped, no error
    with pytest.raises(RuntimeError, match="--overwrite"):                    # other chunking: refuses silently replacing
        rechunk_netcdf(src, dst, "VAR_2T", (6, nlat, nlon))
    rechunk_netcdf(src, dst, "VAR_2T", (6, nlat, nlon), overwrite=True)
    assert netcdf_chunks(dst, "VAR_2T") == (6, nlat, nlon)


BLOSC = {"cname": "lz4", "clevel": 5, "shuffle": "byte"}


def test_rechunk_netcdf_to_blosc(cfg, tmp_path):
    """Recompressing to Blosc: values kept, zlib replaced, settings checked, zlib files count as stale, and the
    kerchunk refs of the new file read back identically."""
    pytest.importorskip("hdf5plugin")
    import h5py
    from era5bench.prep import BLOSC_HDF5_ID, has_blosc, netcdf_filters

    src = cfg.case("n").urls[0]
    dst = str(tmp_path / "re.nc")
    assert not has_blosc(netcdf_filters(src, "VAR_2T"), BLOSC)                  # the source is zlib
    rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144), blosc=BLOSC)
    filt = netcdf_filters(dst, "VAR_2T")
    assert [f for f, _ in filt] == [BLOSC_HDF5_ID]                              # blosc only: no zlib, no HDF5 shuffle
    assert has_blosc(filt, BLOSC) and not has_blosc(filt, {**BLOSC, "clevel": 9})
    with h5py.File(src) as a, h5py.File(dst) as b:
        assert (a["VAR_2T"][:] == b["VAR_2T"][:]).all()
    rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144), blosc=BLOSC)               # already right: skipped
    with pytest.raises(RuntimeError, match="--replace-stale"):                  # other level: stale
        rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144), blosc={**BLOSC, "clevel": 9})
    rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144), blosc={**BLOSC, "clevel": 9}, replace_stale=True)
    assert has_blosc(netcdf_filters(dst, "VAR_2T"), {**BLOSC, "clevel": 9})

    zl = str(tmp_path / "zl.nc")                                                # a zlib file is stale for blosc
    rechunk_netcdf(src, zl, "VAR_2T", (1, 73, 144))
    with pytest.raises(RuntimeError, match="--replace-stale"):
        rechunk_netcdf(src, zl, "VAR_2T", (1, 73, 144), blosc=BLOSC)
    rechunk_netcdf(src, zl, "VAR_2T", (1, 73, 144), blosc=BLOSC, replace_stale=True)
    assert has_blosc(netcdf_filters(zl, "VAR_2T"), BLOSC)

    refs = build_single_refs(dst)                                               # kerchunk keeps it readable
    assert refs["refs"]["VAR_2T/.zarray"]
    z = json.loads(refs["refs"]["VAR_2T/.zarray"])
    assert any(f["id"] == "blosc" for f in (z.get("filters") or [])) or (z.get("compressor") or {}).get("id") == "blosc"
