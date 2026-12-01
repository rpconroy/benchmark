"""One combined kerchunk refs file for the rechunked netCDF files, built from the per-file refs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from era5bench.prep import build_combined_refs, build_single_refs, netcdf_chunks, rechunk_netcdf

pytest.importorskip("kerchunk")


def _files(tmp_path, blosc=None):
    """Two daily files shaped like d633000: unlimited time (chunk length 1024) and a utc_date helper variable."""
    t = pd.date_range("2020-01-01", periods=48, freq="h")
    lat, lon = np.arange(90, -90.1, -2.5), np.arange(0, 360, 2.5)
    ds = xr.Dataset({"VAR_2T": (("time", "latitude", "longitude"),
                                (250 + 40 * np.random.default_rng(0).random((48, lat.size, lon.size))).astype("f4"))},
                    coords={"time": t, "latitude": lat, "longitude": lon})
    out = []
    for i, cs in enumerate([(12, 20, 40), (8, 24, 36)]):  # the originals differ; the rechunked copies do not
        o, n = str(tmp_path / f"o{i}.nc"), str(tmp_path / f"n{i}.nc")
        part = ds.isel(time=slice(24 * i, 24 * i + 24))
        part = part.assign(utc_date=("time", (2020010100 + np.arange(24 * i, 24 * i + 24)).astype("i4")))
        part.to_netcdf(o, engine="h5netcdf", unlimited_dims=["time"],
                       encoding={"VAR_2T": {"zlib": True, "shuffle": True, "chunksizes": cs},
                                 "time": {"units": "hours since 1900-01-01 00:00:00", "chunksizes": (1024,)},
                                 "utc_date": {"chunksizes": (1024,)}})
        rechunk_netcdf(o, n, "VAR_2T", (1, 73, 144), blosc=blosc)
        out.append((o, n))
    return out


def _open(refs_path):
    return xr.open_dataset("reference://", engine="zarr", chunks=None, consolidated=False, zarr_format=2,
                           storage_options={"fo": str(refs_path), "remote_protocol": "file", "asynchronous": True})


def _check(tmp_path, files):
    refs = [build_single_refs(n) for _, n in files]
    comb = build_combined_refs(refs, "VAR_2T", remote_protocol="file")
    assert {k.split("/")[0] for k in comb["refs"]} == {".zattrs", ".zgroup", "VAR_2T", "latitude", "longitude", "time"}
    path = tmp_path / "all.json"
    path.write_text(json.dumps(comb))
    got = _open(path)
    want = xr.open_mfdataset([n for _, n in files], engine="h5netcdf", combine="by_coords")
    assert got.VAR_2T.chunks is None and got.sizes["time"] == 48          # one store, one array, no dask
    assert (got.time.values == want.time.values).all()
    assert (got.VAR_2T.values == want.VAR_2T.values).all()
    assert (got.latitude.values == want.latitude.values).all() and (got.longitude.values == want.longitude.values).all()


def test_combined_refs_match_the_netcdf_files(tmp_path):
    _check(tmp_path, _files(tmp_path))


def test_combined_refs_with_blosc_files(tmp_path):
    pytest.importorskip("hdf5plugin")
    _check(tmp_path, _files(tmp_path, blosc={"cname": "lz4", "clevel": 5, "shuffle": "byte"}))


def test_different_chunk_shapes_are_refused_with_a_clear_message(tmp_path):
    files = _files(tmp_path)
    assert netcdf_chunks(files[0][0], "VAR_2T") != netcdf_chunks(files[1][0], "VAR_2T")  # the originals
    refs = [build_single_refs(o) for o, _ in files]
    with pytest.raises(RuntimeError, match="different chunk shapes"):
        build_combined_refs(refs, "VAR_2T", remote_protocol="file")


def test_time_is_fetched_up_front_so_the_merge_makes_no_remote_read(tmp_path, monkeypatch):
    """kerchunk's own remote read of the time chunk fails on S3 (async filesystem on another event loop), so the
    refs handed to the merge must already hold time inline."""
    import kerchunk.combine as kc

    seen = {}
    real = kc.MultiZarrToZarr

    def spy(refs, *a, **kw):
        seen["refs"] = refs
        return real(refs, *a, **kw)

    monkeypatch.setattr(kc, "MultiZarrToZarr", spy)
    files = _files(tmp_path)
    comb = build_combined_refs([build_single_refs(n) for _, n in files], "VAR_2T", remote_protocol="file")
    for r in seen["refs"]:
        time_chunks = {k: v for k, v in r["refs"].items() if k.startswith("time/") and not k.startswith("time/.")}
        assert time_chunks and all(isinstance(v, str) and v.startswith("base64:") for v in time_chunks.values())
        assert any(isinstance(v, list) for k, v in r["refs"].items() if k.startswith("VAR_2T/"))  # data stays virtual
    assert any(isinstance(v, list) for k, v in comb["refs"].items() if k.startswith("VAR_2T/"))
