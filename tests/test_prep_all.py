"""prep_all.py runs the staging steps in order and handles stale data; the TDS chunk parser reads a real .das."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from era5bench.prep import netcdf_chunks, parse_das_chunks, rechunk_netcdf

ROOT = Path(__file__).resolve().parents[1]

DAS = """Attributes {
    VAR_2T {
        String long_name "2 metre temperature";
        Float32 _FillValue 9.999E20;
        UInt32 _ChunkSizes 27, 139, 277;
    }
    latitude {
        UInt32 _ChunkSizes 721;
    }
}"""


def test_parse_das_chunks():
    assert parse_das_chunks(DAS, "VAR_2T") == (27, 139, 277)
    assert parse_das_chunks(DAS, "latitude") == (721,)
    assert parse_das_chunks(DAS, "VAR_3T") is None


def _fixture(tmp_path):
    t = pd.date_range("2020-01-01", periods=48, freq="h")
    lat, lon = np.arange(90, -90.1, -2.5), np.arange(0, 360, 2.5)
    ds = xr.Dataset({"VAR_2T": (("time", "latitude", "longitude"),
                                (250 + np.random.default_rng(0).random((48, lat.size, lon.size))).astype("f4"))},
                    coords={"time": t, "latitude": lat, "longitude": lon})
    srcs = []
    (tmp_path / "src").mkdir()
    for i, cs in enumerate([(12, 20, 40), (8, 24, 36)]):
        p = str(tmp_path / "src" / f"f{i}.nc")
        ds.isel(time=slice(24 * i, 24 * i + 24)).to_netcdf(
            p, engine="h5netcdf", encoding={"VAR_2T": {"zlib": True, "chunksizes": cs}})
        srcs.append(p)
    return srcs


def _config(tmp_path, srcs):
    mk = lambda b: [str(tmp_path / b / "f0.nc"), str(tmp_path / b / "f1.nc")]  # noqa: E731
    raw = {
        "subset": {"time": ["2020-01-01T00", "2020-01-02T23"], "global_field_time": "2020-01-01T12",
                   "point": {"latitude": 40, "longitude": -105}, "box": {"latitude": [25, 50], "longitude": [-125, -65]}},
        "dask": {"chunks": None, "scheduler": "threads", "num_workers": 2}, "run": {"repeats": 1, "timeout_s": 120},
        "cases": [
            {"name": "src", "format": "netcdf", "platform": "campaign", "variable": "VAR_2T", "urls": srcs, "enabled": False},
            {"name": "a", "format": "netcdf", "platform": "lustre", "variable": "VAR_2T", "urls": mk("a")},
            {"name": "b", "format": "netcdf", "platform": "campaign", "variable": "VAR_2T", "urls": mk("b")},
            {"name": "ka", "format": "kerchunk", "platform": "lustre", "variable": "VAR_2T", "netcdf_case": "a",
             "refs_dir": str(tmp_path / "ka")},
        ],
        "prep": {"netcdf_source": "src", "netcdf_chunks": [1, 73, 144], "netcdf_targets": ["a", "b"],
                 "kerchunk_cases": ["ka"], "kerchunk_refs_name": "all.json"},
    }
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def prep_all(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "prep_all.py"), *args],
                          capture_output=True, text=True)


def test_dry_run_lists_steps_in_order():
    r = prep_all("-c", str(ROOT / "config" / "sites.yaml"), "--dry-run")
    assert r.returncode == 0
    order = [line.split()[1] for line in r.stdout.splitlines() if line[:1].isdigit()]
    assert order == ["zarr", "icechunk", "netcdf", "kerchunk", "virtual", "check", "verify"]
    r = prep_all("-c", str(ROOT / "config" / "sites.yaml"), "--dry-run", "--skip", "zarr", "icechunk", "verify")
    assert [line.split()[1] for line in r.stdout.splitlines() if line[:1].isdigit()] == [
        "netcdf", "kerchunk", "virtual", "check"]


def test_replace_stale_only_replaces_wrong_chunking(tmp_path):
    src = _fixture(tmp_path)[0]
    dst = str(tmp_path / "out.nc")
    shutil.copy(src, dst)  # an "original" sitting at the target path
    with pytest.raises(RuntimeError, match="--replace-stale"):
        rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144))
    rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144), replace_stale=True)
    assert netcdf_chunks(dst, "VAR_2T") == (1, 73, 144)
    mtime = Path(dst).stat().st_mtime_ns
    rechunk_netcdf(src, dst, "VAR_2T", (1, 73, 144), replace_stale=True)  # already right: left alone
    assert Path(dst).stat().st_mtime_ns == mtime


def test_prep_all_end_to_end_with_stale_data(tmp_path):
    srcs = _fixture(tmp_path)
    cfg = _config(tmp_path, srcs)
    (tmp_path / "a").mkdir()
    shutil.copy(srcs[0], tmp_path / "a" / "f0.nc")  # stale file at the target ...
    (tmp_path / "ka").mkdir()
    (tmp_path / "ka" / "f0.nc.json").write_text(json.dumps({"version": 1, "refs": {"STALE": "yes"}}))  # ... and stale refs
    (tmp_path / "ka" / "all.json").write_text(json.dumps({"version": 1, "refs": {"STALE": "yes"}}))  # ... and combined
    r = prep_all("-c", str(cfg), "--skip", "zarr", "icechunk", "virtual")
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "[stale]" in r.stdout and "refs are regenerated" in r.stdout
    assert "STALE" not in (tmp_path / "ka" / "f0.nc.json").read_text()
    assert "STALE" not in (tmp_path / "ka" / "all.json").read_text()  # the combined refs follow the per-file ones
    assert all(netcdf_chunks(str(tmp_path / d / f), "VAR_2T") == (1, 73, 144) for d in "ab" for f in ("f0.nc", "f1.nc"))
    assert "all values agree" in r.stdout
    r2 = prep_all("-c", str(cfg), "--skip", "zarr", "icechunk", "virtual")  # second run: nothing to do
    assert r2.returncode == 0 and "[rechunk]" not in r2.stdout and "refs are regenerated" not in r2.stdout
    assert "[combined] wrote" not in r2.stdout


def test_prep_all_stops_at_the_first_failed_step(tmp_path):
    srcs = _fixture(tmp_path)
    cfg = _config(tmp_path, srcs)
    Path(srcs[1]).unlink()  # the second source file is missing, so the netcdf step fails
    r = prep_all("-c", str(cfg), "--skip", "zarr", "icechunk", "virtual")
    assert r.returncode == 1 and "FAILED" in r.stdout and "not run" in r.stdout
