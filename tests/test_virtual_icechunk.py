"""icechunk-virtual: an Icechunk repo whose chunks reference the netCDF files, built from the kerchunk refs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

pytest.importorskip("virtualizarr")
pytest.importorskip("obstore")

from era5bench.config import load_config  # noqa: E402
from era5bench.openers import kerchunk_ref_pairs  # noqa: E402
from era5bench.prep import build_single_refs, build_virtual_icechunk, rechunk_netcdf, write_refs  # noqa: E402
from era5bench.worker import measure  # noqa: E402
from era5bench.workloads import WORKLOADS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _originals(tmp_path):
    t = pd.date_range("2020-01-01", periods=48, freq="h")
    lat, lon = np.arange(90, -90.1, -2.5), np.arange(0, 360, 2.5)
    ds = xr.Dataset({"VAR_2T": (("time", "latitude", "longitude"),
                                (250 + 40 * np.random.default_rng(0).random((48, lat.size, lon.size))).astype("f4"))},
                    coords={"time": t, "latitude": lat, "longitude": lon})
    out = []
    (tmp_path / "orig").mkdir()
    for i, cs in enumerate([(12, 20, 40), (8, 24, 36)]):  # different chunk shapes, like d633000
        p = str(tmp_path / "orig" / f"f{i}.nc")
        part = ds.isel(time=slice(24 * i, 24 * i + 24))
        # Like d633000: a helper variable along an UNLIMITED time dimension (stored with chunk length 1024 > 24).
        part = part.assign(utc_date=("time", (2020010100 + np.arange(24 * i, 24 * i + 24)).astype("i4")))
        part.to_netcdf(
            p, engine="h5netcdf", unlimited_dims=["time"],
            encoding={"VAR_2T": {"zlib": True, "shuffle": True, "chunksizes": cs},
                      "time": {"units": "hours since 1900-01-01 00:00:00", "chunksizes": (1024,)},
                      "utc_date": {"chunksizes": (1024,)}})
        out.append(p)
    return out


def _setup(tmp_path, *, rechunk=True, inline_threshold=0):
    """Config with netCDF case n, kerchunk case k and icechunk-virtual case iv; refs built, repo not yet."""
    tmp_path = tmp_path.resolve()
    originals = _originals(tmp_path)
    (tmp_path / "nc").mkdir()
    ncs = []
    for o in originals:
        n = str(tmp_path / "nc" / Path(o).name)
        if rechunk:
            rechunk_netcdf(o, n, "VAR_2T", (1, 73, 144))
        else:
            Path(n).write_bytes(Path(o).read_bytes())
        ncs.append(n)
    raw = {
        "subset": {"time": ["2020-01-01T00", "2020-01-02T23"], "global_field_time": "2020-01-01T12",
                   "point": {"latitude": 40, "longitude": -105}, "box": {"latitude": [25, 50], "longitude": [-125, -65]}},
        "dask": {"chunks": None, "scheduler": "threads", "num_workers": 2}, "run": {"repeats": 1, "timeout_s": 120},
        "cases": [
            {"name": "n", "format": "netcdf", "platform": "lustre", "variable": "VAR_2T", "urls": ncs},
            {"name": "k", "format": "kerchunk", "platform": "lustre", "variable": "VAR_2T", "netcdf_case": "n",
             "refs_dir": str(tmp_path / "refs")},
            {"name": "iv", "format": "icechunk-virtual", "platform": "lustre", "variable": "VAR_2T",
             "url": str(tmp_path / "iv"), "virtual_from": "k"},
        ],
        "prep": {"netcdf_source": "n", "netcdf_chunks": [1, 73, 144], "netcdf_targets": ["n"],
                 "kerchunk_cases": ["k"], "virtual_icechunk_targets": ["iv"], "kerchunk_refs_name": "all.json"},
    }
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    cfg = load_config(p)
    for nc, ref in kerchunk_ref_pairs(cfg.case("k"), cfg):
        write_refs(build_single_refs(nc, inline_threshold=inline_threshold), ref)
    return cfg, p


def test_virtual_icechunk_reads_the_same_values_as_netcdf(tmp_path):
    cfg, _ = _setup(tmp_path)
    build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)
    for w in WORKLOADS:
        a, b = measure(cfg, "iv", w), measure(cfg, "n", w)
        assert a["status"] == "ok" and a["ntime"] == 48, (w, a)
        assert a["check"] == pytest.approx(b["check"]), w


def test_skips_existing_and_rebuilds_with_overwrite(tmp_path, capsys):
    cfg, _ = _setup(tmp_path)
    build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)
    build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)
    assert "[skip]" in capsys.readouterr().out
    build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg, overwrite=True)
    assert measure(cfg, "iv", "global_field")["status"] == "ok"


def test_unrechunked_files_fail_with_a_clear_message(tmp_path):
    cfg, _ = _setup(tmp_path, rechunk=False)
    with pytest.raises(RuntimeError, match="rechunk them first"):
        build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)


def test_inlined_refs_fail_with_a_clear_message(tmp_path):
    cfg, _ = _setup(tmp_path, inline_threshold=1000)  # inlines the small coordinate arrays
    with pytest.raises(RuntimeError, match="inlined data"):
        build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)


def test_helper_variable_on_the_unlimited_dimension_is_loaded_not_virtual(tmp_path):
    """utc_date has chunk length 1024 > its length (as in d633000) and cannot be concatenated as references, so it
    is loaded into the repo; only VAR_2T stays virtual."""
    from era5bench.openers import open_icechunk_case

    cfg, _ = _setup(tmp_path)
    build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)
    ds = open_icechunk_case(cfg.case("iv"), cfg)
    assert ds["utc_date"].shape == (48,)
    assert ds["utc_date"].values[0] == 2020010100 and ds["utc_date"].values[-1] == 2020010147


def test_missing_refs_say_to_run_prep_kerchunk(tmp_path):
    cfg, _ = _setup(tmp_path)
    for _, ref in kerchunk_ref_pairs(cfg.case("k"), cfg):
        Path(ref).unlink()
    with pytest.raises(FileNotFoundError, match="prep_kerchunk"):
        build_virtual_icechunk(cfg.case("k"), cfg.case("iv"), cfg)


def test_prep_all_builds_and_rebuilds_the_virtual_repo(tmp_path):
    cfg, p = _setup(tmp_path)
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "prep_all.py"), "-c", str(p), *a],  # noqa: E731
                                    capture_output=True, text=True)
    r = run("--skip", "zarr", "icechunk", "netcdf")  # refs already exist, so only the virtual step builds
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "[virtual]" in r.stdout and "all values agree" in r.stdout
    r2 = run("--skip", "zarr", "icechunk", "netcdf")
    assert r2.returncode == 0 and "[skip]" in r2.stdout
    r3 = run("--skip", "zarr", "icechunk", "netcdf", "--overwrite")  # kerchunk regenerated -> repo rebuilt
    assert r3.returncode == 0 and "committed" in r3.stdout
