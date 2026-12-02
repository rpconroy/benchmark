"""--drop-cache: which files a case reads, page-cache eviction and its residency check."""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest
import yaml

from era5bench import cache
from era5bench.config import load_config
from era5bench.results import with_run_label


def _cfg(tmp_path):
    (tmp_path / "zarr" / "t2m").mkdir(parents=True)
    (tmp_path / "zarr" / "t2m" / "0.0.0").write_bytes(os.urandom(200_000))
    (tmp_path / "nc").mkdir()
    ncs = [str(tmp_path / "nc" / f"f{i}.nc") for i in range(2)]
    for n in ncs:
        open(n, "wb").write(os.urandom(100_000))
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs" / "all.json").write_text("{}")
    raw = {"subset": {"time": ["2020-01-01T00", "2020-01-02T23"], "global_field_time": "2020-01-01T12",
                      "point": {"latitude": 40, "longitude": -105}, "box": {"latitude": [25, 50], "longitude": [-125, -65]}},
           "cases": [
               {"name": "z", "format": "zarr", "platform": "lustre", "variable": "v", "url": str(tmp_path / "zarr")},
               {"name": "gcp", "format": "zarr", "platform": "gcp", "variable": "v", "url": "gs://bucket/x.zarr"},
               {"name": "n", "format": "netcdf", "platform": "lustre", "variable": "v", "urls": ncs},
               {"name": "k", "format": "kerchunk", "platform": "lustre", "variable": "v", "netcdf_case": "n",
                "refs_dir": str(tmp_path / "refs")},
               {"name": "iv", "format": "icechunk-virtual", "platform": "lustre", "variable": "v",
                "url": str(tmp_path / "zarr"), "virtual_from": "k"}]}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    return load_config(p), ncs


def test_case_paths(tmp_path):
    cfg, ncs = _cfg(tmp_path)
    names = lambda c: {f.name for f in cache.case_paths(cfg.case(c), cfg)}  # noqa: E731
    assert names("z") == {"0.0.0"}
    assert names("gcp") == set()  # remote: nothing local to drop
    assert names("n") == {"f0.nc", "f1.nc"}
    assert names("k") == {"all.json", "f0.nc", "f1.nc"}  # refs and the netCDF files they point at
    assert names("iv") == {"0.0.0", "f0.nc", "f1.nc"}  # the repo and the netCDF files behind it


def test_run_label_and_grouping_for_cold_cache():
    df = pd.DataFrame({"concurrency": [8, 8], "dask_scheduler": ["threads"] * 2, "drop_cache": [False, True]})
    assert list(with_run_label(df)["run"]) == ["N=8", "N=8, cold cache"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="posix_fadvise/mincore semantics: Linux")
def test_evict_empties_the_page_cache(tmp_path):
    cfg, _ = _cfg(tmp_path)
    files = cache.case_paths(cfg.case("n"), cfg)
    for f in files:
        f.read_bytes()
    assert cache.resident_bytes(files) > 0
    cache.evict(files)
    assert cache.resident_bytes(files) < 0.1 * sum(f.stat().st_size for f in files)


@pytest.mark.skipif(cache.SUPPORTED, reason="only where posix_fadvise is missing")
def test_unsupported_os_says_so(tmp_path):
    with pytest.raises(RuntimeError, match="posix_fadvise"):
        cache.evict([tmp_path])
