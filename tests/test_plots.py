"""Charts render from a synthetic results CSV (no benchmark run needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from era5bench.plots import make_plots  # noqa: E402

CASES = [("zarr-gcp", "zarr", "gcp"), ("zarr-lustre", "zarr", "lustre"), ("icechunk-boreas", "icechunk", "boreas"),
         ("netcdf-tds", "netcdf", "tds")]


def synthetic(repeats=4) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for i, (case, fmt, plat) in enumerate(CASES):
        for w in ("open_only", "global_field", "point_series", "regional_mean", "bulk_read"):
            for r in range(repeats):
                ok = not (case == "netcdf-tds" and w == "bulk_read")  # one case with only failures
                base = 0.2 * (i + 1) * (3 if r == 0 else 1)
                rows.append(dict(case=case, format=fmt, platform=plat, workload=w, repeat=r, cold=r == 0,
                                 status="ok" if ok else "error", open_s=base * rng.uniform(0.9, 1.1),
                                 read_s=base * 5 * rng.uniform(0.9, 1.1), total_s=base,
                                 nbytes=0 if w == "open_only" else 7e8, check=1.0, ntime=48))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_make_plots(tmp_path, theme):
    paths = make_plots(synthetic(), tmp_path, theme)
    assert {p.name for p in paths} == {"startup.png", "throughput.png", "read_times.png"}
    assert all(p.stat().st_size > 5000 for p in paths)


def test_single_repeat_and_missing_bulk(tmp_path):
    df = synthetic(repeats=1)
    df = df[df["workload"] != "bulk_read"]
    paths = make_plots(df, tmp_path)
    assert {p.name for p in paths} == {"startup.png", "read_times.png"}


def test_throughput_one_panel_per_run(tmp_path):
    base = synthetic()
    runs = []
    for n, sched, k in [(1, "threads", 0.2), (8, "threads", 1.0), (8, "processes", 0.6)]:
        d = base.copy()
        d["read_s"] = d["read_s"] / k
        d["concurrency"], d["dask_scheduler"] = n, sched
        runs.append(d)
    df = pd.concat(runs, ignore_index=True)
    paths = make_plots(df, tmp_path)
    assert {p.name for p in paths} == {"startup.png", "throughput.png", "read_times.png"}
    assert all(p.stat().st_size > 5000 for p in paths)


def test_linear_scale(tmp_path):
    paths = make_plots(synthetic(), tmp_path, log=False)
    assert {p.name for p in paths} == {"startup.png", "throughput.png", "read_times.png"}
    assert all(p.stat().st_size > 5000 for p in paths)
