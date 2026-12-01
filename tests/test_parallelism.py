"""Concurrency caps are applied to every layer, and runs at different caps are never pooled."""

from __future__ import annotations

import os

import pandas as pd
import pytest
import zarr
from era5bench.config import Config, Subset
from era5bench.results import check_consistency, summarise, with_run_label
from era5bench.worker import configure_concurrency


def cfg(**kw) -> Config:
    sub = Subset(time=("a", "b"), global_field_time="a", point={}, box={})
    return Config(path=None, subset=sub, cases={}, **kw)


def test_parallelism_resolution():
    assert cfg(run={"concurrency": 8}, dask={"num_workers": 4}).parallelism() == (8, "threads")
    assert cfg(dask={"num_workers": 4, "scheduler": "synchronous"}).parallelism() == (4, "synchronous")
    assert cfg(run={"concurrency": 8}).parallelism(1, "processes") == (1, "processes")
    assert cfg().parallelism() == (None, "threads")


def test_configure_concurrency_caps_every_layer(monkeypatch):
    import dask

    monkeypatch.delenv("TOKIO_WORKER_THREADS", raising=False)
    before = {k: zarr.config.get(k) for k in ("async.concurrency", "threading.max_workers")}
    try:
        configure_concurrency(3, "threads")
        assert zarr.config.get("async.concurrency") == 3
        assert zarr.config.get("threading.max_workers") == 3
        assert os.environ["TOKIO_WORKER_THREADS"] == "3"
        assert dask.config.get("num_workers") == 3 and dask.config.get("scheduler") == "threads"
    finally:
        zarr.config.set(before)
        os.environ.pop("TOKIO_WORKER_THREADS", None)


def test_none_leaves_defaults(monkeypatch):
    monkeypatch.delenv("TOKIO_WORKER_THREADS", raising=False)
    before = zarr.config.get("async.concurrency")
    configure_concurrency(None, "threads")
    assert zarr.config.get("async.concurrency") == before and "TOKIO_WORKER_THREADS" not in os.environ


def frame() -> pd.DataFrame:
    rows = []
    for n, sched, read_s in [(8, "threads", 1.0), (1, "threads", 4.0), (8, "processes", 2.0)]:
        for r in range(2):
            rows.append(dict(case="netcdf-lustre", format="netcdf", platform="lustre", workload="bulk_read",
                             repeat=r, cold=r == 0, status="ok", read_s=read_s, total_s=read_s, check=1.0,
                             concurrency=n, dask_scheduler=sched))
    return pd.DataFrame(rows)


def test_run_labels_and_no_pooling():
    df = with_run_label(frame())
    assert set(df["run"]) == {"N=8", "N=1", "N=8, dask processes"}
    s = summarise(df, "read_s", warm_only=True)
    assert dict(zip(s["run"], s["median"])) == {"N=1": 4.0, "N=8": 1.0, "N=8, dask processes": 2.0}
    assert set(check_consistency(df)["run"]) == set(df["run"])


def test_legacy_csv_without_concurrency_column():
    df = frame().drop(columns=["concurrency", "dask_scheduler"])
    assert set(with_run_label(df)["run"]) == {"default"}
