"""Run ONE timed (case, workload) measurement and print a JSON line.

Run by ``era5bench.runner`` in a fresh subprocess, so caches don't carry over
between repeats.

    python -m era5bench.worker -c config/sites.yaml --case zarr-lustre --workload point_series
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

from .config import Config, load_config


def configure_concurrency(n: int | None, scheduler: str = "threads") -> dict:
    """Cap every layer that can read or decode in parallel at ``n``, so all cases get the same budget.

    * dask (kerchunk, multi-file netCDF): ``num_workers`` and the scheduler.
    * zarr (zarr, icechunk, icechunk-virtual without dask): ``async.concurrency`` bounds in-flight chunk
      requests and ``threading.max_workers`` the codec thread pool; both default higher than 8.
    * icechunk's Rust runtime: ``TOKIO_WORKER_THREADS``, read when the runtime starts, so it must be set
      before icechunk is first used (each measurement is a fresh process, so it is).
    ``n=None`` leaves the library defaults alone. h5py/HDF5 and netcdf4-C have no setting: they serialise
    reads behind their own lock.
    """
    import dask
    import zarr

    settings: dict = {"scheduler": scheduler}
    if n:
        settings["num_workers"] = n
        zarr.config.set({"async.concurrency": n, "threading.max_workers": n})
        os.environ["TOKIO_WORKER_THREADS"] = str(n)
    dask.config.set(settings)
    return settings


def measure(cfg: Config, case_name: str, workload: str, concurrency: int | None = None,
            scheduler: str | None = None) -> dict:
    from .openers import open_case_split
    from .workloads import WORKLOADS

    case = cfg.case(case_name)
    fn = WORKLOADS[workload]
    configure_concurrency(*cfg.parallelism(concurrency, scheduler))

    # Timed: opening the stores. Untimed: ``finish`` (for kerchunk, joining the per-file datasets in xarray).
    t0 = time.perf_counter()
    opened, finish = open_case_split(case, cfg)
    t1 = time.perf_counter()
    ds = finish(opened)
    t2 = time.perf_counter()
    check, nbytes = fn(ds, cfg.subset)
    t3 = time.perf_counter()
    ds.close()

    return {
        "status": "ok",
        "open_s": t1 - t0,
        "read_s": t3 - t2,
        "total_s": (t1 - t0) + (t3 - t2),
        "assemble_s": t2 - t1,  # excluded from open_s / read_s / total_s
        "check": check,
        "nbytes": nbytes,
        "ntime": int(ds.sizes.get("time", 0)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--workload", required=True)
    p.add_argument("--concurrency", type=int, help="override run.concurrency")
    p.add_argument("--scheduler", choices=["threads", "processes", "synchronous"], help="override dask.scheduler")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    try:
        out = measure(cfg, a.case, a.workload, a.concurrency, a.scheduler)
    except Exception as e:  # report failures as data rather than crashing the run
        out = {"status": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    print(json.dumps(out))
    return 0 if out["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
