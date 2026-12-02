"""Run the benchmark matrix: each (repeat, case, workload) runs in a fresh subprocess.

Repeats are the outermost loop, so cases are interleaved in time. That way slow
drift (filesystem load, network) doesn't bias any one case. Repeat 0 is flagged
``cold``. The OS page cache can't be dropped without root, so later local-disk
repeats may be served partly from memory; ``--drop-cache`` evicts each case's files
(posix_fadvise, no root) before every measurement and records the residency check.

    python -m era5bench.runner -c config/sites.yaml
    python -m era5bench.runner -c config/sites.yaml --cases zarr-lustre netcdf-lustre --repeats 3
    python -m era5bench.runner -c config/sites.yaml --dry-run
    python -m era5bench.runner -c config/sites.yaml --concurrency 1 --workloads bulk_read
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

from .cache import drop as cache_drop
from .config import load_config
from .workloads import WORKLOADS

FIELDS = [
    "timestamp", "host", "pbs_jobid", "config", "case", "format", "platform", "workload",
    "repeat", "cold", "status", "open_s", "read_s", "total_s", "assemble_s", "check", "nbytes", "ntime",
    "dask_chunks", "dask_scheduler", "concurrency", "drop_cache", "resident_before_mb", "resident_after_mb",
    "error",
]


def run_one(config: str, case: str, workload: str, timeout: float, concurrency: int | None = None,
            scheduler: str | None = None) -> dict:
    cmd = [sys.executable, "-m", "era5bench.worker", "-c", config, "--case", case, "--workload", workload]
    if concurrency:
        cmd += ["--concurrency", str(concurrency)]
    if scheduler:
        cmd += ["--scheduler", scheduler]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"exceeded {timeout}s"}
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        return {"status": "error", "error": (proc.stderr or proc.stdout).strip()[-500:]}
    out = json.loads(lines[-1])
    if out.get("status") != "ok":
        sys.stderr.write(out.get("traceback", "") + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--cases", nargs="*", help="case names (default: all enabled)")
    p.add_argument("--workloads", nargs="*", choices=list(WORKLOADS), help="default: all")
    p.add_argument("--repeats", type=int, help="override run.repeats")
    p.add_argument("--timeout", type=float, help="per-run timeout seconds; overrides run.timeout_s and any per-case timeout_s")
    p.add_argument("--concurrency", type=int,
                   help="cap threads/requests in every layer at N (default run.concurrency); recorded in the CSV")
    p.add_argument("--scheduler", choices=["threads", "processes", "synchronous"],
                   help="dask scheduler (default dask.scheduler); 'processes' sidesteps the HDF5 lock for netCDF")
    p.add_argument("--drop-cache", action="store_true",
                   help="evict each case's local files from this node's page cache before every measurement "
                        "(Linux; makes every repeat read from storage, not memory)")
    p.add_argument("-o", "--output", help="CSV path (default results/<config>_<timestamp>.csv)")
    p.add_argument("--dry-run", action="store_true", help="list the matrix and exit")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    if a.cases:
        cases = [cfg.case(n) for n in a.cases]  # explicit request runs even if disabled
    else:
        cases = [c for c in cfg.cases.values() if c.enabled]
    workloads = a.workloads or list(cfg.run.get("workloads", WORKLOADS))
    repeats = a.repeats or int(cfg.run.get("repeats", 5))
    default_timeout = float(cfg.run.get("timeout_s", 1800))

    n, scheduler = cfg.parallelism(a.concurrency, a.scheduler)
    if a.drop_cache and not a.dry_run:
        from .cache import SUPPORTED
        if not SUPPORTED:
            p.error("--drop-cache needs posix_fadvise (Linux)")
    print(f"{len(cases)} cases x {len(workloads)} workloads x {repeats} repeats  "
          f"(concurrency={n}, dask scheduler={scheduler}{', page cache dropped before each run' if a.drop_cache else ''})")
    for c in cases:
        print(f"  {c.name:24s} {c.format:9s} {c.platform}")
    if a.dry_run:
        return 0

    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    out = Path(a.output or f"results/{Path(a.config).stem}_{stamp}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    host = socket.gethostname()

    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        timed_out: set[tuple[str, str]] = set()
        for rep in range(repeats):
            for c in cases:
                for wl in workloads:
                    if (c.name, wl) in timed_out:
                        continue  # it timed out on an earlier repeat; don't spend the timeout again
                    cache = {}
                    if a.drop_cache:
                        cache = {k: v for k, v in cache_drop(c, cfg).items() if k != "files"}
                    res = run_one(str(cfg.path), c.name, wl, a.timeout or c.timeout_s or default_timeout,
                                  a.concurrency, a.scheduler)
                    row = {
                        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                        "host": host,
                        "pbs_jobid": os.environ.get("PBS_JOBID", ""),
                        "config": str(cfg.path),
                        "case": c.name,
                        "format": c.format,
                        "platform": c.platform,
                        "workload": wl,
                        "repeat": rep,
                        "cold": rep == 0,
                        "dask_chunks": json.dumps(cfg.dask.get("chunks")),
                        "dask_scheduler": scheduler,
                        "concurrency": n if n else "",
                        "drop_cache": a.drop_cache,
                        **cache,
                        **res,
                    }
                    w.writerow(row)
                    fh.flush()
                    t = res.get("total_s")
                    tstr = f"{t:8.2f}s" if isinstance(t, float) else f"{res['status']:>9s}"
                    print(f"[rep {rep}] {c.name:24s} {wl:14s} {tstr}  check={res.get('check', '')}", flush=True)
                    if res["status"] != "ok":
                        print(f"          ! {res.get('error', '')[:300]}", flush=True)
                    if res["status"] == "timeout":
                        timed_out.add((c.name, wl))
                        print(f"          skipping the remaining repeats of {c.name} / {wl}", flush=True)

    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
