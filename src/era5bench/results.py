"""Summarise benchmark CSVs.

    python -m era5bench.results results/*.csv
    python -m era5bench.results results/*.csv --warm-only --metric read_s
    python -m era5bench.results results/*.csv --plot [DIR] [--theme dark] [--linear]   # PNG charts
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd


def with_run_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``run`` ("N=8", "N=1", "N=8, dask processes", "N=8, cold cache", or "default" for CSVs from before the concurrency
    column), so runs at different concurrency never get pooled. Idempotent."""
    if "run" in df:
        return df
    df = df.copy()
    if "concurrency" not in df:
        df["concurrency"] = np.nan
    if "dask_scheduler" not in df:
        df["dask_scheduler"] = "threads"
    df["dask_scheduler"] = df["dask_scheduler"].fillna("threads")
    n = pd.to_numeric(df["concurrency"], errors="coerce")
    sched = df["dask_scheduler"].where(df["dask_scheduler"] == "threads", ", dask " + df["dask_scheduler"])
    sched = sched.where(df["dask_scheduler"] != "threads", "")
    df["run"] = np.where(n.notna(), "N=" + n.fillna(0).astype(int).astype(str) + sched, "default")
    if "drop_cache" in df:  # runs with the page cache evicted are a different experiment: never pool with warm
        dropped = df["drop_cache"].astype(str).str.lower().eq("true")
        df["run"] = np.where(dropped, df["run"] + ", cold cache", df["run"])
    return df


def load(paths: list[str]) -> pd.DataFrame:
    return with_run_label(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))


def summarise(df: pd.DataFrame, metric: str = "total_s", warm_only: bool = False) -> pd.DataFrame:
    df = with_run_label(df)
    ok = df[df["status"] == "ok"]
    if warm_only:
        ok = ok[~ok["cold"].astype(str).str.lower().eq("true")]
    g = ok.groupby(["workload", "run", "format", "platform", "case"])[metric]
    out = g.agg(["count", "median", "min", "max"]).reset_index()
    cold = (
        df[(df["status"] == "ok") & df["cold"].astype(str).str.lower().eq("true")]
        .groupby(["workload", "run", "case"])[metric].median().rename("cold").reset_index()
    )
    out = out.merge(cold, on=["workload", "run", "case"], how="left") if not warm_only else out
    return out.sort_values(["workload", "run", "median"])


def check_consistency(df: pd.DataFrame, rtol: float = 1e-4) -> pd.DataFrame:
    """Per workload and run: each case's check value and its relative difference from the median across cases."""
    df = with_run_label(df)
    ok = df[(df["status"] == "ok") & (df["workload"] != "open_only")]
    per = ok.groupby(["workload", "run", "case"])["check"].median().reset_index()
    ref = per.groupby(["workload", "run"])["check"].transform("median")
    per["rel_diff"] = (per["check"] - ref).abs() / ref.abs()
    per["consistent"] = per["rel_diff"] <= rtol
    return per


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+")
    p.add_argument("--metric", default="total_s", choices=["total_s", "open_s", "read_s"])
    p.add_argument("--warm-only", action="store_true", help="exclude repeat 0")
    p.add_argument("--plot", nargs="?", const="results/plots", metavar="DIR",
                   help="also write startup/throughput/read-time PNG charts to DIR (default results/plots)")
    p.add_argument("--theme", choices=["light", "dark"], default="light", help="chart theme for --plot")
    p.add_argument("--linear", action="store_true", help="linear x axes for --plot (default: log)")
    a = p.parse_args(argv)

    df = load(a.csv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(f"== {a.metric} (seconds) ==")
    print(summarise(df, a.metric, a.warm_only).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n== check-value consistency across cases ==")
    print(check_consistency(df).to_string(index=False))
    bad = df[df["status"] != "ok"]
    if len(bad):
        print(f"\n== {len(bad)} failed runs ==")
        print(bad[["case", "workload", "repeat", "status", "error"]].to_string(index=False))
    if a.plot:
        from .plots import make_plots  # lazy: matplotlib is only needed for charts

        for path in make_plots(df, a.plot, a.theme, log=not a.linear):
            print(f"[plots] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
