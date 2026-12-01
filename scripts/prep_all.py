"""Stage everything the benchmark reads, in dependency order, with one command.

Steps (each one is the script of the same name, so you can still run them one at a time):

    zarr      prep_copy_zarr.py       ARCO subset: GCS -> Lustre -> Campaign, Boreas
    icechunk  prep_copy_icechunk.py   Icechunk repos built from the Lustre zarr copy
    netcdf    prep_copy_netcdf.py     d633000 rechunked -> Lustre, then copied to Campaign scratch and Boreas
    kerchunk  prep_kerchunk.py        per-file refs, then one combined refs file per case
    virtual   prep_virtual_icechunk.py  Icechunk repos whose chunks reference the netCDF files, built from the refs
    check     check_netcdf_chunks.py  every staged netCDF file (and the TDS) has the target chunking
    verify    runner smoke test       one cheap read (global_field) per enabled case; values must agree

Everything is idempotent: data that is already staged is skipped. The netcdf step also replaces existing
files that have the wrong chunking (e.g. the originals on Lustre), and if it changed any file the kerchunk
step regenerates its refs, because refs for old files would point at the wrong bytes; if the refs changed, the
virtual Icechunk repos (which record byte ranges from them) are rebuilt too.

    python scripts/prep_all.py                       # everything
    python scripts/prep_all.py --dry-run             # show what would run
    python scripts/prep_all.py --skip zarr icechunk  # leave steps out
    python scripts/prep_all.py --steps netcdf kerchunk check
    python scripts/prep_all.py --overwrite           # redo every step from scratch (re-copies everything)

It stops at the first failed step, since later steps depend on earlier ones; --keep-going continues anyway.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

from _common import load_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
STEPS = ["zarr", "icechunk", "netcdf", "kerchunk", "virtual", "check", "verify"]
SCRIPT_OF = {
    "zarr": "prep_copy_zarr.py",
    "icechunk": "prep_copy_icechunk.py",
    "netcdf": "prep_copy_netcdf.py",
    "kerchunk": "prep_kerchunk.py",
    "virtual": "prep_virtual_icechunk.py",
    "check": "check_netcdf_chunks.py",
}
CHANGED_MARKERS = ("[rechunk]", "[stale]", "[copy]", "[put ]")  # lines the netcdf step prints when it writes
REFS_MARKER = "[refs] wrote"  # ... and the kerchunk step


def stream(cmd: list[str], env: dict) -> tuple[int, list[str]]:
    """Run ``cmd``, echoing its output live; returns (exit code, output lines)."""
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return proc.wait(), lines


def verify(config: str, env: dict, include_tds: bool) -> int:
    """One global_field read per enabled case; fail on any error or if the cases disagree on the value."""
    from era5bench.results import check_consistency, load

    cfg = load_config(config)
    cases = [c.name for c in cfg.cases.values() if c.enabled and (include_tds or c.platform != "tds")]
    out = ROOT / "results" / f"prep_verify_{dt.datetime.now():%Y%m%dT%H%M%S}.csv"
    rc, _ = stream([sys.executable, "-m", "era5bench.runner", "-c", config, "--workloads", "global_field",
                    "--repeats", "1", "--cases", *cases, "-o", str(out)], env)
    if not out.exists():
        return rc or 1
    df = load([str(out)])
    bad = df[df["status"] != "ok"]
    cons = check_consistency(df)
    print()
    if len(bad):
        print("failed reads:\n" + bad[["case", "status", "error"]].to_string(index=False))
    if len(cons) and not cons["consistent"].all():
        print("cases that disagree on the value read:\n" + cons[~cons["consistent"]].to_string(index=False))
    ok = not len(bad) and bool(cons["consistent"].all()) if len(cons) else not len(bad)
    print(f"[verify] {len(df) - len(bad)}/{len(df)} cases read OK" + ("; all values agree" if ok else ""))
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="config/sites.yaml")
    p.add_argument("--steps", nargs="+", choices=STEPS, help="run only these steps (default: all, in order)")
    p.add_argument("--skip", nargs="+", choices=STEPS, default=[], help="leave these steps out")
    p.add_argument("--overwrite", action="store_true", help="redo every step from scratch (re-copies all data)")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    p.add_argument("--verify-tds", action="store_true", help="include the (slow) TDS case in the verify step")
    p.add_argument("--dry-run", action="store_true", help="print what would run and exit")
    a = p.parse_args()

    cfg_path = Path(a.config)
    a.config = str(cfg_path.resolve() if cfg_path.exists() else ROOT / cfg_path)  # children run from the repo root
    steps = [s for s in STEPS if (not a.steps or s in a.steps) and s not in a.skip]
    env = dict(os.environ)
    # The runner starts a worker process per measurement; make sure it can import era5bench without an install.
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    sys.path.insert(0, str(ROOT / "src"))
    load_config(a.config)  # fail early on a bad config

    def command(step: str, netcdf_changed: bool, refs_changed: bool = False) -> list[str]:
        cmd = [sys.executable, str(SCRIPTS / SCRIPT_OF[step]), "-c", a.config]
        if step == "netcdf":
            cmd.append("--overwrite" if a.overwrite else "--replace-stale")
        elif step == "kerchunk" and (a.overwrite or netcdf_changed):
            cmd.append("--overwrite")
        elif step == "virtual" and (a.overwrite or refs_changed):
            cmd.append("--overwrite")
        elif a.overwrite and step in ("zarr", "icechunk"):
            cmd.append("--overwrite")
        return cmd

    if a.dry_run:
        for i, s in enumerate(steps, 1):
            what = "runner smoke test (global_field, 1 repeat, every enabled case)" if s == "verify" else " ".join(
                command(s, False)[1:]).replace(f"{SCRIPTS}/", "scripts/").replace(f"{ROOT}/", "")
            extra = {"kerchunk": "   [+ --overwrite if the netcdf step changed any file]",
                     "virtual": "   [+ --overwrite if the kerchunk refs were regenerated]"}.get(s, "") if not a.overwrite else ""
            print(f"{i}. {s:9s} {what}{extra}")
        return 0

    results, netcdf_changed, refs_changed, failed = [], False, False, False
    t_all = time.time()
    for s in steps:
        if failed and not a.keep_going:
            results.append((s, "not run", 0.0))
            continue
        print(f"\n{'=' * 78}\n== {s}\n{'=' * 78}", flush=True)
        t0 = time.time()
        if s == "verify":
            rc = verify(a.config, env, a.verify_tds)
        else:
            cmd = command(s, netcdf_changed, refs_changed)
            if s == "kerchunk" and "--overwrite" in cmd and not a.overwrite:
                print("[note] the netcdf step changed files, so the kerchunk refs are regenerated")
            if s == "virtual" and "--overwrite" in cmd and not a.overwrite:
                print("[note] the kerchunk refs were regenerated, so the virtual Icechunk repos are rebuilt")
            rc, lines = stream(cmd, env)
            if s == "netcdf":
                netcdf_changed = any(l.startswith(CHANGED_MARKERS) for l in lines)
            elif s == "kerchunk":
                refs_changed = any(l.startswith(REFS_MARKER) for l in lines)
        results.append((s, "ok" if rc == 0 else f"FAILED (exit {rc})", time.time() - t0))
        failed |= rc != 0

    print(f"\n{'=' * 78}\nSummary (total {(time.time() - t_all) / 60:.1f} min)")
    for s, status, sec in results:
        print(f"  {s:9s} {status:16s} {sec / 60:6.1f} min")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
