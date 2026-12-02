"""Charts for benchmark CSVs: startup time, sustained throughput, and per-workload read time.

Dot-and-range plots on a log axis by default (a bar's length is meaningless on a log scale; pass ``log=False`` /
``--linear`` for a linear axis starting at zero): the dot is the median
of the warm repeats, the line spans their min-max, and a diamond marks the first (cold) run. Colour is the
platform; rows are grouped by format and every row carries its name and value, so colour is never the only
identifier.

    python -m era5bench.results results/*.csv --plot [DIR] [--theme dark]
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from .results import with_run_label  # noqa: E402

DPI = 150
FORMAT_ORDER = ["zarr", "icechunk", "icechunk-virtual", "kerchunk", "netcdf"]
PLATFORM_ORDER = ["gcp", "boreas", "campaign", "lustre", "tds", "flash"]  # fixed categorical slots 1-6, never cycled
READ_WORKLOADS = ["global_field", "point_series", "regional_mean"]

# Reference palette (categorical slots 1-8 in fixed order, stepped per mode) and chart chrome.
THEMES = {
    "light": dict(
        surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
        series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    ),
    "dark": dict(
        surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
        series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    ),
}


def _is_cold(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def _rows(df: pd.DataFrame) -> list[dict]:
    """One row per case, ordered by format then platform."""
    cases = df[["case", "format", "platform"]].drop_duplicates().to_dict("records")

    def key(c):
        f = FORMAT_ORDER.index(c["format"]) if c["format"] in FORMAT_ORDER else len(FORMAT_ORDER)
        p = PLATFORM_ORDER.index(c["platform"]) if c["platform"] in PLATFORM_ORDER else len(PLATFORM_ORDER)
        return f, p, c["case"]

    return sorted(cases, key=key)


def _platform_colors(df: pd.DataFrame, theme: dict) -> dict[str, str]:
    """Platform -> colour. Known platforms keep their slot; any others take the next free slots in order."""
    plats = list(dict.fromkeys(df["platform"]))
    order = [p for p in PLATFORM_ORDER if p in plats]
    order += [p for p in plats if p not in PLATFORM_ORDER]
    slots = {p: PLATFORM_ORDER.index(p) for p in order if p in PLATFORM_ORDER}
    nxt = len(PLATFORM_ORDER)
    for p in order:
        if p not in slots:
            slots[p] = nxt
            nxt += 1
    if max(slots.values()) >= len(theme["series"]):
        raise ValueError("more platforms than categorical colour slots; fold or facet them")
    return {p: theme["series"][i] for p, i in slots.items()}


def _stats(df: pd.DataFrame, values: pd.Series) -> dict[str, dict]:
    """Per case: centre (median of warm repeats), range (warm min-max) and the cold-run value."""
    out: dict[str, dict] = {}
    d = df.assign(_v=values)
    d = d[(d["status"] == "ok") & d["_v"].notna() & np.isfinite(d["_v"]) & (d["_v"] > 0)]
    for case, g in d.groupby("case"):
        cold = _is_cold(g["cold"])
        warm = g.loc[~cold, "_v"]
        if len(warm):
            out[case] = dict(
                center=float(warm.median()),
                lo=float(warm.min()) if len(warm) > 1 else None,
                hi=float(warm.max()) if len(warm) > 1 else None,
                cold=float(g.loc[cold, "_v"].median()) if cold.any() else None,
            )
        else:  # only the cold run exists (e.g. --repeats 1)
            out[case] = dict(center=float(g["_v"].median()), lo=None, hi=None, cold=None)
    return out


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else f"{v:.3g}"


def _layout(rows: list[dict]) -> tuple[list[tuple], float]:
    """Vertical layout: a header line per format group, then one line per case."""
    items, y, last = [], 0.0, None
    for r in rows:
        if r["format"] != last:
            if last is not None:
                y += 0.5
            items.append(("header", r["format"], y))
            y += 1.0
            last = r["format"]
        items.append(("row", r, y))
        y += 1.0
    return items, y


def _xlim(*all_stats: dict[str, dict], log: bool = True) -> tuple[float, float]:
    vals = [v for stats in all_stats for s in stats.values() for v in (s["center"], s["lo"], s["hi"], s["cold"]) if v]
    lo, hi = min(vals), max(vals)
    if not log:
        return 0.0, hi * 1.15  # from zero, with headroom for the value labels
    xmin = 10 ** math.floor(math.log10(lo / 3))  # room for a value label left of the dot
    xmax = hi * 4  # headroom for the value labels
    if xmax <= xmin * 10:
        xmax = xmin * 10
    return xmin, xmax


def _style_axes(ax, th: dict, log: bool = True) -> None:
    ax.set_facecolor(th["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["axis"])
    ax.tick_params(axis="x", colors=th["ink2"], labelsize=8, length=3, color=th["axis"])
    ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=th["ink2"])
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
    ax.grid(axis="x", which="major", color=th["grid"], linewidth=0.7)
    ax.set_axisbelow(True)


def _panel(ax, items, ymax, stats, colors, th, *, xlabel, show_names=True, show_headers=True, xlim=None, log=True):
    _style_axes(ax, th, log)
    xmin, xmax = xlim or (_xlim(stats, log=log) if stats else (1, 10))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax - 0.4, -0.7)
    ax.set_xlabel(xlabel, color=th["ink2"], fontsize=9)
    ticks, labels = [], []
    for kind, obj, y in items:
        if kind == "header":
            if show_headers:
                ax.text(0, y, obj, transform=ax.get_yaxis_transform(), ha="left", va="center",
                        color=th["ink"], fontsize=10, fontweight="bold")
            continue
        ticks.append(y)
        labels.append(obj["platform"])
        ax.axhline(y, color=th["grid"], linewidth=0.7, zorder=0)
        s = stats.get(obj["case"])
        if s is None:
            ax.annotate("no successful runs", (xmin, y), xytext=(8, 0), textcoords="offset points",
                        va="center", color=th["ink2"], fontsize=8, style="italic")
            continue
        c = colors[obj["platform"]]
        if s["lo"] is not None:
            ax.plot([s["lo"], s["hi"]], [y, y], color=c, linewidth=1.0, solid_capstyle="round", zorder=2)
        if s["cold"] is not None:
            ax.plot([s["cold"]], [y], marker="D", markersize=4.0, markerfacecolor=th["ink2"],
                    markeredgecolor=th["surface"], markeredgewidth=1.0, linestyle="none", zorder=3)
        ax.plot([s["center"]], [y], marker="o", markersize=5.5, markerfacecolor=c,
                markeredgecolor=th["surface"], markeredgewidth=1.0, linestyle="none", zorder=4)
        # Label the median, never the cold run: put it on the side of the dot away from the cold diamond.
        if s["cold"] is not None and s["cold"] > s["center"]:
            anchor, off, ha = min(v for v in (s["center"], s["lo"]) if v), -7, "right"
        else:
            anchor, off, ha = max(v for v in (s["center"], s["hi"], s["cold"]) if v), 7, "left"
        ax.annotate(_fmt(s["center"]), (anchor, y), xytext=(off, 0), textcoords="offset points",
                    va="center", ha=ha, color=th["ink"], fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels if show_names else [])


def _legend(fig, colors, all_stats, th, y_platforms, y_keys):
    """Row 1: platform colours. Row 2: what the dot, line and diamond mean."""
    kw = dict(loc="upper left", frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.6,
              labelcolor=th["ink2"])
    plat = [Line2D([], [], marker="o", markersize=5.5, markerfacecolor=c, markeredgecolor=th["surface"],
                   markeredgewidth=1.0, linestyle="none", label=p) for p, c in colors.items()]
    fig.legend(handles=plat, bbox_to_anchor=(0.01, y_platforms), ncol=len(plat), **kw)
    keys = [Line2D([], [], marker="o", markersize=5.5, markerfacecolor=th["ink2"], markeredgecolor=th["surface"],
                   markeredgewidth=1.0, linestyle="none", label="median of warm repeats")]
    if any(s["lo"] is not None for st in all_stats for s in st.values()):
        keys.append(Line2D([], [], color=th["ink2"], linewidth=1.0, label="min-max of warm repeats"))
    if any(s["cold"] is not None for st in all_stats for s in st.values()):
        keys.append(Line2D([], [], marker="D", markersize=4.0, markerfacecolor=th["ink2"],
                           markeredgecolor=th["surface"], linestyle="none", label="first (cold) run"))
    fig.legend(handles=keys, bbox_to_anchor=(0.01, y_keys), ncol=len(keys), **kw)


def _figure(title, subtitle, rows, panels, colors, th, path, *, xlabel, share_x=False, log=True):
    """``panels``: list of (panel title or None, stats dict). Shares the row layout across panels, and the
    x range too when ``share_x`` (so panels of the same quantity are directly comparable)."""
    items, ymax = _layout(rows)
    n = len(panels)
    head = 1.6 + (0.3 if any(t for t, _ in panels) else 0.0)  # title, subtitle, two legend rows, panel titles
    height = head + 0.75 + 0.27 * ymax
    fig = plt.figure(figsize=(max(7.5, 3.6 * n + 1.8), height), dpi=DPI, facecolor=th["surface"])
    top = 1 - head / height
    left_w = 1.35 / fig.get_figwidth()
    axes = fig.subplots(1, n, sharey=True, squeeze=False,
                        gridspec_kw=dict(left=left_w, right=0.985, bottom=0.65 / height, top=top,
                                         wspace=0.08))[0]
    xlim = _xlim(*[st for _, st in panels if st], log=log) if share_x and any(st for _, st in panels) else None
    for i, (ax, (ptitle, stats)) in enumerate(zip(axes, panels)):
        _panel(ax, items, ymax, stats, colors, th, xlabel=xlabel, show_names=i == 0, show_headers=i == 0,
               xlim=xlim, log=log)
        if ptitle:
            ax.set_title(ptitle, loc="left", color=th["ink"], fontsize=10, fontweight="bold", pad=6)
    fig.text(0.01, 1 - 0.28 / height, title, color=th["ink"], fontsize=13, fontweight="bold", va="center")
    fig.text(0.01, 1 - 0.58 / height, subtitle, color=th["ink2"], fontsize=9, va="center")
    _legend(fig, colors, [p[1] for p in panels], th, 1 - 0.82 / height, 1 - 1.1 / height)
    fig.savefig(path, dpi=DPI, facecolor=th["surface"])
    plt.close(fig)
    return Path(path)


def _runs(df: pd.DataFrame) -> list[str]:
    """Run labels ordered dask-threads first, then by concurrency (the highest-N threads run is last of those)."""
    r = df[["run", "concurrency", "dask_scheduler"]].drop_duplicates()
    r = r.assign(_off=r["dask_scheduler"].ne("threads"), _n=pd.to_numeric(r["concurrency"], errors="coerce").fillna(0),
                 _cold=r["run"].str.endswith("cold cache"))
    return list(r.sort_values(["_off", "_n", "_cold"], ascending=[True, True, False])["run"])  # warm run last


def make_plots(df: pd.DataFrame, outdir: str | Path, theme: str = "light", log: bool = True) -> list[Path]:
    """Write startup.png, throughput.png and read_times.png to ``outdir`` (those with data). Returns the paths.

    Runs at different concurrency are never pooled. Startup and read times use the headline run (the highest
    concurrency on dask threads); throughput gets one panel per run on a shared axis. ``log=False`` draws linear
    axes starting at zero.
    """
    th = THEMES[theme]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = with_run_label(df)
    runs = _runs(df)
    threaded = [r for r in runs if not df.loc[df["run"] == r, "dask_scheduler"].iloc[0] != "threads"]
    main = df[df["run"] == (threaded or runs)[-1]]
    colors = _platform_colors(df, th)
    scale = "log scale" if log else "linear scale"
    written: list[Path] = []

    # 1. Startup: time to open the store and parse metadata.
    sel = main[main["workload"] == "open_only"]
    sel = sel if len(sel) else main
    rows = _rows(sel)
    st = _stats(sel, sel["open_s"])
    if st:
        written.append(_figure(
            "Startup time", "Time to open the store and parse its metadata (seconds, " + scale + "). Lower is faster.",
            rows, [(None, st)], colors, th, out / "startup.png", xlabel="open time (s)", log=log))

    # 2. Sustained throughput: bulk_read delivers every byte it reads, so it is comparable across formats.
    bulk = df[df["workload"] == "bulk_read"]
    if len(bulk):
        mbps = bulk["nbytes"] / 1e6 / bulk["read_s"]
        panels = []
        for r in runs:
            m = bulk["run"] == r
            st = _stats(bulk[m], mbps[m])
            if st:
                panels.append((r if len(runs) > 1 else None, st))
        if panels:
            written.append(_figure(
                "Sustained read throughput",
                "Decompressed data delivered by a full-grid, multi-day read (MB/s, " + scale + "). Higher is faster."
                + (" N = concurrency cap per layer." if len(panels) > 1 else ""),
                _rows(bulk), panels, colors, th, out / "throughput.png", xlabel="throughput (MB/s)",
                share_x=True, log=log))
    else:
        print("[plots] no bulk_read runs in these CSVs; throughput chart skipped")

    # 3. Read time per workload (latency of a specific access pattern).
    panels = []
    for w in READ_WORKLOADS:
        sel = main[main["workload"] == w]
        if len(sel):
            st = _stats(sel, sel["read_s"])
            if st:
                panels.append((w.replace("_", " "), st))
    if panels:
        written.append(_figure(
            "Read time by access pattern", "Time to read after opening (seconds, " + scale + "). Lower is faster.",
            _rows(main), panels, colors, th, out / "read_times.png", xlabel="read time (s)", log=log))
    return written
