"""Load benchmark configuration (config/*.yaml) into simple dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

FORMATS = ("zarr", "netcdf", "kerchunk", "icechunk", "icechunk-virtual")


@dataclass
class Subset:
    time: tuple[str, str]
    global_field_time: str
    point: dict[str, float]  # {"latitude": .., "longitude": ..}
    box: dict[str, list[float]]  # {"latitude": [a, b], "longitude": [a, b]}
    bulk_time: tuple[str, str] | None = None  # bulk_read window; None -> first 168 timesteps


@dataclass
class Case:
    name: str
    format: str
    platform: str
    variable: str
    enabled: bool = True
    timeout_s: float | None = None  # per-run timeout for this case (overrides run.timeout_s)
    # zarr/icechunk: single store/repo url or path. netcdf: list of files/urls. kerchunk: refs_dir.
    url: str | None = None
    urls: list[str] = field(default_factory=list)
    refs_dir: str | None = None  # kerchunk: directory holding one refs JSON per netCDF file
    netcdf_case: str | None = None  # kerchunk: which netcdf case the refs point at
    virtual_from: str | None = None  # icechunk-virtual: the kerchunk case whose refs (and netCDF files) the repo points at
    engine: str | None = None  # override the default engine for the format
    chunks: Any = "default"  # per-case override of dask.chunks (e.g. bigger requests for OPeNDAP)
    storage_options: dict[str, Any] = field(default_factory=dict)
    refs_storage_options: dict[str, Any] = field(default_factory=dict)
    open_options: dict[str, Any] = field(default_factory=dict)  # fsspec .open() kwargs
    notes: str = ""


@dataclass
class Config:
    path: Path
    subset: Subset
    cases: dict[str, Case]
    dask: dict[str, Any] = field(default_factory=dict)
    run: dict[str, Any] = field(default_factory=dict)
    prep: dict[str, Any] = field(default_factory=dict)

    def parallelism(self, concurrency: int | None = None, scheduler: str | None = None) -> tuple[int | None, str]:
        """Effective ``(concurrency, dask scheduler)``: an explicit value, else ``run.concurrency``, else
        ``dask.num_workers`` (older configs). ``None`` means no cap is applied."""
        n = concurrency or self.run.get("concurrency") or self.dask.get("num_workers")
        return (int(n) if n else None), (scheduler or self.dask.get("scheduler", "threads"))

    def case(self, name: str) -> Case:
        try:
            return self.cases[name]
        except KeyError:
            raise KeyError(f"unknown case {name!r}; known: {sorted(self.cases)}") from None


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())

    s = raw["subset"]
    subset = Subset(
        time=(str(s["time"][0]), str(s["time"][1])),
        global_field_time=str(s["global_field_time"]),
        point={k: float(v) for k, v in s["point"].items()},
        box={k: [float(x) for x in v] for k, v in s["box"].items()},
        bulk_time=(str(s["bulk_time"][0]), str(s["bulk_time"][1])) if s.get("bulk_time") else None,
    )

    cases: dict[str, Case] = {}
    for c in raw.get("cases", []):
        case = Case(**c)
        if case.format not in FORMATS:
            raise ValueError(f"case {case.name}: format must be one of {FORMATS}")
        if case.name in cases:
            raise ValueError(f"duplicate case name {case.name}")
        cases[case.name] = case

    for case in cases.values():
        if case.format in ("zarr", "icechunk", "icechunk-virtual") and not case.url:
            raise ValueError(f"{case.format} case {case.name} needs `url`")
        if case.format == "icechunk-virtual":
            vf = cases.get(case.virtual_from or "")
            if vf is None or vf.format != "kerchunk":
                raise ValueError(f"icechunk-virtual case {case.name} needs `virtual_from` naming a kerchunk case")
        if case.format == "netcdf" and not case.urls:
            raise ValueError(f"netcdf case {case.name} needs `urls`")
        if case.format == "kerchunk":
            if not case.refs_dir or not case.netcdf_case:
                raise ValueError(f"kerchunk case {case.name} needs `refs_dir` and `netcdf_case`")
            if case.netcdf_case not in cases:
                raise ValueError(f"kerchunk case {case.name}: unknown netcdf_case {case.netcdf_case}")

    return Config(
        path=path,
        subset=subset,
        cases=cases,
        dask=raw.get("dask", {}) or {},
        run=raw.get("run", {}) or {},
        prep=raw.get("prep", {}) or {},
    )
