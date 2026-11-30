"""Build a small local fixture for laptop smoke tests (config/local.yaml).

1. Copy 2 days of ARCO 2m_temperature -> data/local/zarr (native ARCO chunking).
2. Write the same data as daily netCDF4 files shaped like d633000 (VAR_2T, 27x139x277-style chunks).
3. Generate kerchunk refs for those netCDF files.
4. Build an Icechunk repo (zarr v3) from the local zarr copy.

    python scripts/make_local_fixture.py [--overwrite]
"""
from pathlib import Path

import xarray as xr
from _common import load_config, parser

from era5bench.openers import kerchunk_ref_pairs
from era5bench.prep import build_single_refs, copy_icechunk, copy_zarr, write_refs


def main():
    p = parser(__doc__)
    p.set_defaults(config="config/local.yaml")
    a = p.parse_args()
    cfg = load_config(a.config)

    src, zdst = cfg.case("zarr-gcp"), cfg.case("zarr-local")
    copy_zarr(src, zdst, cfg.subset.time, zarr_format=cfg.prep.get("zarr_format", 2), overwrite=a.overwrite)

    nc = cfg.case("netcdf-local")
    ds = xr.open_dataset(zdst.url, engine="zarr", chunks=None)
    da = ds[zdst.variable].rename("VAR_2T")
    for i, (path, (_, day)) in enumerate(zip(nc.urls, da.groupby("time.dayofyear"))):
        path = Path(path)
        if path.exists() and not a.overwrite:
            print(f"[skip] {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        enc = {"VAR_2T": {"zlib": True, "complevel": 1, "shuffle": True,
                          # alternate the chunk shape per file, like d633000 (chunk shape depends on file length)
                          "chunksizes": (min(24, day.sizes["time"]), 139, 277) if i % 2 == 0
                          else (min(12, day.sizes["time"]), 141, 282)}}
        day.to_dataset().to_netcdf(path, engine="h5netcdf", encoding=enc)
        print(f"[nc  ] wrote {path}")

    kc = cfg.case("kerchunk-local")
    for nc_url, ref_url in kerchunk_ref_pairs(kc, cfg):
        if not Path(ref_url).exists() or a.overwrite:
            write_refs(build_single_refs(nc_url), ref_url)

    copy_icechunk(zdst, cfg.case("icechunk-local"), cfg.subset.time, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
