"""Generate one kerchunk reference JSON per netCDF file for each kerchunk case.

The files are not merged into one store: kerchunk needs identical chunk shapes to combine files, and the
d633000 monthly files differ. The benchmark opens each refs file and joins them in xarray (untimed).

    python scripts/prep_kerchunk.py -c config/sites.yaml
"""
from _common import load_config, parser

from era5bench.openers import kerchunk_ref_pairs
from era5bench.prep import _exists, build_single_refs, write_refs


def main():
    a = parser(__doc__).parse_args()
    cfg = load_config(a.config)
    for name in cfg.prep["kerchunk_cases"]:
        if a.only and name not in a.only:
            continue
        case = cfg.case(name)
        nc_options = cfg.case(case.netcdf_case).storage_options or {}
        wo = (cfg.prep.get("write_options") or {}).get(case.platform, case.refs_storage_options)
        for nc_url, ref_url in kerchunk_ref_pairs(case, cfg):
            if _exists(ref_url, wo) and not a.overwrite:
                print(f"[skip] {ref_url} exists (use --overwrite)")
                continue
            write_refs(build_single_refs(nc_url, nc_options), ref_url, wo)


if __name__ == "__main__":
    main()
