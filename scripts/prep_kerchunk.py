"""Generate the kerchunk references for each kerchunk case: one refs JSON per netCDF file, then ONE combined
refs file (``prep.kerchunk_refs_name``) that covers all of them, which is what the benchmark opens.

The combined file needs every netCDF file to have the same chunk shape, so run prep_copy_netcdf.py first (the
rechunked copies do; the original monthly files do not). The per-file refs stay: the combined file is built
from them, and the icechunk-virtual repos are built from them.

    python scripts/prep_kerchunk.py -c config/sites.yaml
    python scripts/prep_kerchunk.py -c config/sites.yaml --overwrite    # regenerate everything
"""
import json

import fsspec
from _common import load_config, parser

from era5bench.openers import kerchunk_combined_url, kerchunk_ref_pairs
from era5bench.prep import _exists, build_combined_refs, build_single_refs, write_refs


def main():
    a = parser(__doc__).parse_args()
    cfg = load_config(a.config)
    for name in cfg.prep["kerchunk_cases"]:
        if a.only and name not in a.only:
            continue
        case = cfg.case(name)
        target = cfg.case(case.netcdf_case)
        nc_options = target.storage_options or {}
        wo = (cfg.prep.get("write_options") or {}).get(case.platform, case.refs_storage_options)
        wrote = False
        for nc_url, ref_url in kerchunk_ref_pairs(case, cfg):
            if _exists(ref_url, wo) and not a.overwrite:
                print(f"[skip] {ref_url} exists (use --overwrite)")
                continue
            write_refs(build_single_refs(nc_url, nc_options), ref_url, wo)
            wrote = True
        combined = kerchunk_combined_url(case, cfg)
        if _exists(combined, wo) and not (a.overwrite or wrote):
            print(f"[skip] {combined} exists (use --overwrite)")
            continue
        refs = []
        for _, ref_url in kerchunk_ref_pairs(case, cfg):  # a changed file means changed refs: always rebuild then
            with fsspec.open(ref_url, "r", **(wo or {})) as f:
                refs.append(json.load(f))
        remote_protocol = fsspec.utils.get_protocol(target.urls[0])
        write_refs(build_combined_refs(refs, case.variable, remote_protocol=remote_protocol,
                                       remote_options=nc_options), combined, wo, tag="combined")


if __name__ == "__main__":
    main()
