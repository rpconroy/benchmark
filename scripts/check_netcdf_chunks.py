"""Print the on-disk chunk shape and compression of every staged netCDF file and flag any that is not
prep.netcdf_chunks / prep.netcdf_blosc.

    python scripts/check_netcdf_chunks.py -c config/sites.yaml
    python scripts/check_netcdf_chunks.py -c config/sites.yaml --only netcdf-lustre
"""
import sys

from _common import load_config, parser

from era5bench.prep import dap_chunks, has_blosc, netcdf_chunks, netcdf_filters


def main() -> int:
    a = parser(__doc__).parse_args()
    cfg = load_config(a.config)
    want = tuple(cfg.prep["netcdf_chunks"])
    blosc = cfg.prep.get("netcdf_blosc")
    bad = 0
    tds = [c.name for c in cfg.cases.values() if c.format == "netcdf" and c.platform == "tds" and c.enabled]
    for name in [*cfg.prep["netcdf_targets"], *tds]:
        if a.only and name not in a.only:
            continue
        case = cfg.case(name)
        is_tds = name in tds
        for url in case.urls:
            try:  # the TDS is asked for the chunk shape it reports (a .das request); files are read directly
                got = dap_chunks(url, case.variable) if is_tds else netcdf_chunks(url, case.variable, case.storage_options or None)
            except Exception as e:  # missing file, no credentials, TDS down or not yet scanning the files, ...
                print(f"[????] {name:16s} {url.rsplit('/', 1)[-1]}  {type(e).__name__}: {str(e)[:80]}")
                bad += not is_tds  # an unreachable TDS is a warning, not a failure
                continue
            ok = got == want
            comp = ""
            if blosc and not is_tds:  # the TDS only reports chunking over DAP
                filt = netcdf_filters(url, case.variable, case.storage_options or None)
                good = has_blosc(filt, blosc)
                ok &= good
                comp = f"  filters={[f for f, _ in filt]} ({'blosc ok' if good else f'want blosc {blosc}'})"
            bad += not ok
            print(f"[{'ok' if ok else 'BAD'}] {name:16s} {url.rsplit('/', 1)[-1]}  chunks={got}  (want {want}){comp}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
