"""Build the virtual Icechunk repos: chunks are references into the staged netCDF files, taken from the
kerchunk refs by VirtualiZarr. Run prep_kerchunk.py first. Rebuild (--overwrite) whenever the netCDF files or
their refs change; prep_all.py does that for you.

    python scripts/prep_virtual_icechunk.py -c config/sites.yaml
    python scripts/prep_virtual_icechunk.py -c config/sites.yaml --only icechunk-virtual-lustre --overwrite
"""
from _common import load_config, parser

from era5bench.prep import build_virtual_icechunk


def main():
    a = parser(__doc__).parse_args()
    cfg = load_config(a.config)
    for name in cfg.prep["virtual_icechunk_targets"]:
        if a.only and name not in a.only:
            continue
        dst = cfg.case(name)
        build_virtual_icechunk(cfg.case(dst.virtual_from), dst, cfg, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
