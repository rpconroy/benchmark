"""Build an Icechunk repo (ARCO chunking, zarr v3) on every icechunk target case.

The source is an already-staged zarr copy (prep.icechunk_source, normally on Lustre), so run
prep_copy_zarr.py first. That avoids a second download from GCS.

    python scripts/prep_copy_icechunk.py -c config/sites.yaml
    python scripts/prep_copy_icechunk.py -c config/sites.yaml --only icechunk-boreas
"""
from _common import load_config, parser, write_options

from era5bench.prep import copy_icechunk


def main():
    a = parser(__doc__).parse_args()
    cfg = load_config(a.config)
    src = cfg.case(cfg.prep["icechunk_source"])
    for name in cfg.prep["icechunk_targets"]:
        if a.only and name not in a.only:
            continue
        dst = cfg.case(name)
        copy_icechunk(src, dst, cfg.subset.time, write_options=write_options(cfg, dst), overwrite=a.overwrite)


if __name__ == "__main__":
    main()
