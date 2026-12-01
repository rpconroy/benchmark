"""Stage the d633000 netCDF files with the chunking in prep.netcdf_chunks (default: ARCO's 1x721x1440) and, when
prep.netcdf_blosc is set, compressed with the HDF5 Blosc filter (like the ARCO zarr; needs hdf5plugin).

The first target (a local one, Lustre) is rechunked from the source (the original GDEX files on Campaign).
Later targets (Campaign scratch, Boreas) are copied or uploaded from that rechunked first target.

    python scripts/prep_copy_netcdf.py -c config/sites.yaml
    python scripts/prep_copy_netcdf.py -c config/sites.yaml --only netcdf-boreas
    python scripts/prep_copy_netcdf.py -c config/sites.yaml --replace-stale   # replace files that have the wrong chunking/compression
    python scripts/prep_copy_netcdf.py -c config/sites.yaml --overwrite        # redo everything
"""
from _common import load_config, parser, write_options

from era5bench.prep import copy_netcdf, rechunk_netcdf_case


def main():
    p = parser(__doc__)
    p.add_argument("--replace-stale", action="store_true",
                   help="replace existing rechunk targets whose chunking or compression is wrong; files that are already right are kept")
    a = p.parse_args()
    cfg = load_config(a.config)
    src = cfg.case(cfg.prep["netcdf_source"])
    chunks = tuple(cfg.prep["netcdf_chunks"])  # (time, latitude, longitude)
    blosc = cfg.prep.get("netcdf_blosc")  # None keeps the source's zlib
    targets = [cfg.case(n) for n in cfg.prep["netcdf_targets"]]
    first = targets[0]
    for i, dst in enumerate(targets):
        if a.only and dst.name not in a.only:
            continue
        if i == 0:
            rechunk_netcdf_case(src, dst, chunks, overwrite=a.overwrite, replace_stale=a.replace_stale, blosc=blosc)
        else:
            copy_netcdf(first, dst, write_options=write_options(cfg, dst), overwrite=a.overwrite)


if __name__ == "__main__":
    main()
