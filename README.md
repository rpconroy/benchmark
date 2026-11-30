# benchmark

This repo benchmarks ERA5 read performance across formats (zarr, kerchunk, Icechunk, netCDF) and storage platforms (GCP, Boreas S3, Campaign Store, Lustre, GDEX TDS) on NCAR Casper. All reads go through xarray with an explicit `engine=`.

The test subset is **ERA5 2 m temperature, 2020-01-01 → 2020-02-29** (1440 hourly steps, 0.25°, ~6 GB). Project rules and the list of open questions are in [CLAUDE.md](CLAUDE.md).

## Matrix
| | GCP | Boreas | Campaign | Lustre | TDS |
|---|---|---|---|---|---|
| **zarr** (ARCO chunks 1×721×1440, blosc-lz4) | ARCO original | copy | copy | copy | – |
| **netCDF** (d633000, zlib; chunk shape differs between the monthly files) | – | upload | original | copy | OPeNDAP |
| **kerchunk** (one refs file per netCDF file) | – | ✓ | ✓ | ✓ | – |
| **icechunk** (zarr v3 data model, ARCO chunks, blosc-lz4) | – | disabled (see below) | ✓ | ✓ | – |

Workloads:
- `open_only`: open the store and parse metadata.
- `global_field`: one timestep over the full grid.
- `point_series`: Boulder, all timesteps.
- `regional_mean`: CONUS box, all timesteps, reduced to a mean.
- `bulk_read`: sustained throughput. Every point of one week (`subset.bulk_time`), full grid, read in bounded-memory blocks. Reports MB/s of decompressed data, so it is comparable across formats (the other workloads return small results, so their `nbytes` is not storage throughput).

The zarr and netCDF files differ in chunking. A point series on ARCO's time=1 chunks reads every chunk in the time range, so per-format results reflect chunk layout as well as storage speed.

## Setup (Casper)
```bash
cd /glade/campaign/collections/gdex/data/exchange/benchmark_test
git clone git@github.com:rpconroy/benchmark.git && cd benchmark
module load conda
conda env create -f environment.yml && conda activate era5bench
pip install -e .
```
Check any remaining `TODO(verify)` entries in `config/sites.yaml` and the walltime in `scripts/run_casper.pbs`.

## Stage data (one time, run from a Casper login or compute node)
```bash
python scripts/prep_copy_zarr.py    # ARCO subset -> Lustre, then Lustre -> Campaign, Boreas
python scripts/prep_copy_icechunk.py # Icechunk repos (zarr v3) built from the Lustre zarr copy -> Lustre, Campaign
python scripts/prep_copy_netcdf.py  # d633000 files -> Lustre, Boreas
python scripts/prep_kerchunk.py     # one refs JSON per netCDF file, for Campaign / Lustre / Boreas
```
Icechunk on Boreas is disabled (`enabled: false`): the repo can be written, but Icechunk's conditional read of its `repo` object fails against Boreas's 304 responses. Order matters: the Icechunk step reads the Lustre zarr copy, and kerchunk reads the netCDF copies. Each script takes `--only <case>` and `--overwrite`. Boreas writes use `prep.write_options.boreas` (an AWS profile, or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`).

## Run
```bash
python -m era5bench.runner -c config/sites.yaml --dry-run           # show the matrix
qsub scripts/run_casper.pbs                                         # full run (5 repeats)
# If `conda activate era5bench` can't find the env by name, pass its path:
#   qsub -v ERA5BENCH_ENV=/glade/work/<you>/conda-envs/era5bench scripts/run_casper.pbs
qsub -v ARGS="--cases zarr-lustre kerchunk-lustre --repeats 2" scripts/run_casper.pbs
python -m era5bench.results results/sites_*.csv [--warm-only] [--metric read_s]
python -m era5bench.results results/sites_*.csv --plot [DIR] [--theme dark]      # PNG charts (default results/plots)
```
`--plot` writes `startup.png` (open time), `throughput.png` (`bulk_read` MB/s) and `read_times.png` (per access pattern): dot = median of warm repeats, line = min-max, diamond = first (cold) run, log axis, colour = platform.
Each measurement has a timeout: `run.timeout_s` (1800 s), a per-case `timeout_s` where set (`netcdf-tds`: 900 s), or `--timeout` on the command line, which overrides both. A case/workload that times out is recorded once and not repeated. Each measurement runs in a fresh Python process and records `open_s`, `read_s` and `total_s`, plus a `check` value. kerchunk opens one refs file per netCDF file (the monthly files have different chunk shapes, so kerchunk cannot merge them into one store) and joins the datasets in xarray. That join is timed separately as `assemble_s` and is not part of `open_s`, `read_s` or `total_s` (`total_s = open_s + read_s`). Because the join needs dask, the kerchunk cases use dask on the on-disk chunks, like the multi-file netCDF cases. The summary checks that every case reads identical numbers. Repeats are interleaved across cases, and repeat 0 is marked `cold`.

**Caveat:** we can't drop the OS page cache without root, so warm repeats on Campaign and Lustre may be partly served from node memory. Compare `cold` against warm, or spread repeats across jobs and nodes.

## Laptop smoke test
```bash
conda activate era5bench && pip install -e .
pytest -q                # offline synthetic fixture
scripts/run_local.sh     # 2-day ARCO slice -> local zarr / netCDF / kerchunk / icechunk + GCP
```
