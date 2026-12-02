# benchmark

This repo benchmarks ERA5 read performance across formats (zarr, kerchunk, Icechunk, netCDF) and storage platforms (GCP, Boreas S3, Campaign Store, Lustre, GDEX TDS) on NCAR Casper. All reads go through xarray with an explicit `engine=`.

The test subset is **ERA5 2 m temperature, 2020-01-01 → 2020-02-29** (1440 hourly steps, 0.25°, ~6 GB). Project rules and the list of open questions are in [CLAUDE.md](CLAUDE.md).

## Matrix
| | GCP | Boreas | Campaign | Lustre | TDS | Flash |
|---|---|---|---|---|---|---|
| **zarr** (ARCO chunks 1×721×1440, blosc-lz4) | ARCO original | copy | copy | copy | – | copy |
| **netCDF** (d633000, **rechunked to 1×721×1440** and **blosc-lz4** like the zarr) | – | upload | copy | copy | disabled (THREDDS can't read blosc) | copy |
| **kerchunk** (one combined refs file for all netCDF files) | – | ✓ | ✓ | ✓ | – | ✓ |
| **icechunk** (zarr v3 data model, ARCO chunks, blosc-lz4) | – | disabled (see below) | ✓ | ✓ | – | ✓ |
| **icechunk-virtual** (chunks reference the netCDF files, built from the kerchunk refs) | – | – | ✓ | ✓ | – | ✓ |

`flash` is Campaign flash storage, `/glade/campaign/flash_test/gdex/era5bench/<format>/...`: a full copy of every format, staged by the same prep steps (it is just one more target in each `prep.*_targets` list).

Workloads:
- `open_only`: open the store and parse metadata.
- `global_field`: one timestep over the full grid.
- `point_series`: Boulder, all timesteps.
- `regional_mean`: CONUS box, all timesteps, reduced to a mean.
- `bulk_read`: sustained throughput. Every point of one week (`subset.bulk_time`), full grid, read in bounded-memory blocks. Reports MB/s of decompressed data, so it is comparable across formats (the other workloads return small results, so their `nbytes` is not storage throughput).

The published d633000 files are chunked 27×139×277 (January) and 26×141×282 (February), unlike ARCO's 1×721×1440, so the staged netCDF copies are rechunked to ARCO's shape (`prep.netcdf_chunks`) to compare like with like. They are also recompressed from zlib to the HDF5 Blosc filter with the zarr's settings (`prep.netcdf_blosc`: lz4, clevel 5, byte shuffle; `hdf5plugin` is needed to write and read them, and kerchunk turns the filter into a numcodecs `blosc` entry), so the codec matches the zarr. Remove `prep.netcdf_blosc` to keep zlib. The TDS serves the rechunked Campaign scratch copy (`files/exchange/benchmark_test/data/netcdf`) but is not expected to decode the Blosc filter, so `netcdf-tds` is disabled (see its case for how to bring it back with zlib). The original files remain as the disabled case `netcdf-source`.

## Setup (Casper)
```bash
cd /glade/campaign/collections/gdex/data/exchange/benchmark_test
git clone git@github.com:rpconroy/benchmark.git && cd benchmark
module load conda
conda env create -f environment.yml && conda activate era5bench
pip install -e .
```
Check any remaining `TODO(verify)` entries in `config/sites.yaml` and the walltime in `scripts/run_casper.pbs`.

## Stage data (one time, from a Casper login or compute node)
```bash
python scripts/prep_all.py             # everything below, in order, then a smoke test; safe to re-run
python scripts/prep_all.py --dry-run   # show what it would do
```
`prep_all.py` runs these steps, which you can also run one at a time (each takes `--only <case>` and `--overwrite`):
```bash
python scripts/prep_copy_zarr.py       # ARCO subset: GCS -> Lustre, then Lustre -> Campaign, Boreas
python scripts/prep_copy_icechunk.py   # Icechunk repos (zarr v3) built from the Lustre zarr copy -> Lustre, Campaign
python scripts/prep_copy_netcdf.py     # d633000 rechunked to 1x721x1440 -> Lustre; then copied to Campaign, Boreas
python scripts/prep_kerchunk.py        # per-file refs, then ONE combined refs JSON (prep.kerchunk_refs_name), for Campaign / Lustre / Boreas
python scripts/prep_virtual_icechunk.py  # virtual Icechunk repos (references into the netCDF files) from those refs -> Lustre, Campaign
python scripts/check_netcdf_chunks.py  # every staged netCDF file has the target chunking and blosc settings (and the TDS reports the chunking)
```
Everything is skipped if it is already staged. `prep_all.py` also replaces netCDF files that have the wrong chunking (for example the original files that used to sit on Lustre) and, if it changed any, regenerates the kerchunk refs, because refs for old files would point at the wrong bytes. Its last step reads one timestep from every case and checks they all return the same value. `--skip zarr icechunk` leaves steps out; `--overwrite` redoes everything.

Icechunk on Boreas is disabled (`enabled: false`): the repo can be written, but Icechunk's conditional read of its `repo` object fails against Boreas's 304 responses. `icechunk-virtual` repos hold no data: VirtualiZarr reads the kerchunk refs and Icechunk stores references to byte ranges in the rechunked netCDF files, so they are rebuilt whenever the netCDF files or refs change (`prep_all.py` does this) and need `virtualizarr` (installed by `environment.yml`). They work only on local files, so there is no Boreas case. Order matters if you run the steps yourself: the Icechunk step reads the Lustre zarr copy, kerchunk reads the netCDF copies, and the virtual step reads the kerchunk refs. Boreas writes use `prep.write_options.boreas` (an AWS profile, or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`).

## Run
```bash
python -m era5bench.runner -c config/sites.yaml --dry-run           # show the matrix
qsub scripts/run_casper.pbs                                         # full run (5 repeats)
# If `conda activate era5bench` can't find the env by name, pass its path:
#   qsub -v ERA5BENCH_ENV=/glade/work/<you>/conda-envs/era5bench scripts/run_casper.pbs
qsub -v ARGS="--cases zarr-lustre kerchunk-lustre --repeats 2" scripts/run_casper.pbs
python -m era5bench.results results/sites_*.csv [--warm-only] [--metric read_s]
python -m era5bench.results results/sites_*.csv --plot [DIR] [--theme dark] [--linear]   # PNG charts (default results/plots)
```
`--plot` writes `startup.png` (open time), `throughput.png` (`bulk_read` MB/s) and `read_times.png` (per access pattern): dot = median of warm repeats, line = min-max, diamond = first (cold) run, log axis (`--linear` for a linear axis from zero), colour = platform.
Each measurement has a timeout: `run.timeout_s` (1800 s), a per-case `timeout_s` where set (`netcdf-tds`: 900 s), or `--timeout` on the command line, which overrides both. A case/workload that times out is recorded once and not repeated. Each measurement runs in a fresh Python process and records `open_s`, `read_s` and `total_s`, plus a `check` value. kerchunk opens ONE combined refs file (`prep.kerchunk_refs_name`, in each case's `refs_dir`) that covers both netCDF files, so it opens like the zarr cases: a single store, no dask, zarr's own concurrent fetching. The combined file is merged along time from the per-file refs, which is possible because the rechunked files share one chunk shape (the original monthly files did not); it keeps only the benchmark variable and its coordinates, with the time coordinate stored inline. The per-file refs stay on disk as its input and for the icechunk-virtual repos. `assemble_s` is now always about 0 (kept so older results still load); `total_s = open_s + read_s`. The summary checks that every case reads identical numbers. Repeats are interleaved across cases, and repeat 0 is marked `cold`.

**Concurrency.** `run.concurrency` (8, equal to the PBS `ncpus`) caps every layer that can read in parallel, so each case gets the same budget: dask `num_workers` (multi-file netCDF), zarr `async.concurrency` and `threading.max_workers` (zarr, kerchunk, icechunk, icechunk-virtual) and icechunk's Tokio threads (`TOKIO_WORKER_THREADS`). h5netcdf and netcdf4-C have no such setting: they read behind the HDF5 lock, so netCDF stays effectively single-threaded at any N. The value is recorded in the CSV (`concurrency`, `dask_scheduler`), and `era5bench.results` / `--plot` never pool runs at different values. Extra runs, each to its own CSV:
```bash
# single-thread baseline: per-core decode + I/O cost; comparing with N=8 shows how each case scales
qsub -v ARGS="--concurrency 1 --workloads bulk_read" scripts/run_casper.pbs
# netCDF without the HDF5 lock (separate processes instead of threads): a variant, not the headline
qsub -v ARGS="--scheduler processes --cases netcdf-lustre netcdf-boreas --workloads bulk_read" scripts/run_casper.pbs
```
`throughput.png` then has one panel per run on a shared axis; `startup.png` and `read_times.png` use the headline run (highest N on dask threads).

**Page cache.** Without care, repeats on Campaign and Lustre are served from the node's memory (the prep steps and earlier repeats leave the files cached), which flatters local storage. `--drop-cache` evicts every local file a case reads (`posix_fadvise(DONTNEED)`, no root needed, Linux only) before each measurement, so every repeat reads from storage. The CSV records `drop_cache` and the cached MB before and after eviction (`resident_before_mb`, `resident_after_mb`; after should be about 0, otherwise eviction did not work on that filesystem). Cold-cache runs get their own label (`N=8, cold cache`) and are never pooled with warm ones. Remote stores (GCS, Boreas, TDS) have no local cache to drop. Check a filesystem first:
```bash
python -m era5bench.cache -c config/sites.yaml --cases zarr-lustre netcdf-lustre --check-only   # MB cached now
python -m era5bench.cache -c config/sites.yaml --cases zarr-lustre netcdf-lustre                # evict, then report
qsub -v ARGS="--drop-cache" scripts/run_casper.pbs                                              # full cold-cache run
```
Eviction only affects the node it runs on, so run it on the node that does the benchmark. Run on a compute node, not the shared login node.

## Laptop smoke test
```bash
conda activate era5bench && pip install -e .
pytest -q                # offline synthetic fixture
scripts/run_local.sh     # 2-day ARCO slice -> local zarr / netCDF / kerchunk / icechunk + GCP
```
