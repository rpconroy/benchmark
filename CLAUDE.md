# CLAUDE.md

Guidance for Claude (and humans) working in this repo.

## What this project is
This project benchmarks how fast **ERA5 2m temperature** reads with xarray, comparing **formats** and **storage platforms**. It runs on NCAR's **Casper** HPC.

| format \ platform | GCP (ARCO-ERA5) | Boreas (GDEX on-prem S3) | Campaign Store | Lustre | GDEX TDS |
|---|---|---|---|---|---|
| zarr     | original | copy of ARCO subset | copy of ARCO subset | copy of ARCO subset | – |
| netCDF   | – | upload of rechunked d633000 files | rechunked copy of d633000 files | rechunked copy of d633000 files | OPeNDAP (serves the Campaign copy) |
| kerchunk | – | refs → Boreas netCDF | refs → campaign netCDF | refs → Lustre netCDF | – |
| icechunk | – | disabled (Boreas 304 / Content-Length issue) | repo built from Lustre zarr copy | same | – |
| icechunk-virtual | – | – | repo of references into the netCDF files (via the kerchunk refs, VirtualiZarr) | same | – |

Default test subset: `2m temperature`, **2020-01-01 → 2020-02-29**, hourly, 0.25°. Keep it at **two months or less** unless the user says otherwise.

## ALWAYS ASK, NEVER GUESS
**Ask the user before assuming any of the following.** Do not invent a value that only looks plausible:
- URLs: TDS/OPeNDAP paths, S3 endpoints, bucket names, prefixes, GCS store names.
- Filesystem paths on GLADE, Campaign or Lustre.
- Credentials and how they are supplied. Never write keys into the repo.
- Dataset IDs, file naming patterns, variable names, chunking choices.
- Whether a copy or upload is allowed to overwrite existing data.
- PBS project codes, queues, wall times.

Unverified values live in `config/sites.yaml` and are marked `# TODO(verify)`. Ask about them; don't silently "fix" them. If a task is ambiguous (scope, which cases to run, how to interpret results), ask a short clarifying question before writing a lot of code.

## Known facts (confirmed by the user)
- GCP source: Google ARCO-ERA5, `gs://gcp-public-data-arco-era5`, read anonymously.
- Boreas endpoint: `https://boreas.hpc.ucar.edu`, bucket `gdex-data2`. Reads are anonymous: the rest of the bucket is public, and the user added a bucket policy making `era5bench/` publicly readable too, so the benchmark Boreas cases use `anon: true` (unsigned). Writes still need credentials (`prep.write_options.boreas`, the `default` AWS profile in `~/.aws/credentials`).
- The zarr copies on Boreas, Campaign and Lustre are copies of the **ARCO subset**, so chunking stays identical to GCP.
- d633000 netCDF on campaign: `/glade/campaign/collections/gdex/data/d633000/`.
- Writable campaign scratch, where this repo is cloned: `/glade/campaign/collections/gdex/data/exchange/benchmark_test`.
- Lustre work dir: `/lustre/desc1/gdex/work/rpconroy/benchmark`.
- TDS is benchmarked over **OPeNDAP** only.
- GDEX publishes kerchunk refs for d633000, but not for 2m temperature, so we generate our own refs for the 2t files (`scripts/prep_kerchunk.py`).
- Icechunk repos (zarr v3, ARCO chunking) live at `.../icechunk/era5_2t_202001-202002` on Lustre and Campaign. Boreas (`s3://gdex-data2/era5bench/icechunk/...`) is disabled: Icechunk's conditional GET of `repo` gets a 304 with a Content-Length that the Rust S3 client rejects. The ARCO store named `...zarr-v3` is actually zarr format 2.
- netCDF copies (Lustre, Campaign scratch `.../data/netcdf`, Boreas `era5bench/netcdf_rechunked/`) are rechunked from the d633000 originals (kept as the disabled case `netcdf-source`) to 1×721×1440 to match the ARCO zarr; the published files are 27×139×277 (Jan) and 26×141×282 (Feb). kerchunk refs live in `kerchunk_rechunked/` dirs and must be regenerated whenever the netCDF files change: one refs file per netCDF file (the input, also used by icechunk-virtual) plus ONE combined file, `prep.kerchunk_refs_name` (`era5_2t_202001-202002.json`, confirmed by the user), which is what the kerchunk cases open.
- The rechunked netCDF copies are also recompressed from zlib to the HDF5 **Blosc** filter (lz4, clevel 5, byte shuffle, `prep.netcdf_blosc`) so the codec matches the zarr; this needs `hdf5plugin` to write and read them. THREDDS is not expected to decode that filter, so `netcdf-tds` is disabled (confirmed with the user).
- The TDS serves anything under the exchange dir: `https://tds.gdex.ucar.edu/thredds/dodsC/files/exchange/benchmark_test/data/<subdir>/<file>` is `/glade/campaign/collections/gdex/data/exchange/benchmark_test/data/<subdir>/<file>`, so `netcdf-tds` reads the rechunked Campaign copies.
- Flash storage: `/glade/campaign/flash_test/gdex/` (platform `flash`, user-provided). Every format is staged under `.../flash_test/gdex/era5bench/<format>/` (subdirectory names chosen to mirror the other platforms, not user-confirmed).
- Workloads: open/metadata, single-time global field, point time series, regional mean, and `bulk_read` (one week, full grid) for sustained throughput.

## Coding conventions
- Python ≥ 3.11 and **xarray**. Open data with `xr.open_dataset` (or `xr.open_mfdataset` for multi-file netCDF) and **always pass an explicit `engine=`**:
  - zarr → `engine="zarr"`
  - local or S3 netCDF → `engine="h5netcdf"`
  - OPeNDAP → `engine="netcdf4"`
  - kerchunk → `engine="zarr"` on `reference://` with `storage_options={"fo": ...}`, the single combined refs file (merged from per-file refs, which needs the identical chunk shapes of the rechunked copies); no dask, so it reads like zarr
  - icechunk → `engine="zarr"` on the read-only session store of `icechunk.Repository.open(...)` (zarr v3, `consolidated=False`); icechunk-virtual is the same but the repo is opened with virtual chunk containers authorised for the netCDF directories
- All site-specific values come from `config/*.yaml`. Never hard-code paths or URLs in `src/`.
- Every case must normalise to the variable name `t2m` with dims `(time, latitude, longitude)`, so all cases run the same workload code.
- Each timed run happens in a **fresh subprocess** (`era5bench.worker`). This keeps fsspec, xarray and HDF5 caches from leaking between repeats.
- Data prep (copies, uploads, ref generation) lives in `scripts/` and never runs as a side effect of benchmarking.
- Don't commit data, results or credentials. `data/` and `results/` are git-ignored.

## Layout
```
config/sites.yaml      Casper cases (paths/URLs, TODO markers)
config/local.yaml      Laptop smoke-test cases (local fixture + GCP)
src/era5bench/         config, openers, workloads, worker, runner, results
scripts/               prep_* data staging, make_local_fixture.py, run_casper.pbs, run_local.sh
tests/                 pytest on a tiny synthetic fixture (no network)
```

## Common commands
```bash
conda env create -f environment.yml && conda activate era5bench
pip install -e .
pytest -q
python scripts/make_local_fixture.py               # laptop: small ARCO slice -> data/local/
python -m era5bench.runner -c config/local.yaml --repeats 1
python -m era5bench.runner -c config/sites.yaml --cases zarr-lustre --workloads point_series
python -m era5bench.results results/<file>.csv     # summary table
```
