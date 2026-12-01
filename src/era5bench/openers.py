"""Open each (format, platform) case as an xarray Dataset with an explicit engine.

Every opener returns a dataset normalised to a single variable ``t2m`` with
dims ``(time, latitude, longitude)``, restricted to the configured time range.
"""

from __future__ import annotations

import os
import posixpath
import warnings
from typing import Any

import fsspec
import xarray as xr

from .config import Case, Config

VAR = "t2m"

DEFAULT_ENGINES = {"zarr": "zarr", "netcdf": "h5netcdf", "kerchunk": "zarr", "icechunk": "zarr", "icechunk-virtual": "zarr"}


def protocol_of(url: str) -> str:
    """Return the fsspec protocol for a url/path ('file' for plain paths)."""
    return fsspec.utils.get_protocol(url)


def _is_opendap(url: str) -> bool:
    return protocol_of(url) in ("http", "https") and "/dodsC/" in url


def _chunks(cfg: Config, case: Case) -> Any:
    # None -> no dask for single stores (zarr/kerchunk use zarr's own concurrent fetching);
    #         open_mfdataset (netCDF) always uses dask with the files' on-disk chunks.
    # {}   -> dask with on-disk chunks. Global `dask.chunks`, per-case `chunks` overrides it.
    if case.chunks != "default":
        return case.chunks
    return cfg.dask.get("chunks", None)


def open_zarr_case(case: Case, cfg: Config) -> xr.Dataset:
    so = case.storage_options or None
    return xr.open_dataset(
        case.url,
        engine=case.engine or "zarr",
        chunks=_chunks(cfg, case),
        storage_options=so,
        # TODO: some zarr stores lack consolidated metadata; make configurable if needed.
        consolidated=None,
    )


def _register_hdf5_plugins() -> None:
    """Importing hdf5plugin registers the Blosc HDF5 filter with h5py, which h5netcdf reads through."""
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        warnings.warn("hdf5plugin is not installed: blosc-compressed netCDF files cannot be read", stacklevel=3)


def open_netcdf_case(case: Case, cfg: Config) -> xr.Dataset:
    urls = case.urls
    first = urls[0]
    chunks = _chunks(cfg, case)
    kw: dict[str, Any] = dict(combine="by_coords", parallel=False, chunks=chunks)

    if _is_opendap(first):
        # OPeNDAP: pass the URLs straight to netCDF4-C.
        return xr.open_mfdataset(urls, engine=case.engine or "netcdf4", **kw)

    _register_hdf5_plugins()
    proto = protocol_of(first)
    if proto == "file":
        return xr.open_mfdataset(urls, engine=case.engine or "h5netcdf", **kw)

    # Remote object storage (s3, gs, https byte-range): open fsspec file objects
    # and let h5netcdf read through them.
    fs = fsspec.filesystem(proto, **(case.storage_options or {}))
    files = [fs.open(u, mode="rb", **(case.open_options or {})) for u in urls]
    return xr.open_mfdataset(files, engine=case.engine or "h5netcdf", **kw)


def kerchunk_ref_pairs(case: Case, cfg: Config) -> list[tuple[str, str]]:
    """(netCDF url, refs url) per file: ``<file name>.json`` in refs_dir.

    These are the inputs of the combined refs file (``kerchunk_combined_url``) and what the icechunk-virtual
    repos are built from. Merging them needs identical chunk shapes, which the rechunked copies have.
    """
    target = cfg.case(case.netcdf_case)
    return [(u, f"{case.refs_dir.rstrip('/')}/{posixpath.basename(u)}.json") for u in target.urls]


def kerchunk_storage_options(case: Case, cfg: Config, ref: str) -> dict[str, Any]:
    target = cfg.case(case.netcdf_case)
    remote_protocol = protocol_of(target.urls[0])
    remote_options = dict(target.storage_options or {})
    if remote_protocol != "file":
        # The reference fs is async (required by zarr>=3) and needs its remote fs to be async too. Local files
        # are wrapped automatically, but an async remote fs such as s3fs must be created that way.
        remote_options["asynchronous"] = True
    so: dict[str, Any] = {
        "fo": ref,
        "remote_protocol": remote_protocol,
        "remote_options": remote_options,
        "asynchronous": True,
    }
    if protocol_of(ref) != "file":
        so["target_protocol"] = protocol_of(ref)
        so["target_options"] = case.refs_storage_options or {}
    return so


def kerchunk_combined_url(case: Case, cfg: Config) -> str:
    """The ONE refs file that covers all of the case's netCDF files (``prep.kerchunk_refs_name`` in refs_dir)."""
    name = cfg.prep.get("kerchunk_refs_name")
    if not name:
        raise KeyError("config prep.kerchunk_refs_name is not set (file name of the combined kerchunk refs)")
    return f"{case.refs_dir.rstrip('/')}/{name}"


def open_kerchunk_case(case: Case, cfg: Config) -> xr.Dataset:
    """Open the combined refs as one store. No dask unless ``dask.chunks`` asks for it, so reads go through
    zarr's own concurrent fetching, exactly like the zarr cases."""
    return xr.open_dataset(
        "reference://",
        engine=case.engine or "zarr",
        chunks=_chunks(cfg, case),
        storage_options=kerchunk_storage_options(case, cfg, kerchunk_combined_url(case, cfg)),
        consolidated=False,
        zarr_format=2,  # kerchunk references describe a zarr v2 store
    )


def aws_profile_credentials(profile: str) -> dict[str, Any]:
    """Static S3 credential kwargs (for ``icechunk.s3_storage``) from a profile in ~/.aws/credentials."""
    import botocore.session

    creds = botocore.session.Session(profile=profile).get_credentials()
    if creds is None:
        raise RuntimeError(f"no AWS credentials found for profile {profile!r}")
    f = creds.get_frozen_credentials()
    return {"access_key_id": f.access_key, "secret_access_key": f.secret_key, "session_token": f.token}


def icechunk_storage(url: str, storage_options: dict[str, Any] | None = None, *,
                     credentials: dict[str, Any] | None = None):
    """Build an icechunk Storage for a local path or an ``s3://bucket/prefix`` URL.

    ``storage_options`` use s3fs-style names: ``anon``, ``profile`` (an AWS profile, resolved to static
    credentials) and ``endpoint_url``. Any other keys are passed through to ``icechunk.s3_storage``
    (e.g. ``region``, ``force_path_style``, ``allow_http``). ``credentials`` is an explicit dict of
    ``s3_storage`` credential kwargs and takes precedence over ``profile``.
    """
    import icechunk

    proto = protocol_of(url)
    if proto == "file":
        return icechunk.local_filesystem_storage(url)
    if proto != "s3":
        raise ValueError(f"icechunk: unsupported protocol {proto!r} for {url}")
    so = dict(storage_options or {})
    anon = so.pop("anon", False)
    profile = so.pop("profile", None)
    if credentials is None and profile and not anon:
        credentials = aws_profile_credentials(profile)
    bucket, _, prefix = url.removeprefix("s3://").partition("/")
    return icechunk.s3_storage(bucket=bucket, prefix=prefix.strip("/"), anonymous=bool(anon),
                               **(credentials or {}), **so)


def icechunk_virtual_setup(case: Case, cfg: Config):
    """``(RepositoryConfig, credentials)`` letting a virtual repo read the netCDF files its chunks point at.

    The virtual chunk locations are the directories of the netCDF files behind ``case.virtual_from``; only
    local files are supported. They are absolute ``file://`` URLs, the same paths the kerchunk refs hold.
    """
    import icechunk

    nc = cfg.case(cfg.case(case.virtual_from).netcdf_case)
    config, auth = icechunk.RepositoryConfig.default(), {}
    for d in sorted({posixpath.dirname(os.path.abspath(u)) for u in nc.urls}):
        if protocol_of(d) != "file" or any(protocol_of(u) != "file" for u in nc.urls):
            raise NotImplementedError("icechunk-virtual only supports netCDF files on a local file system")
        prefix = f"file://{d}/"
        config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(prefix, icechunk.local_filesystem_store(d)))
        auth[prefix] = None
    return config, icechunk.containers_credentials(auth)


def open_icechunk_case(case: Case, cfg: Config) -> xr.Dataset:
    """Open an Icechunk repo's ``main`` branch read-only. Repo + session setup counts as open time."""
    import icechunk

    storage = icechunk_storage(case.url, case.storage_options)
    if case.format == "icechunk-virtual":
        config, auth = icechunk_virtual_setup(case, cfg)
        repo = icechunk.Repository.open(storage, config=config, authorize_virtual_chunk_access=auth)
    else:
        repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    return xr.open_dataset(
        session.store,
        engine=case.engine or "zarr",
        chunks=_chunks(cfg, case),
        consolidated=False,  # icechunk keeps its own manifests, no .zmetadata
        zarr_format=3,
    )


OPENERS = {
    "zarr": open_zarr_case,
    "netcdf": open_netcdf_case,
    "kerchunk": open_kerchunk_case,
    "icechunk": open_icechunk_case,
    "icechunk-virtual": open_icechunk_case,
}


def normalise(ds: xr.Dataset, case: Case, cfg: Config) -> xr.Dataset:
    """Select the variable and time range, and rename the variable to ``t2m``."""
    if case.variable not in ds:
        raise KeyError(f"{case.name}: variable {case.variable!r} not in {list(ds.data_vars)[:20]}")
    ds = ds[[case.variable]].rename({case.variable: VAR})
    rename = {k: v for k, v in {"lat": "latitude", "lon": "longitude"}.items() if k in ds.dims}
    if rename:
        ds = ds.rename(rename)
    t0, t1 = cfg.subset.time
    ds = ds.sel(time=slice(t0, t1))
    return ds


def open_case(case: Case, cfg: Config) -> xr.Dataset:
    ds = OPENERS[case.format](case, cfg)
    return normalise(ds, case, cfg)


def open_case_split(case: Case, cfg: Config):
    """``(opened, finish)``: the worker times producing ``opened``, then calls ``finish(opened)`` outside the
    timed regions (``assemble_s``). Nothing needs deferring any more (kerchunk used to join per-file datasets
    here), so ``finish`` is the identity; the hook and the ``assemble_s`` column stay for older results."""
    return open_case(case, cfg), lambda ds: ds
