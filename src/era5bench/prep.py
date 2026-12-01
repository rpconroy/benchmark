"""Data staging: copy zarr subsets, build Icechunk repos, copy/upload netCDF, generate kerchunk refs.

Nothing in here runs during benchmarking. The thin CLIs in ``scripts/`` call
these functions.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Any

import fsspec
import xarray as xr

from .config import Case, Config
from .openers import icechunk_storage, icechunk_virtual_setup, kerchunk_ref_pairs, protocol_of

# Encoding keys worth carrying from the source store into the copy.
_KEEP_VAR_ENC = {"chunks", "compressor", "compressors", "filters", "serializer", "dtype",
                 "_FillValue", "scale_factor", "add_offset", "units", "calendar"}
_KEEP_COORD_ENC = {"dtype", "units", "calendar", "_FillValue"}


def _exists(url: str, storage_options: dict | None) -> bool:
    fs, path = fsspec.core.url_to_fs(url, **(storage_options or {}))
    return fs.exists(path)


def _rm(url: str, storage_options: dict | None) -> None:
    fs, path = fsspec.core.url_to_fs(url, **(storage_options or {}))
    if fs.exists(path):
        fs.rm(path, recursive=True)


def subset_zarr_source(src: Case, time: tuple[str, str]) -> xr.Dataset:
    """Open the source zarr lazily with its native chunks and cut variable + time range."""
    ds = xr.open_dataset(src.url, engine="zarr", chunks={}, storage_options=src.storage_options or None)
    sub = ds[[src.variable]].sel(time=slice(*time))
    # Drop non-index coords the variable doesn't need (keeps the copy minimal).
    sub = sub.drop_vars([c for c in sub.coords if c not in sub[src.variable].dims])
    for name, var in sub.variables.items():
        keep = _KEEP_VAR_ENC if name == src.variable else _KEEP_COORD_ENC
        var.encoding = {k: v for k, v in var.encoding.items() if k in keep}
    return sub


def copy_zarr(src: Case, dst: Case, time: tuple[str, str], *, write_options: dict | None = None,
              zarr_format: int | None = 2, overwrite: bool = False) -> None:
    """Copy ``src.variable`` over ``time`` from src store to dst store, keeping chunking/compression."""
    so = write_options if write_options is not None else (dst.storage_options or None)
    if _exists(dst.url, so):
        if not overwrite:
            print(f"[skip] {dst.url} exists (use --overwrite)")
            return
        _rm(dst.url, so)
    sub = subset_zarr_source(src, time)
    if dst.variable != src.variable:
        sub = sub.rename({src.variable: dst.variable})
    enc = sub[dst.variable].encoding
    print(f"[zarr] {src.url} -> {dst.url}  shape={dict(sub.sizes)} chunks={enc.get('chunks')} "
          f"size={sub[dst.variable].nbytes / 1e9:.2f} GB")
    sub.to_zarr(dst.url, mode="w", storage_options=so, consolidated=True, zarr_format=zarr_format,
                compute=True)


def _blosc_v3(enc: dict):
    """A zarr-v3 Blosc codec matching the source array's blosc settings (ARCO: lz4, clevel 5, byte shuffle)."""
    from zarr.codecs import BloscCodec

    cname, clevel, shuffle = "lz4", 5, "shuffle"
    comps = enc.get("compressors") or ((enc["compressor"],) if enc.get("compressor") else ())
    for c in comps:
        cfg = c.get_config() if hasattr(c, "get_config") else {}
        if cfg.get("id") == "blosc":
            cname, clevel = cfg.get("cname", cname), cfg.get("clevel", clevel)
            shuffle = {0: "noshuffle", 1: "shuffle", 2: "bitshuffle"}.get(cfg.get("shuffle", 1), "shuffle")
    return BloscCodec(cname=cname, clevel=clevel, shuffle=shuffle)


def copy_icechunk(src: Case, dst: Case, time: tuple[str, str], *, write_options: dict | None = None,
                  overwrite: bool = False) -> None:
    """Write ``src.variable`` over ``time`` from a zarr source into a new Icechunk repo at ``dst.url``.

    Chunk shape is kept from the source (ARCO: 1x721x1440). Icechunk is zarr v3 only, so the blosc
    settings are re-expressed as a v3 Blosc codec rather than copied byte-for-byte.
    """
    import icechunk

    so = write_options if write_options is not None else (dst.storage_options or None)
    if _exists(dst.url, so):
        if not overwrite:
            print(f"[skip] {dst.url} exists (use --overwrite)")
            return
        _rm(dst.url, so)

    sub = subset_zarr_source(src, time)
    if dst.variable != src.variable:
        sub = sub.rename({src.variable: dst.variable})
    enc = sub[dst.variable].encoding
    sub[dst.variable].encoding = {"chunks": enc.get("chunks"), "compressors": (_blosc_v3(enc),),
                                  "dtype": enc.get("dtype")}
    print(f"[icechunk] {src.url} -> {dst.url}  shape={dict(sub.sizes)} chunks={enc.get('chunks')} "
          f"size={sub[dst.variable].nbytes / 1e9:.2f} GB")

    opts = {k: v for k, v in {**(dst.storage_options or {}), **(write_options or {})}.items() if k != "anon"}
    # A profile is resolved by icechunk_storage; with none, fall back to the AWS environment variables.
    storage = icechunk_storage(dst.url, opts, credentials=None if "profile" in opts else {"from_env": True})
    repo = icechunk.Repository.create(storage)
    session = repo.writable_session("main")
    # Plain to_zarr on the session store (threaded dask is fine; icechunk.xarray.to_icechunk is only
    # needed for distributed writers, and breaks against recent xarray).
    sub.to_zarr(session.store, mode="w", zarr_format=3, consolidated=False, compute=True)
    snapshot = session.commit(f"ERA5 {dst.variable} {time[0]}..{time[1]} from {src.url}")
    print(f"[icechunk] committed {snapshot}")


# Encoding keys carried over from the source file when rechunking (compression level, shuffle, ...).
_NC_KEEP = {"zlib", "complevel", "shuffle", "fletcher32", "chunksizes", "contiguous", "dtype",
            "compression", "compression_opts"}


BLOSC_HDF5_ID = 32001  # registered HDF5 filter id of Blosc (the hdf5plugin package provides it)
_BLOSC_SHUFFLE = {"none": "NOSHUFFLE", "byte": "SHUFFLE", "bit": "BITSHUFFLE"}


def blosc_encoding(spec: dict) -> dict:
    """xarray/h5netcdf ``encoding`` entries that write a variable with the HDF5 Blosc filter.

    ``spec`` is ``prep.netcdf_blosc`` (``cname``, ``clevel``, ``shuffle`` = none|byte|bit; the defaults are the
    ARCO zarr's lz4, clevel 5, byte shuffle). HDF5's own shuffle is turned off: Blosc shuffles internally.
    """
    import hdf5plugin

    shuffle = getattr(hdf5plugin.Blosc, _BLOSC_SHUFFLE[spec.get("shuffle", "byte")])
    b = hdf5plugin.Blosc(cname=spec.get("cname", "lz4"), clevel=int(spec.get("clevel", 5)), shuffle=shuffle)
    return {"compression": b["compression"], "compression_opts": b["compression_opts"], "shuffle": False}


def netcdf_filters(url: str, variable: str, storage_options: dict | None = None) -> tuple[tuple[int, tuple], ...]:
    """HDF5 filter pipeline of ``variable`` as ``(filter id, cd_values)``, e.g. ``(1, (5,))`` for deflate level 5.

    h5py reports plugin filters (Blosc) as ``compression == 'unknown'``, so the filter ids are read directly.
    """
    import h5py

    def read(f):
        pl = f[variable].id.get_create_plist()
        return tuple((fid, tuple(vals)) for fid, _, vals, _ in (pl.get_filter(i) for i in range(pl.get_nfilters())))

    if protocol_of(url) == "file":
        with h5py.File(url, "r") as f:
            return read(f)
    with fsspec.open(url, "rb", **(storage_options or {})) as fh, h5py.File(fh, "r") as f:
        return read(f)


def has_blosc(filters, spec: dict) -> bool:
    """True if ``filters`` (from ``netcdf_filters``) holds Blosc with the codec, level and shuffle in ``spec``.

    The first four Blosc parameters (block and type sizes) are filled in by HDF5 when it writes, so only the
    last three (level, shuffle, codec) are compared.
    """
    want = tuple(blosc_encoding(spec)["compression_opts"][4:7])
    return any(fid == BLOSC_HDF5_ID and tuple(vals[4:7]) == want for fid, vals in filters)


def netcdf_chunks(url: str, variable: str, storage_options: dict | None = None) -> tuple[int, ...] | None:
    """On-disk chunk shape of ``variable`` in a netCDF4/HDF5 file (local path or fsspec URL), or None if contiguous."""
    import h5py

    if protocol_of(url) == "file":
        with h5py.File(url, "r") as f:
            return f[variable].chunks
    with fsspec.open(url, "rb", **(storage_options or {})) as fh, h5py.File(fh, "r") as f:
        return f[variable].chunks


def parse_das_chunks(das: str, variable: str) -> tuple[int, ...] | None:
    """``_ChunkSizes`` of ``variable`` from an OPeNDAP .das document, or None if it isn't listed."""
    import re

    m = re.search(r"\b" + re.escape(variable) + r"\s*\{(.*?)\n\s*\}", das, flags=re.S)
    c = re.search(r"_ChunkSizes\s+([0-9,\s]+);", m.group(1)) if m else None
    return tuple(int(x) for x in c.group(1).replace(",", " ").split()) if c else None


def dap_chunks(url: str, variable: str, timeout: float = 60) -> tuple[int, ...] | None:
    """On-disk chunk shape of ``variable`` as the THREDDS server reports it (reads only ``<url>.das``)."""
    import urllib.request

    with urllib.request.urlopen(url + ".das", timeout=timeout) as r:
        return parse_das_chunks(r.read().decode("utf-8", "replace"), variable)


def rechunk_netcdf(src: str, dst: str, variable: str, chunks: tuple[int, ...], *, overwrite: bool = False,
                   replace_stale: bool = False, workers: int = 4, blosc: dict | None = None) -> None:
    """Write ``src`` to ``dst`` with ``variable`` chunked as ``chunks``; everything else is copied unchanged.

    Raw values and attributes are copied as stored (no CF decoding). ``variable`` keeps the source's compression
    (level and shuffle) unless ``blosc`` (``prep.netcdf_blosc``) is given, which recompresses it with the HDF5
    Blosc filter (needs ``hdf5plugin``). The file is written to ``dst + '.tmp'`` and moved into place, so a
    failed run never leaves a partial file at ``dst``. An existing ``dst`` that already has the target chunking
    (and Blosc settings, when ``blosc`` is given) is skipped; one that differs ("stale") is replaced only with
    ``replace_stale`` (stale files only) or ``overwrite`` (everything), and is otherwise an error.
    """
    import dask

    chunks = tuple(int(c) for c in chunks)
    if Path(dst).exists():
        have, filt = netcdf_chunks(dst, variable), netcdf_filters(dst, variable)
        if have == chunks and (blosc is None or has_blosc(filt, blosc)) and not overwrite:
            print(f"[skip] {dst} already has chunks {chunks}" + (" and the blosc settings" if blosc else ""))
            return
        if not (overwrite or replace_stale):
            raise RuntimeError(f"{dst} exists with chunks {have} and filters {[f for f, _ in filt]}, not chunks "
                               f"{chunks}{' with blosc ' + str(blosc) if blosc else ''}; pass --replace-stale "
                               f"(or --overwrite) to replace it")
        print(f"[stale] {dst} has chunks {have}, filters {[f for f, _ in filt]}; replacing")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = dst + ".tmp"
    print(f"[rechunk] {src} -> {dst}  chunks={chunks}" + (f"  compression=blosc{blosc}" if blosc else ""))
    try:
        # Read blocks of whole global fields so every output chunk is written once, whole (no partial-chunk
        # read-modify-write); a handful of 24-step blocks keeps memory to a few hundred MB.
        block = {d: -1 for d in ("latitude", "longitude")} | {"time": 24}
        with xr.open_dataset(src, engine="h5netcdf", decode_times=False, mask_and_scale=False,
                             chunks=block) as ds:
            enc = {}
            for name, v in ds.variables.items():
                e = {k: val for k, val in v.encoding.items() if k in _NC_KEEP}
                if name == variable:
                    e["chunksizes"], e["contiguous"] = chunks, False
                    if blosc:  # replace the source's zlib/shuffle with the Blosc filter
                        for k in ("zlib", "complevel", "shuffle", "compression", "compression_opts"):
                            e.pop(k, None)
                        e.update(blosc_encoding(blosc))
                enc[name] = e
            with dask.config.set(scheduler="threads", num_workers=workers):
                ds.to_netcdf(tmp, engine="h5netcdf", encoding=enc)
        got = netcdf_chunks(tmp, variable)
        if got != chunks:
            raise RuntimeError(f"rechunked file has chunks {got}, expected {chunks}")
        if blosc and not has_blosc(netcdf_filters(tmp, variable), blosc):
            raise RuntimeError(f"rechunked file does not carry the blosc filter {blosc}")
        os.replace(tmp, dst)
    finally:
        if Path(tmp).exists():
            Path(tmp).unlink()


def rechunk_netcdf_case(src: Case, dst: Case, chunks: tuple[int, ...], *, overwrite: bool = False,
                        replace_stale: bool = False, blosc: dict | None = None) -> None:
    """Rechunk every file of ``src`` into ``dst`` (matched by file name). ``dst`` must be on a local file system."""
    by_name = {os.path.basename(u): u for u in src.urls}
    for d in dst.urls:
        if protocol_of(d) != "file":
            raise ValueError(f"{dst.name}: rechunking writes locally; copy to {d} from a local rechunked case instead")
        name = os.path.basename(d)
        if name not in by_name:
            raise ValueError(f"{dst.name}: {name} has no matching file in {src.name}")
        rechunk_netcdf(by_name[name], d, src.variable, chunks, overwrite=overwrite, replace_stale=replace_stale,
                       blosc=blosc)


def copy_netcdf(src: Case, dst: Case, *, write_options: dict | None = None, overwrite: bool = False) -> None:
    """Copy src.urls -> dst.urls, matched by basename. Local copy or upload to object storage."""
    by_name = {os.path.basename(u): u for u in src.urls}
    so = write_options if write_options is not None else (dst.storage_options or {})
    for d in dst.urls:
        name = os.path.basename(d)
        if name not in by_name:
            raise ValueError(f"{dst.name}: {name} has no matching file in {src.name}")
        s = by_name[name]
        proto = protocol_of(d)
        if proto == "file":
            Path(d).parent.mkdir(parents=True, exist_ok=True)
            if Path(d).exists() and not overwrite and Path(d).stat().st_size == Path(s).stat().st_size:
                print(f"[skip] {d} exists")
                continue
            print(f"[copy] {s} -> {d}")
            shutil.copyfile(s, d)
        else:
            fs = fsspec.filesystem(proto, **so)
            if fs.exists(d) and not overwrite and fs.size(d) == os.path.getsize(s):
                print(f"[skip] {d} exists")
                continue
            print(f"[put ] {s} -> {d}")
            fs.put_file(s, d)


def build_single_refs(nc_url: str, storage_options: dict | None = None, *, inline_threshold: int = 0) -> dict[str, Any]:
    """kerchunk references for ONE netCDF file (HDF5). Files are not combined; see ``openers.kerchunk_ref_pairs``.

    Nothing is inlined by default: VirtualiZarr, which builds the icechunk-virtual repos from these refs, cannot
    read refs that contain inlined data, even for variables it then loads. The real coordinate arrays are larger
    than kerchunk's usual 300-byte threshold, so this gives the same refs on the real files.
    """
    from kerchunk.hdf import SingleHdf5ToZarr

    print(f"[refs] scanning {nc_url}")
    with fsspec.open(nc_url, "rb", **(storage_options or {})) as f:
        return SingleHdf5ToZarr(f, nc_url, inline_threshold=inline_threshold).translate()


def _inline_chunks(refs: dict[str, Any], array: str, fs) -> dict[str, Any]:
    """Copy of the kerchunk ``refs`` with the data chunks of ``array`` fetched now (through ``fs``) and stored inline.

    kerchunk's merge reads the coordinate it concatenates over (time) through an async fsspec filesystem built
    inside a zarr call, and for S3 that filesystem ends up on a different event loop than zarr's ("attached to
    a different loop"). The coordinate is tiny, so it is fetched here with a plain synchronous filesystem and the
    merge never has to make a remote read.
    """
    import base64

    out = {**refs, "refs": dict(refs["refs"])}
    for key, ref in refs["refs"].items():
        head, _, tail = key.partition("/")
        if head != array or not tail or tail.startswith(".") or not isinstance(ref, list):
            continue
        url, *rng = ref
        data = fs.cat_file(url, start=rng[0], end=rng[0] + rng[1]) if len(rng) == 2 else fs.cat_file(url)
        out["refs"][key] = "base64:" + base64.b64encode(data).decode()
    return out


def build_combined_refs(refs: list[dict[str, Any]], variable: str, *, remote_protocol: str,
                        remote_options: dict | None = None) -> dict[str, Any]:
    """Merge the per-file kerchunk refs of ``build_single_refs`` into ONE refs dict, concatenated along ``time``.

    This needs every file to share ``variable``'s chunk shape, which the rechunked netCDF copies do (the
    original monthly files do not). Only ``variable`` and its coordinates are kept: helper variables on the
    time dimension (utc_date, stored with a chunk length larger than the array) cannot be concatenated chunk by
    chunk, and the benchmark never reads them. The time coordinate is read from the files (``remote_*`` say how)
    and stored inline in the result; the data chunks stay references into the netCDF files.
    """
    from kerchunk.combine import MultiZarrToZarr

    fs = fsspec.filesystem(remote_protocol, **(remote_options or {}))
    shapes = {tuple(json.loads(r["refs"][f"{variable}/.zarray"])["chunks"]) for r in refs}
    if len(shapes) != 1:
        raise RuntimeError(f"the netCDF files have different chunk shapes {sorted(shapes)}, so their refs cannot "
                           f"be combined; rechunk them first (prep_copy_netcdf.py)")
    dims = json.loads(refs[0]["refs"][f"{variable}/.zattrs"])["_ARRAY_DIMENSIONS"]
    keep = {variable, *dims}

    def only_benchmark_variable(r: dict) -> None:  # kerchunk calls this on each file's references, in place
        for k in [k for k in r if not k.startswith(".") and k.split("/", 1)[0] not in keep]:
            del r[k]

    refs = [_inline_chunks(r, "time", fs) for r in refs]
    return MultiZarrToZarr(
        refs, concat_dims=["time"], identical_dims=[d for d in dims if d != "time"],
        coo_map={"time": "cf:time"}, remote_protocol=remote_protocol, remote_options=remote_options or {},
        preprocess=only_benchmark_variable, inline_threshold=0,
    ).translate()


def build_virtual_icechunk(kc: Case, dst: Case, cfg: Config, *, overwrite: bool = False) -> None:
    """Write an Icechunk repo at ``dst.url`` whose chunks are virtual references into the netCDF files.

    The references come from the kerchunk refs of case ``kc`` (read with VirtualiZarr), so run prep_kerchunk first.
    The files must share one chunk shape (the rechunked ones do); the repo stores absolute paths to them, so it
    must be rebuilt whenever the netCDF files change.
    """
    import icechunk
    import virtualizarr as vz
    from obstore.store import LocalStore
    from virtualizarr.parsers import KerchunkJSONParser

    try:
        from obspec_utils.registry import ObjectStoreRegistry
    except ImportError:  # older VirtualiZarr
        from virtualizarr.registry import ObjectStoreRegistry

    if _exists(dst.url, None):
        if not overwrite:
            print(f"[skip] {dst.url} exists (use --overwrite)")
            return
        _rm(dst.url, None)
    refs = [r for _, r in kerchunk_ref_pairs(kc, cfg)]
    missing = [r for r in refs if not Path(r).exists()]
    if missing:
        raise FileNotFoundError(f"kerchunk refs not found: {missing[0]} (run prep_kerchunk.py first)")
    registry = ObjectStoreRegistry({"file://": LocalStore(prefix="/")})
    parser = KerchunkJSONParser(fs_root="file://")
    print(f"[virtual] {len(refs)} kerchunk refs ({kc.name}) -> {dst.url}")
    def open_virtual(ref: str) -> xr.Dataset:
        url = f"file://{os.path.abspath(ref)}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # this pass only lists the variable names
            names = list(vz.open_virtual_dataset(url=url, registry=registry, parser=parser).variables)
        # Only the benchmark variable stays virtual. Everything else is tiny, so it is loaded: helper variables
        # on the unlimited time dimension (utc_date) are stored with a chunk length (1024) larger than the
        # array and cannot be concatenated as virtual references.
        return vz.open_virtual_dataset(url=url, registry=registry, parser=parser,
                                       loadable_variables=[n for n in names if n != kc.variable])

    try:
        vds = [open_virtual(r) for r in refs]
        vcat = vds[0] if len(vds) == 1 else xr.concat(vds, dim="time", coords="minimal", compat="override",
                                                      combine_attrs="override")
    except NotImplementedError as e:  # VirtualiZarr cannot keep inlined data as virtual chunks
        raise RuntimeError(f"the kerchunk refs contain inlined data, which VirtualiZarr cannot read; regenerate "
                           f"them with `prep_kerchunk.py --overwrite` ({e})") from e
    except ValueError as e:
        if "chunk shapes" in str(e):
            raise RuntimeError("the netCDF files have different chunk shapes, which cannot be joined into one "
                               f"virtual array; rechunk them first with prep_copy_netcdf.py ({e})") from e
        raise
    config, auth = icechunk_virtual_setup(dst, cfg)
    repo = icechunk.Repository.create(icechunk_storage(dst.url), config=config, authorize_virtual_chunk_access=auth)
    session = repo.writable_session("main")
    vcat.vz.to_icechunk(session.store)
    print(f"[virtual] committed {session.commit(f'virtual references into {kc.netcdf_case} via {kc.name}')}")


def write_refs(refs: dict, url: str, storage_options: dict | None = None, *, tag: str = "refs") -> None:
    if protocol_of(url) == "file":
        Path(url).parent.mkdir(parents=True, exist_ok=True)
    with fsspec.open(url, "w", **(storage_options or {})) as f:
        json.dump(refs, f)
    print(f"[{tag}] wrote {url}")
