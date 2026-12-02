"""Evict a case's local files from the OS page cache, so a run reads from storage ("cold") instead of node memory.

Uses ``posix_fadvise(POSIX_FADV_DONTNEED)``, which needs only read access (no root) and drops that file's clean
cached pages on THIS node. Residency is measured with ``mincore`` so you can see whether it worked. Linux only
(macOS has no ``posix_fadvise``). Remote stores (GCS, Boreas S3, OPeNDAP) have no local cache to drop.

    python -m era5bench.cache -c config/sites.yaml --cases zarr-lustre netcdf-lustre     # report, evict, report
"""

from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import sys
from pathlib import Path

from .config import Case, Config, load_config
from .openers import kerchunk_combined_url, protocol_of

PAGE = mmap.PAGESIZE
SUPPORTED = hasattr(os, "posix_fadvise")


def _local(url: str | None) -> str | None:
    if not url or protocol_of(url) != "file":
        return None
    return url[len("file://"):] if url.startswith("file://") else url


def case_paths(case: Case, cfg: Config) -> list[Path]:
    """Every local file the case reads: its store/repo directory, netCDF files, refs, and (for kerchunk and
    icechunk-virtual) the netCDF files the refs point at."""
    roots: list[str | None] = [case.url, *case.urls]
    if case.format == "kerchunk":
        roots += [case.refs_dir, *cfg.case(case.netcdf_case).urls]
    if case.format == "icechunk-virtual" and case.virtual_from:
        roots += cfg.case(cfg.case(case.virtual_from).netcdf_case).urls
    files: list[Path] = []
    for r in roots:
        p = _local(r)
        if not p:
            continue
        p = Path(p)
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.is_file()]
        elif p.is_file():
            files.append(p)
    return sorted(set(files))



def _resident_pages(path: Path) -> int:
    size = path.stat().st_size
    if size == 0:
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), size, access=mmap.ACCESS_COPY)  # writable view so ctypes can take its address
        try:
            buf = ctypes.c_char.from_buffer(mm)
            n = (size + PAGE - 1) // PAGE
            vec = (ctypes.c_ubyte * n)()
            if libc.mincore(ctypes.addressof(buf), size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            hit = sum(v & 1 for v in vec)
            del buf
        finally:
            mm.close()
    return hit


def resident_bytes(files: list[Path]) -> int:
    """Bytes of ``files`` currently in this node's page cache."""
    return sum(_resident_pages(f) for f in files) * PAGE


def evict(files: list[Path]) -> None:
    if not SUPPORTED:
        raise RuntimeError("posix_fadvise is not available on this OS (run on Linux/Casper)")
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def drop(case: Case, cfg: Config) -> dict:
    """Evict the case's files; return MB resident before/after (after should be near 0) and the file count."""
    files = case_paths(case, cfg)
    before = resident_bytes(files)
    evict(files)
    after = resident_bytes(files)
    return {"files": len(files), "resident_before_mb": before / 1e6, "resident_after_mb": after / 1e6}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--cases", nargs="*", help="default: all enabled")
    p.add_argument("--check-only", action="store_true", help="report residency without evicting")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    cases = [cfg.case(n) for n in a.cases] if a.cases else [c for c in cfg.cases.values() if c.enabled]
    for c in cases:
        files = case_paths(c, cfg)
        if not files:
            print(f"{c.name:26s} no local files (remote store)")
            continue
        before = resident_bytes(files)
        if a.check_only:
            print(f"{c.name:26s} {len(files):6d} files  {before / 1e6:9.1f} MB cached")
            continue
        evict(files)
        print(f"{c.name:26s} {len(files):6d} files  {before / 1e6:9.1f} MB cached -> {resident_bytes(files) / 1e6:9.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
