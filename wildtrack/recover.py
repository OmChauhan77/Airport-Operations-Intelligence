"""Recover WILDTRACK's malformed zip by walking local file headers sequentially.

The original EPFL archive has a corrupt central directory (``header_offset``
values point into the middle of entries), so Python 3.14's zip-bomb protection
and ``bsdtar`` both reject it. The local headers themselves are intact and laid
out sequentially, and the central directory's per-file *sizes* are correct, so
we can extract everything by walking local headers in order.
"""

from __future__ import annotations

import os
import struct
import sys
import zipfile
import zlib

LOCAL_SIG = b"PK\x03\x04"
DESCRIPTOR_SIG = b"PK\x07\x08"

PREFIX = "Wildtrack_dataset/"
SKIP_PREFIXES = ("__MACOSX",)


def _parse_local_header(buf: bytes) -> tuple | None:
    if len(buf) < 30:
        return None
    ver, flags, method, _, _, crc, csize, usize, namelen, extralen = struct.unpack(
        "<HHHHHIIIHH", buf[4:30]
    )
    return flags, method, crc, csize, usize, namelen, extralen


def recover_extract(zip_path: str, dst_dir: str) -> dict:
    """Extract a (possibly malformed) zip by sequential local-header walk.

    Returns a dict of statistics: {"files": n, "images": n, "json": n, "skipped": n}.
    """
    with zipfile.ZipFile(zip_path) as z:
        central = {info.filename: info for info in z.infolist()}

    os.makedirs(dst_dir, exist_ok=True)
    stats = {"files": 0, "images": 0, "json": 0, "skipped": 0}

    fsize = os.path.getsize(zip_path)
    f = open(zip_path, "rb")
    off = 0
    try:
        while off < fsize - 30:
            f.seek(off)
            if f.read(4) != LOCAL_SIG:
                # Desync: search forward for the next local header.
                f.seek(off)
                block = f.read(1 << 20)
                j = block.find(LOCAL_SIG)
                if j == -1:
                    break
                off += j
                continue

            f.seek(off)
            header = f.read(30)
            parsed = _parse_local_header(header)
            if parsed is None:
                break
            flags, method, crc, csize, usize, namelen, extralen = parsed

            f.seek(off + 30)
            name = f.read(namelen).decode("utf-8", "replace")
            f.read(extralen)  # extra field (unused)

            info = central.get(name)
            real_csize = info.compress_size if info is not None else csize
            real_usize = info.file_size if info is not None else usize
            comp_type = info.compress_type if info is not None else method

            data_off = off + 30 + namelen + extralen
            is_dir = name.endswith("/") or real_csize == 0

            if not is_dir and not name.startswith(SKIP_PREFIXES) and not name.endswith(".DS_Store"):
                out_name = name[len(PREFIX):] if name.startswith(PREFIX) else name
                out_path = os.path.join(dst_dir, *out_name.split("/"))
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                try:
                    f.seek(data_off)
                    comp = f.read(real_csize)
                    if comp_type == 8:
                        raw = zlib.decompress(comp, -15)
                    elif comp_type == 0:
                        raw = comp
                    else:
                        raise NotImplementedError(f"compression type {comp_type}")
                    if len(raw) != real_usize and real_usize:
                        raise ValueError(f"size mismatch for {name}: {len(raw)} != {real_usize}")
                    with open(out_path, "wb") as w:
                        w.write(raw)
                    stats["files"] += 1
                    if name.endswith(".png"):
                        stats["images"] += 1
                    elif name.endswith(".json"):
                        stats["json"] += 1
                except Exception as e:
                    stats["skipped"] += 1
                    print(f"  warning: skipped {name}: {e}")

            # Advance past the entry's data and (optional) data descriptor.
            next_off = data_off + real_csize
            if flags & 0x08:
                f.seek(next_off)
                d = f.read(4)
                next_off += 16 if d == DESCRIPTOR_SIG else 12
            off = next_off

            if stats["files"] % 200 == 0 and stats["files"]:
                sys.stdout.write(f"\rextracted {stats['files']} files...")
                sys.stdout.flush()
    finally:
        f.close()
    sys.stdout.write(f"\rExtracted {stats['files']} files ({stats['images']} images, "
                     f"{stats['json']} json, {stats['skipped']} skipped).\n")
    return stats


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("zip_path")
    p.add_argument("dst_dir")
    args = p.parse_args()
    recover_extract(args.zip_path, args.dst_dir)
