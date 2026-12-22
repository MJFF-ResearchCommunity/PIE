"""Retrieve only required members of Zhu et al.'s CC BY 4.0 ex-vivo release.

Source 10.6084/m9.figshare.28211843.v1. No archive paths are extracted.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile
import zlib

import requests

from collect_icv_repeats import seal

URL = "https://ndownloader.figshare.com/files/52077107"
SIZE = 6685446033
CATALOG = "c6d5316bef929dd77e1f0db2f43b5312f06a43d4271bcd5e5362687b09c6f258"
SELECT = (53, 54, 56, 58, 66, 67, 69, 70, 78)


def portion(first, end):
    """Read a bounded part of the pinned archive with conservative bandwidth."""
    if not 0 <= first < end <= SIZE or end-first > 26000000:
        raise ValueError("Unbounded ZIP block")
    for attempt in range(4):
        try:
            with requests.get(URL, headers={"Range": f"bytes={first}-{end-1}"},
                              stream=True, timeout=60) as response:
                expected = f"bytes {first}-{end-1}/{SIZE}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError("Range unavailable or object changed")
                start = time.monotonic()
                parts = bytearray()
                for part in response.iter_content(256*1024):
                    parts.extend(part)
                    if len(parts) > end-first:
                        raise ValueError("Unexpected length")
                    time.sleep(max(0., len(parts)/8000000-(time.monotonic()-start)))
                if len(parts) != end-first:
                    raise OSError("Truncated download")
                return bytes(parts)
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def inventory():
    start = SIZE-524288

    class Tail(BytesIO):
        def seek(self, offset, whence=0):
            return super().seek(offset-start if whence == 0 else offset, whence)+start

        def tell(self):
            return super().tell()+start

    with ZipFile(Tail(portion(start, SIZE))) as z:
        table = [(m.filename, m.header_offset, m.compress_size, m.file_size, m.CRC, m.compress_type)
                 for m in z.infolist()]
    if sha256(json.dumps(table).encode()).hexdigest() != CATALOG:
        raise ValueError("Unrecognized central directory")
    return table


def verify(data, item):
    if len(data) != item[3] or zlib.crc32(data) != item[4]:
        raise ValueError("ZIP member integrity failure")
    return sha256(data).hexdigest()


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    table = inventory()
    report = {}
    for first, last in [(53, 78)]+[(i, i+2) for i in range(116, 179, 4)]:
        ids = SELECT if first == 53 else range(first, last+1)
        paths = {i: root/(str(i)+(".txt" if table[i][0].endswith(".txt") else ".nii.gz")) for i in ids}
        base = table[first][1]
        raw = None
        for i, p in paths.items():
            entry = table[i]
            name, offset, n, size, _, method = entry
            if p.exists():
                report[p.name] = verify(p.read_bytes(), entry)
                continue
            if raw is None:
                raw = portion(base, table[last+1][1])
            loc = offset-base
            if raw[loc:loc+4] != b"PK\x03\x04" or method not in (8, 0) or not 0 < size < 25000000:
                raise ValueError("Unexpected member")
            length, extra = struct.unpack_from("<HH", raw, loc+26)
            if raw[loc+30:loc+30+length].decode() != name:
                raise ValueError("Member name mismatch")
            pos = loc+30+length+extra
            data = raw[pos:pos+n]
            if method == 8:
                data = zlib.decompressobj(-15).decompress(data, size+1)
            report[p.name] = verify(data, entry)
            with p.open("xb") as target:
                target.write(data)
        print("Verified through member", last, flush=True)
    seal(root/"manifest.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    fetch(parser.parse_args().root)
