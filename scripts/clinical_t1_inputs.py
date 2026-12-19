"""Acquire and blind the preregistered Ma et al. clinical T1 pairs (CC BY 4.0)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import zipfile

from pie.imaging.archive_ranges import read_range

URL = "https://ndownloader.figshare.com/files/66053144"
SIZE = 17138930057
START = 17136149228
ZIP_DIGEST = "ac3d24cd2276e779277838e400e665e9e7e3342041ad18300f3a1db50029c99d"
ROOT = "clinical_brain_MRI_motion_artifact_paired_dataset/"
PATTERN = re.compile(r"3d_acquisitions/(sub-\d+)/anat/\1_desc-(artifactfree|motioncorrupted)(?:_run-(\d+))?_(T1w|T1ce)\.nii\.gz")


def get_range(start, stop):
    return read_range(URL,start,stop,size=SIZE)


class Slice(BytesIO):
    """A seekable window onto a ZIP, preserving absolute archive offsets."""
    def __init__(self, data, offset):
        super().__init__(data)
        self.offset = offset

    def seek(self, pos, whence=0):
        return super().seek(pos-self.offset if whence==0 else pos, whence) + self.offset

    def tell(self):
        return super().tell() + self.offset


def directory(path):
    if not path.exists():
        data = get_range(START, SIZE)
        if sha256(data).hexdigest() != ZIP_DIGEST:
            raise ValueError("Changed ZIP directory")
        path.write_bytes(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != ZIP_DIGEST:
        raise ValueError("Corrupt directory")
    return data


def member(info):
    # End after the compressed payload, allowing for the local filename and ZIP64 extra fields.
    begin = info.header_offset
    stop = min(SIZE, begin + info.compress_size + 4096)
    data = get_range(begin, stop)
    if info.file_size > 300_000_000 or info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError("Unexpected member")
    import struct
    import zlib
    sig, version, flags, method, _, _, _, _, _, n, extra = struct.unpack_from("<4s5H3I2H",data)
    if (sig != b"PK\x03\x04" or flags != info.flag_bits or method != info.compress_type
            or data[30:30+n].decode() != info.filename or flags & 1):
        raise ValueError("ZIP local header mismatch")
    begin = 30+n+extra
    obj = zlib.decompressobj(-15)
    out = obj.decompress(data[begin:begin+info.compress_size], info.file_size+1)
    if (not obj.eof or obj.unused_data or len(out)!=info.file_size
            or zlib.crc32(out)!=info.CRC):
        raise ValueError("Member size or CRC mismatch")
    return out


def plan(folder):
    data = directory(folder/"motion-dir.bin")
    with zipfile.ZipFile(Slice(data, START)) as archive:
        rows = []
        for item in archive.infolist():
            m = PATTERN.fullmatch(item.filename.removeprefix(ROOT))
            if not m or m[3]=="02":
                continue
            pid, role, run, kind = m.groups()
            if run not in (None,"01") or not item.filename.startswith(ROOT):
                raise ValueError("Check inventory")
            tag = sha256(("PIE-motion-v1|"+item.filename).encode()).hexdigest()[:20]
            person = sha256(("Ma-v2|"+pid).encode()).hexdigest()[:20]
            rows.append((tag,person,kind,int(role=="motioncorrupted"),item))
    if (Counter(r[2] for r in rows)!={"T1w":36,"T1ce":240} or len(set(r[0] for r in rows))!=276
            or len({r[1] for r in rows})!=138
            or len({(r[1],r[3]) for r in rows})!=276
            or len({(r[1],r[2]) for r in rows})!=138):
        raise ValueError("Incorrect clinical cohorts")
    return sorted(rows)


def verify_file(path, item):
    import zlib
    if path.stat().st_size != item.file_size:
        raise ValueError("Length mismatch")
    data = path.read_bytes()
    if zlib.crc32(data)!=item.CRC:
        raise ValueError("CRC mismatch")
    return sha256(data).hexdigest()


def acquire(folder, jobs=4):
    scans = folder/"clinical"
    scans.mkdir(exist_ok=True,parents=True)
    rows = plan(folder)
    def fetch(row):
        tag,_,_,_,item = row
        path = scans/(tag+".nii.gz")
        if not path.exists():
            data = member(item)
            partial = path.with_suffix(".partial")
            partial.write_bytes(data)
            partial.replace(path)
        return (tag,verify_file(path,item))
    digests = {}
    for seq in ("T1w","T1ce"):
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            digests.update(pool.map(fetch,[r for r in rows if r[2]==seq]))
        print(seq, "cumulative verified scans", len(digests), flush=True)
    payload = json.dumps(digests,sort_keys=True).encode()
    dst = folder/"clinical_files.json"
    if dst.exists() and dst.read_bytes()!=payload:
        raise ValueError("Prior files changed")
    if not dst.exists():
        with dst.open("xb") as out:
            out.write(payload)
    print("clinical_files.json",sha256(payload).hexdigest(),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    acquire(a.folder,a.jobs)
