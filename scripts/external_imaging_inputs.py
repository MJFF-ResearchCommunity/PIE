"""Retrieve selected open imaging inputs into a private, resumable study store."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, md5, sha256
import json
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import quote

import requests

if __package__:
    from .external_open_inputs import BASE, listing
else:
    from external_open_inputs import BASE, listing

LOCKS = {"ds000030": "b980ad8def253de4434fffd7cdc637ed5e75b60f18236729537b252f1fcc32dd",
         "ds008695": "b9de88305a1ed2635fa1023af97cf9cc8c3860c902835dca750fc3b924e83bde"}
BQ = "https://zenodo.org/api/records/6473268/files/BQMinded_data.zip/content"
SIZE, CHECK = 8100767761, "646d1f867bf88aa57084959478d276c8"
LOCAL = threading.local()


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "md5").hexdigest()


def retrieve(task, *, total_size=SIZE):
    url, path, size, checksum, start = task
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    if path.exists():
        if path.stat().st_size != size or (checksum and fingerprint(path) != checksum):
            raise ValueError("Existing data differ")
        return size
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for i in range(7):
        try:
            header = {} if start is None else {"Range": f"bytes={start}-{start+size-1}"}
            with LOCAL.session.get(url, headers=header, stream=True, timeout=(25, 120)) as r:
                r.raise_for_status()
                if start is not None and (r.status_code != 206 or
                        r.headers.get("Content-Range") != f"bytes {start}-{start+size-1}/{total_size}"):
                    raise ValueError("Invalid archive range")
                with part.open("wb") as sink:
                    for chunk in r.iter_content(1 << 18):
                        sink.write(chunk)
            if part.stat().st_size != size or (checksum and fingerprint(part) != checksum):
                raise OSError("Incomplete transfer")
            part.replace(path)
            return size
        except (OSError, requests.RequestException):
            if i == 6:
                raise
            time.sleep(2**i)


def inputs(folder, study, *, derivatives=False, references=False):
    path = folder / f"{study}.json"
    if not path.exists():
        obj = listing(study)
        path.write_text(json.dumps(obj, sort_keys=True))
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != LOCKS[study]:
        raise ValueError("Source snapshot changed")
    result = {}
    for k, spec in json.loads(raw).items():
        if references:
            if (study == "ds008695" and ".." not in k.split("/")
                    and k.startswith("ds008695/derivatives/preproc/sub-")
                    and k.endswith(("_dwi_b0_mean.nii.gz", "_brain_mask.nii.gz"))):
                result[k] = spec
            continue
        if derivatives:
            if ".." in k.split("/") or study != "ds008695":
                continue
            if (k.startswith("ds008695/derivatives/preproc/sub-")
                    and k.endswith(("_dwi.nii.gz", "_dwi.json", "_dwi.bval", "_dwi.bvec"))):
                result[k] = spec
            if (k.startswith("ds008695/derivatives/measures/sub-")
                    and k.endswith(tuple("_dti-fsl_" + m + ".nii.gz" for m in ("L1", "L2", "L3", "FA")))):
                result[k] = spec
            continue
        if not k.startswith(study + "/sub-") or ".." in k.split("/"):
            continue
        if study == "ds000030" and not k.endswith("_T1w.nii.gz"):
            continue
        if study == "ds008695" and not k.endswith((".nii.gz", ".json", ".bval", ".bvec")):
            continue
        result[k] = spec
    if len(result) != (44 if references else 176 if derivatives else {"ds000030": 265, "ds008695": 440}[study]):
        raise ValueError("Unexpected study selection")
    return result


def multipart_fingerprint(path, split):
    """Recompute the two-part public S3 tag without relying on nominal part sizes."""
    if not 0 < split < path.stat().st_size:
        raise ValueError("Invalid object split")
    parts = [md5(), md5()]
    with path.open("rb") as src:
        for digest, stop in zip(parts, (split, path.stat().st_size)):
            while src.tell() < stop:
                block = src.read(min(stop - src.tell(), 1 << 20))
                if not block:
                    raise OSError("Truncated multipart object")
                digest.update(block)
    return md5(b"".join(p.digest() for p in parts)).hexdigest() + "-2"


def derivative(task):
    url, path, size, etag, _ = task
    if not etag.endswith("-2"):
        return retrieve(task)
    for attempt in range(6):
        try:
            header = requests.head(url + "?partNumber=1", timeout=45)
            header.raise_for_status()
            split = int(header.headers["Content-Length"])
            if (header.headers["ETag"].strip('"') != etag or
                    header.headers["Content-Range"] != f"bytes 0-{split-1}/{size}"):
                raise ValueError("Multipart object identity mismatch")
            break
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("ab") as dest:
            while dest.tell() < size:
                pos = dest.tell()
                block = partial.with_name(partial.name + f".{pos}.chunk")
                length = min(96 << 20, size - pos)
                retrieve((url, block, length, None, pos), total_size=size)
                with block.open("rb") as src:
                    shutil.copyfileobj(src, dest, length=1 << 20)
                dest.flush()
                block.unlink()
        if partial.stat().st_size != size or multipart_fingerprint(partial, split) != etag:
            raise ValueError("Multipart checksum failed")
        partial.replace(path)
    elif path.stat().st_size != size or multipart_fingerprint(path, split) != etag:
        raise ValueError("Existing derivative differs")
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=[*LOCKS, "bq", "corrected", "references"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    root, study = args.root, args.study
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if study == "bq":
        archive = root / "BQMinded_data.zip"
        if archive.exists():
            if archive.stat().st_size != SIZE or fingerprint(archive) != CHECK:
                raise ValueError("Archive mismatch")
            print("Verified archived B-Q MINDED")
            return
        block = 64 << 20
        tasks = [(BQ, root / "chunks" / str(i), min(block, SIZE-i), None, i)
                 for i in range(0, SIZE, block)]
    elif study == "references":
        tasks = [(BASE + quote(k), root / k, size, etag, None)
                 for k, (size, etag) in inputs(root, "ds008695", references=True).items()]
    elif study == "corrected":
        items = inputs(root, "ds008695", derivatives=True)
        tasks = [(BASE + quote(k), root / k, size, etag, None)
                 for k, (size, etag) in sorted(items.items(), key=lambda pair: pair[1][0] > 1 << 30)]
    else:
        tasks = [(BASE + quote(k), root / k, size, etag, None)
                 for k, (size, etag) in inputs(root, study).items()]
    total = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        transfer = derivative if study == "corrected" else retrieve
        for i, n in enumerate(pool.map(transfer, tasks), 1):
            total += n
            if i % 5 == 0 or i == len(tasks):
                print(study, i, "/", len(tasks), total, flush=True)
    if study == "bq":
        tmp = archive.with_suffix(".tmp")
        with tmp.open("wb") as out:
            for _, path, *_ in tasks:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out)
        if fingerprint(tmp) != CHECK:
            raise ValueError("Published archive MD5 mismatch")
        tmp.replace(archive)
    print("Verified", study, total)


if __name__ == "__main__":
    main()
