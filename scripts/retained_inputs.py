"""Rebuild and verify the registered resting-state data inventories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
from urllib.parse import quote

from external_open_inputs import BASE, get, listing

DIGESTS = {
    "msc": "2d77c7a7454652e16f4479250a4bd4389a8c26b034ec388dfebe3c9d35860b8f",
    "fdlead": "20ff25009ca80ebaee6bbb687334be3c8737de99d500ab672d1bf935aa8a35cf",
    "fdmulti": "1e75ba5b63ff4ed3ea07efeeb16a9fb0f74c2a2a05332b7f4ffaa5256f81ab02",
}
MULTI = "ds007637/derivatives/xcp_d-multi-echo"


def select(study):
    if study == "msc":
        records = {k: v for k, v in listing("ds000224").items()
                   if "/processed_restingstate_timecourses/" in k and "/cifti/" in k
                   and k.endswith(("dtseries.nii", "tmask.txt"))}
        records.update({k: v for k, v in listing(MULTI).items() if "4S256" in k
                        and k.endswith(("dseg.tsv", "dlabel.nii"))})
        return records
    source = {"fdlead": "ds006779", "fdmulti": MULTI}[study]
    return {k: v for k, v in listing(source).items() if "task-rest" in k and k.endswith(
        ("_motion.tsv", "_motion.json", "4S256Parcels_stat-mean_timeseries.tsv"))}


def manifest(root, study, *, relist=False, create=False):
    path = root / f"manifest-{study}.json"
    if relist or (create and not path.exists()):
        raw = json.dumps(select(study), sort_keys=True).encode()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[study] or (path.exists() and path.read_bytes() != raw):
        raise ValueError("Changed public inventory")
    if create and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    return json.loads(raw)


def checked(root, items, key, *, download=False):
    path = root / key
    size, checksum = items[key]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe destination")
    if not path.is_file() and download:
        raw = get(BASE + quote(key))
        if len(raw) != size or md5(raw).hexdigest() != checksum:
            raise ValueError("Download mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    digest = md5()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if path.stat().st_size != size or digest.hexdigest() != checksum:
        raise ValueError("Release file mismatch")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--relist", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for study in DIGESTS:
        rows = manifest(args.root, study, relist=args.relist, create=not args.verify_only)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda k: checked(args.root, rows, k, download=not args.verify_only), rows))
        print(study, len(rows), "files verified", flush=True)
