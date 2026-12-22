"""Verify the Nottingham scanner cohort, add the remaining paired scans and prepare DWI."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

from external_open_inputs import BASE, get, listing
from prepare_paired_dwi import SCANNERS, DIGEST, prepare, records, signature, verified_records
from replication_inputs import tag

FULL = "958085556b9443c18f7fdda6916807d4fa1ed62e556e9a9de552afdbb489eafe"
EXTENSION = "b4f636df3ced6e0bd0b831af3e39450a483e2c3b8105db9aca87aa130ebbb9b2"
PREVIOUS = "fee337beb46723b7753b9aae80be85d2221ec6106dfd4e5a253a4abfdc2104d1"


def t1_key(path):
    subject, scanner = path.parts[-4:-2]
    return f"ds004712/{subject}/{scanner}/anat/{subject}_{scanner}_T1w.nii.gz"


def inventory(root, previous, *, relist=False):
    previous_file = previous / "manifest-nottingham.json"
    if signature(previous_file) != DIGEST:
        raise ValueError("Unexpected prior panel")
    prior = {k.split("/")[1] for k in json.loads(previous_file.read_text())}
    path = root / "manifest-transfer.json"
    if relist or not path.exists():
        rows = {k: v for k, v in listing("ds004712").items() if k.startswith("ds004712/sub-")
                and k.split("/")[2] in SCANNERS and (k.endswith("_T1w.nii.gz") or
                (k.split("/")[1] not in prior and ("/dwi/" in k or k.endswith("_T2w.nii.gz"))))}
    else:
        rows = json.loads(path.read_bytes())
    extra = {k: v for k, v in rows.items() if not k.endswith("_T1w.nii.gz")}
    for name, data, digest in (("transfer", rows, FULL), ("extension", extra, EXTENSION)):
        raw = json.dumps(data, sort_keys=True).encode()
        file = root / f"manifest-{name}.json"
        if sha256(raw).hexdigest() != digest or (file.exists() and file.read_bytes() != raw):
            raise ValueError("Scanner inventory differs")
        if not file.exists():
            with file.open("xb") as stream:
                stream.write(raw)
    return rows


def materialize(root, previous, *, anatomy=None, relist=False, verify=False):
    rows = inventory(root, previous, relist=relist)

    def read(key):
        path = root / key
        size, etag = rows[key]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Outside scanner study")
        if verify or path.exists():
            raw = path.read_bytes()
        elif anatomy is not None and key.endswith("_T1w.nii.gz"):
            raw = (anatomy / key).read_bytes()
        else:
            raw = get(BASE + quote(key))
        if len(raw) != size or tag(raw, "-" in etag) != etag:
            raise ValueError("Unexpected scanner file")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(read, rows))
    print(len(rows), "scanner inputs verified", flush=True)


def extension(root):
    return verified_records(root, "manifest-extension.json", EXTENSION, 9)


def panel(root, previous):
    materialize(root, previous, verify=True)
    original = records(previous)
    hashes = [signature(previous / "corrected" / str(i) / "movement.json") for i in range(22)]
    if sha256(json.dumps(hashes).encode()).hexdigest() != PREVIOUS:
        raise ValueError("Previous correction records differ")
    rows = original + extension(root)
    keys = [t1_key(row[2]) for row in rows]
    if len(set(keys)) != 40 or len({k.split("/")[1] for k in keys}) != 20:
        raise ValueError("Incomplete or overlapping scanner pairs")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--anatomy", type=Path)
    parser.add_argument("--relist", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", default=3, type=int)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    materialize(args.root, args.previous, anatomy=args.anatomy, relist=args.relist, verify=args.verify)
    if not args.verify:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(prepare, extension(args.root)))
