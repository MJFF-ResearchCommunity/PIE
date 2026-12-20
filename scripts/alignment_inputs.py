"""Rebuild the locked OpenNeuro inventories and verify the independent PD25 files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

from diagnose_cifti_rounding import PIN
from external_open_inputs import BASE, get, listing
from prepare_paired_dwi import DIGEST, SCANNERS
from replication_inputs import tag
from validate_native_connectivity import PINS
from validate_nigral_alignment import PD
from validate_water_followup import DIGESTS

EXPECTED = dict(PINS, prefix=PIN, nottingham=DIGEST,
                eight="2d4535e7af5347ff0a456900e9e334ff1863956685b57cec8db36a79e497e48c")


def select(study, objects, previous):
    if study == "nottingham":
        raw = (previous / "manifest-oxford.json").read_bytes()
        if sha256(raw).hexdigest() != DIGESTS["oxford"]:
            raise ValueError("Changed prior participant selection")
        people = {k.split("/")[1] for k in json.loads(raw)}
        suffixes = tuple(f"{phase}_dwi.{ext}" for phase in ("AP", "PA")
                         for ext in ("nii.gz", "json", "bval", "bvec")) + ("_T2w.nii.gz",)
        return {k: v for k, v in objects.items() if k.endswith(suffixes)
                and k.split("/")[1] in people and k.split("/")[2] in SCANNERS}
    both = study in ("network", "prefix", "eight")
    sizes = {"network": ("4S256",), "prefix": ("4S356",), "eight": ("4S556",)}.get(
        study, ("4S156", "4S456"))
    endings = ("pconn.nii",) if study == "network" else ("pconn.nii", "ptseries.nii")
    return {k: v for k, v in objects.items() if any(s in k for s in sizes)
            and ((both and k.endswith("dseg.tsv")) or ("task-rest" in k and k.endswith(endings)))}


def materialize(root, previous, study, cache, *, verify=False, relist=False):
    path = root / f"manifest-{study}.json"
    if not path.exists() or relist:
        catalogs = {"lead": "ds006779", "multi": "ds007637/derivatives/xcp_d-multi-echo",
                    "nottingham": "ds004712"}
        sources = [study] if study in catalogs else ["lead", "multi"]
        objects = {}
        for source in sources:
            if source not in cache:
                cache[source] = listing(catalogs[source])
            objects.update(cache[source])
        raw = json.dumps(select(study, objects, previous), sort_keys=True).encode()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED[study] or (path.exists() and path.read_bytes() != raw):
        raise ValueError("Changed inventory")
    if not verify and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    if not path.is_file():
        raise ValueError("Missing manifest")
    items = json.loads(raw)

    def transfer(row):
        k, (length, etag) = row
        dest = root / k
        if not dest.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid path")
        exists = dest.exists()
        data = dest.read_bytes() if exists or verify else get(BASE + quote(k))
        if len(data) != length or tag(data, "-" in etag) != etag:
            raise ValueError("Changed object")
        if not exists:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(transfer, items.items()))
    return len(items)


def pd25(root, archive):
    """Read only registered files from the 20170213 NIfTI release if needed."""
    for name, digest in PD.items():
        path = root / name
        exists = path.exists()
        if not exists and archive is not None:
            with ZipFile(archive) as z:
                info = z.getinfo(name)
                if info.file_size > 40_000_000:
                    raise ValueError("Unexpected atlas size")
                data = z.read(info)
        else:
            data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Atlas digest differs")
        if not exists:
            with path.open("xb") as f:
                f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--relist", action="store_true")
    parser.add_argument("--pd25-archive", type=Path)
    args = parser.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = {}
    for study in EXPECTED:
        number = materialize(args.root, args.previous, study, cache,
                             verify=args.verify_only, relist=args.relist)
        print(study, number, "verified", flush=True)
    pd25(args.root, None if args.verify_only else args.pd25_archive)
    print("PD25", len(PD), "verified")
