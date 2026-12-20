"""Rebuild and verify the registered selection of public OpenNeuro derivatives and DWI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from diagnose_cifti_blocks import TASK
from external_open_inputs import listing
from replication_inputs import tag
from validate_cifti_correlation import PINS as REST
from validate_water_followup import DIGESTS

PINS = {**{k: REST[k] for k in ("lead", "multi")}, **TASK, **DIGESTS}


def inventory(study):
    if study in DIGESTS:
        data = listing("ds004712")
        groups = {tuple(k.split("/")[1:3]) for k in data if k.endswith("AP_dwi.bval")}
        previous = {s for s, v in groups if v.endswith("002")}
        transfer = {s for s, v in groups if v == "ses-OXF1PRI001"} - previous

        def include(key):
            if not key.endswith(tuple("_dir-AP_dwi." + ext for ext in ("bval", "bvec", "nii.gz", "json"))):
                return False
            s, v = key.split("/")[1:3]
            if study == "later":
                return s in previous and v.endswith(("003", "004", "005", "006"))
            return s in transfer and v in ("ses-OXF1PRI001", "ses-OXF2PRI001")

        return {k: v for k, v in data.items() if include(k)}
    if study not in PINS:
        raise ValueError("Unknown inventory")
    root = "ds006779" if study.startswith("lead") else "ds007637/derivatives/xcp_d-multi-echo"
    chosen = {}
    for key, item in listing(root).items():
        atlas = "4S156" in key or "4S456" in key
        derivative = atlas and "task-" in key and key.endswith(("timeseries.tsv", "relmat.tsv"))
        if study in TASK:
            use = derivative and "task-rest" not in key
        else:
            use = ((derivative and "task-rest" in key) or (atlas and key.endswith("dseg.tsv"))
                   or key == root + "/dataset_description.json")
        if use:
            chosen[key] = item
    return chosen


def materialize(root, study, *, verify_only=False, relist=False):
    from external_open_inputs import BASE, get
    from urllib.parse import quote

    path = root / f"manifest-{study}.json"
    if relist or not path.exists():
        raw = json.dumps(inventory(study), sort_keys=True).encode()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != PINS[study] or (path.exists() and path.read_bytes() != raw):
        raise ValueError("Source inventory differs from registration")
    if not path.exists():
        if verify_only:
            raise FileNotFoundError("Missing manifest")
        with path.open("xb") as stream:
            stream.write(raw)
    objects = json.loads(raw)

    def check(item):
        key, (size, checksum) = item
        dest = root / key
        if not dest.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unsafe destination")
        present = dest.is_file()
        if not present and verify_only:
            raise FileNotFoundError("Incomplete study")
        data = dest.read_bytes() if present else get(BASE + quote(key))
        if len(data) != size or tag(data, "-" in checksum) != checksum:
            raise ValueError("Changed study object")
        if not present:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, objects.items()))
    return len(objects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("studies", nargs="+", choices=PINS)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--relist", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for study in args.studies:
        count = materialize(args.root, study, verify_only=args.verify_only, relist=args.relist)
        print(study, count, "verified", flush=True)
