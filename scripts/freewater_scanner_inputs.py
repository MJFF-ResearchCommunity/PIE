"""Rebuild and verify the second ON-Harmony scanner comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

import nibabel as nib

from external_open_inputs import BASE, get, listing
from measure_diffusion_repeats import gradients
from pie.imaging.paired_dwi import validate_pair
from prepare_paired_dwi import prepare
from replication_inputs import tag

SITES = ("ses-NOT4GEP001", "ses-OXF4GEP001")
EXPECTED = "5532877d6e8651af1c55ce55ff229851d4808abbeac40c7b6d24e56efd7754dc"


def inventory(root, *, relist=False):
    path = root / "manifest-ge.json"
    if relist or not path.exists():
        members = {k: v for k, v in listing("ds004712").items()
                   if k.startswith("ds004712/sub-") and k.split("/")[2] in SITES
                   and ("/dwi/" in k or k.endswith("_T1w.nii.gz"))}
        data = json.dumps(members, sort_keys=True).encode()
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != EXPECTED or (path.exists() and path.read_bytes() != data):
        raise ValueError("Release inventory differs")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    return json.loads(data)


def scanner_pairs(root, *, download=False, relist=False, t1_cache=None):
    members = inventory(root, relist=relist)

    def verify(key):
        path = root / key
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Outside study directory")
        size, etag = members[key]
        if path.exists() or not download:
            data = path.read_bytes()
        elif t1_cache and key.endswith("_T1w.nii.gz"):
            data = (t1_cache / key).read_bytes()
        else:
            data = get(BASE + quote(key))
        if len(data) != size or tag(data, "-" in etag) != etag:
            raise ValueError("Incorrect file length or checksum")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(verify, members))
    participants = sorted({k.split("/")[1] for k in members})
    if len(participants) != 10 or len(members) != 180:
        raise ValueError("Incomplete scanner panel")
    rows = []
    for participant in participants:
        for site in SITES:
            base = f"ds004712/{participant}/{site}"
            stem = f"{participant}_{site}"
            ap = f"{base}/dwi/{stem}_dir-AP_dwi.bval"
            pa = ap.replace("_dir-AP_", "_dir-PA_")
            t1 = f"{base}/anat/{stem}_T1w.nii.gz"
            if not all(key in members for key in (ap, pa, t1)):
                raise ValueError("Incomplete visit")
            rows.append((root, len(rows), root / ap, root / pa, root / t1))
    return rows


def acquisition_issue(row):
    """Flag verified metadata and grid failures without inventing a replacement."""
    _, _, main, back, _ = row
    forward, reverse = [nib.load(p.with_suffix(".nii.gz")) for p in (main, back)]
    sidecars = [json.loads(p.with_suffix(".json").read_bytes()) for p in (main, back)]
    try:
        validate_pair(forward, reverse, gradients=gradients(main.with_suffix("")),
                      reverse_gradients=gradients(back.with_suffix("")),
                      metadata=sidecars[0], reverse_metadata=sidecars[1])
    except ValueError as exc:
        return str(exc)
    return ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--t1-cache", type=Path)
    parser.add_argument("--relist", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    scans = scanner_pairs(args.root, download=not args.verify, relist=args.relist,
                          t1_cache=args.t1_cache)
    print(len(scans), "visits verified", flush=True)
    eligible = [row for row in scans if not acquisition_issue(row)]
    print(len(eligible), "compatible reverse acquisitions", flush=True)
    if not args.verify:
        with ProcessPoolExecutor(args.jobs) as executor:
            list(executor.map(prepare, eligible))
