"""Verify the SDSU traveling-subject legacy acquisition and estimate native EPI fields."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from external_open_inputs import BASE, get, listing
from pie.imaging.water_correction import estimate_reverse_field, scaled_directions
from prepare_paired_dwi import signature

INVENTORY = "0c041054ba92806f4ea99a87679ddccd811b5a9809a5de1661df8ed6e6a16210"


def visits(root, *, fetch=False):
    path = root / "sdsu.json"
    if fetch:
        raw = listing("ds005664")
    else:
        raw = json.loads(path.read_bytes())
    data = {k: v for k, v in raw.items() if "ses-cfmri" in k and
            ("3shell45dir" in k or ("/fmap/" in k and "acq-25mm_" in k))}
    if len(data) != 90 or hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != INVENTORY:
        raise ValueError("Unexpected release")
    if not path.exists():
        path.write_text(json.dumps(raw))
    for key, (size, digest) in data.items():
        file = root / key
        if not file.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid path")
        if fetch and not file.exists():
            content = get(BASE + key)
            if len(content) != size or hashlib.md5(content).hexdigest() != digest:
                raise ValueError("Incorrect download")
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as f:
                f.write(content)
        with file.open("rb") as f:
            if file.stat().st_size != size or hashlib.file_digest(f, "md5").hexdigest() != digest:
                raise ValueError("Changed acquisition")
    keys = sorted(k for k in data if k.endswith(".bval"))
    first = [k for k in keys if "cfmri1" in k and k.replace("cfmri1", "cfmri2") in keys]
    if len(keys) != 15 or len(first) != 6:
        raise ValueError("Unexpected repeat roster")
    return [root / k.replace("cfmri1", visit) for k in first for visit in ("cfmri1", "cfmri2")]


def acquisition(path):
    folder = path.parents[1]
    reverse = folder / "fmap" / (path.name.split("_acq-")[0] + "_acq-25mm_dir-AP_epi")
    main = path.with_suffix(".nii.gz")
    meta = json.loads(path.with_suffix(".json").read_bytes())
    rev_meta = json.loads(reverse.with_suffix(".json").read_bytes())
    if rev_meta["IntendedFor"] != [main.relative_to(folder.parent).as_posix()]:
        raise ValueError("Incorrect field map association")
    b = np.loadtxt(path)
    v = scaled_directions(b, np.loadtxt(path.with_suffix(".bvec")), maximum=4000)
    if not np.array_equal(b, np.r_[0, np.repeat([500, 1500, 4000], 15)]):
        raise ValueError("Unexpected target shells")
    full = nib.load(main)
    if full.shape[-1] != len(b):
        raise ValueError("Number of volumes changed")
    raw = full.slicer[..., :31]
    return raw, nib.load(reverse.with_suffix(".nii.gz")), b[:31], v[:, :31], meta, rev_meta


def process(item):
    root, j, path = item
    dest = root / "correction" / str(j)
    print("Starting field", j, flush=True)
    estimate_reverse_field(*acquisition(path), directory=dest, fsl_dir=os.environ["FSLDIR"],
                           raw_is_uncorrected=True)
    return j, signature(dest / "field.json")


def prepare(root, jobs, fetch):
    rows = visits(root, fetch=fetch)
    print("Verified", len(rows), "paired visits", flush=True)
    hashes = [None]*len(rows)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed(pool.submit(process, (root, j, p)) for j, p in enumerate(rows)):
            i, hashes_i = future.result()
            hashes[i] = hashes_i
            print("Completed field", i, flush=True)
    seal(root / "fields.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    prepare(args.root, args.jobs, args.fetch)
