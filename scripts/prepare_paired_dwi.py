"""Prepare and seal the Nottingham scanner pairs, without fitting regional endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import gradients
from pie.imaging.paired_dwi import correct_reversed
from replication_inputs import tag

DIGEST = "4c8b845fbae5d4660b1cd90339e2a9b2da08c25a34b347419befbc449c2d7459"
SCANNERS = ("ses-NOT1ACH001", "ses-NOT2ING001")


def records(root):
    return verified_records(root, "manifest-nottingham.json", DIGEST, 11)


def verified_records(root, inventory, expected, participants):
    """Verify the study inventory before deriving the ordered scanner pairs."""
    raw = (root / inventory).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Changed scanner panel")
    items = json.loads(raw)
    records = {}
    for key, (size, etag) in items.items():
        path = root / key
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid study object")
        if path.stat().st_size != size or tag(path.read_bytes(), "-" in etag) != etag:
            raise ValueError("Changed study object")
        if key.endswith("_dir-AP_dwi.bval"):
            person, visit = key.split("/")[1:3]
            reverse = key.replace("_dir-AP_", "_dir-PA_")
            t2 = f"ds004712/{person}/{visit}/anat/{person}_{visit}_T2w.nii.gz"
            if t2 not in items or reverse not in items:
                raise ValueError("Missing anatomical or reverse input")
            records[person, visit] = (root / key, root / reverse, root / t2)
    people = sorted({p for p, v in records})
    if len(people) != participants or set(records) != {(p, v) for p in people for v in SCANNERS}:
        raise ValueError("Unexpected sample")
    return [(root, i, *records[k]) for i, k in enumerate(sorted(records))]


def signature(path):
    with path.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f, "sha256").hexdigest()


def prepare(record):
    root, i, main, back, _ = record
    directory = root / "corrected" / str(i)
    directory.mkdir(exist_ok=True, parents=True)
    # FSL runs in a POSIX environment. Coordinate separate invocations too.
    import fcntl

    with (directory / "prepare.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        _prepare_locked(root, i, main, back, directory)


def _prepare_locked(root, i, main, back, directory):
    out = directory / "movement.json"
    target = directory / "aligned.nii"
    if out.exists():
        if signature(target) != json.loads(out.read_text())["digest"]:
            raise ValueError("Corrected acquisition changed")
        return
    start = time.monotonic()
    print("starting", i, flush=True)
    result = correct_reversed(
        nib.load(main.with_suffix(".nii.gz")), nib.load(back.with_suffix(".nii.gz")),
        gradients=gradients(main.with_suffix("")), reverse_gradients=gradients(back.with_suffix("")),
        metadata=json.loads(main.with_suffix(".json").read_text()),
        reverse_metadata=json.loads(back.with_suffix(".json").read_text()), raw=True,
        work_dir=directory, fsl_dir=os.environ["FSLDIR"])
    nib.save(nib.Nifti1Image(result["data"], result["affine"]), target)
    info = {k: result[k] for k in ("topup", "eddy", "bvecs_rotated", "motion_mm_max",
                                   "motion_mm_mean", "rotation_deg_max", "topup_config",
                                   "zero_direction_resets")}
    seal(out, dict(info, digest=signature(target), bvecs=result["bvecs"].tolist()))
    print("prepared", i, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    batch = records(args.root)
    with ProcessPoolExecutor(args.jobs) as executor:
        list(executor.map(prepare, batch))
