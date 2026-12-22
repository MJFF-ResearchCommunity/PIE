"""Lock the DWI reference, anatomical transform and T2-guided comparator for each visit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import gradients
from nigral_transfer_inputs import panel, t1_key
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.repeat_diffusion import repeat_gradients
from prepare_paired_dwi import signature
from validate_nigral_alignment import arm, baseline, refs

ORIGINAL = "1c7cdb015aada540a5e3051f203205a75f9d6fa0e992a69e2be4746066311938"


def corrected(row):
    scope, i, main, _, _ = row
    directory = scope / "corrected" / str(i)
    movement = directory / "movement.json"
    info = json.loads(movement.read_bytes())
    path = directory / "aligned.nii"
    if (not info["topup"] or not info["bvecs_rotated"] or info["eddy"]
            or signature(path) != info["digest"]):
        raise ValueError("Incorrect diffusion correction record")
    image = nib.load(path)
    b, _, _ = repeat_gradients(image.shape, *gradients(main.with_suffix("")), nominal=True)
    return image, b, np.asarray(info["bvecs"]), signature(movement)


def prepare_control(job):
    root, previous, index, row = job
    target = root / "alignment" / str(index)
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = target / "control.json"
    refpath = target / "b0.nii.gz"
    image, b, vectors, correction = corrected(row)
    key = t1_key(row[2])
    if output.exists():
        current = json.loads(output.read_bytes())
        if (current["correction"] != correction or current["t1"] != key
                or current["ref"] != signature(refpath)):
            raise ValueError("Existing control does not match")
        return
    ref = baseline(image, b)
    if index < 22:
        old = previous / "scanner-visits.json"
        if signature(old) != ORIGINAL:
            raise ValueError("Earlier comparator changed")
        saved = json.loads(old.read_bytes())[index]
        original = previous / "corrected" / str(index) / "reference.nii.gz"
        if (signature(original) != saved["reference_sha256"] or not np.array_equal(
                nib.load(original).dataobj, ref.dataobj)):
            raise ValueError("Baseline reference differs")
        comparator = saved["C"]
    else:
        comparator = arm(image, b, vectors, ref, refs(previous), nib.load(row[4]))
    try:
        transform = rigid_alignment(ref, nib.load(root / key))[1].tolist()
    except (ValueError, RuntimeError):
        transform = None
    nib.save(ref, refpath)
    seal(output, dict(ref=signature(refpath), correction=correction, t1=key,
                      t2_guided=comparator, b0_to_t1=transform))
    print("Completed alignment", index, flush=True)


def align(root, previous, jobs, wait):
    rows = panel(root, previous)
    pending = {i: row for i, row in enumerate(rows)}
    deadline = time.monotonic() + wait
    with ProcessPoolExecutor(jobs) as pool:
        while pending:
            ready = [j for j, (base, i, *_) in pending.items()
                     if (base / "corrected" / str(i) / "movement.json").is_file()]
            if ready:
                list(pool.map(prepare_control, [(root, previous, j, pending.pop(j)) for j in ready]))
            elif time.monotonic() < deadline:
                time.sleep(8)
            else:
                raise ValueError("Missing corrected acquisitions")
    seals = [signature(root / "alignment" / str(i) / "control.json") for i in range(len(rows))]
    seal(root / "controls.json", seals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--wait", type=int, default=0, help="Seconds to allow for pending DWI preprocessing")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    align(args.root, args.previous, args.jobs, args.wait)
