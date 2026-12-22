"""Save verified posterior signals and geometry before fitting or pairing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from align_nigral_transfer import corrected
from collect_icv_repeats import seal
from freewater_scanner_inputs import acquisition_issue, scanner_pairs
from nigral_transfer_inputs import panel, t1_key
from pie.imaging.diffusion_repeats import signal_reader
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.nigral_sampling import b0_to_source, project_posterior, verify_mm_grid
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from prepare_paired_dwi import signature
from train_nigral_transfer import load_student
from validate_nigral_alignment import baseline
from validate_nigral_transfer import read_control, verify_controls

WEIGHTS = "4452f83716649b12e12c4e5743427f6e3f6811959cc4817e57f46bb86adc52b8"
VISITS = "5a922a9fd0df4fffd1f5fed118f3e8d12427525864fc79d47f0ef787ea279a85"
CONTROLS = "5e8c19b7b533be284393318f668d1e75e75b1d22e60547172007a6e98ef98d25"
PANELS = {"original": 40, "transfer": 20}
_MODEL = None


def original_visits(source):
    path = source / "transfer-visits.json"
    if signature(path) != VISITS or signature(source / "controls.json") != CONTROLS:
        raise ValueError("Earlier scanner study differs")
    visits = json.loads(path.read_bytes())
    verify_controls(source, visits)
    return visits


def setup(source):
    import torch
    global _MODEL
    torch.set_num_threads(1)
    _MODEL = study_student(load_student(source, WEIGHTS))


def extract(item):
    folder, source, index, row, previous = item
    base, number, main, _, _ = row
    image, b, v, digest = corrected(row)
    anatomy = (source if previous else base) / t1_key(main)
    t1 = nib.load(anatomy)
    output = folder / f"{index}.npz"
    motion = json.loads((base / "corrected" / str(number) / "movement.json").read_bytes())
    metadata = json.loads(main.with_suffix(".json").read_bytes())
    model, template = _MODEL
    saved = None
    if previous is not None:
        control, check, ref = read_control(source, index, row)
        if control["correction"] != digest or previous["lock"] != check:
            raise ValueError("Baseline or alignment changed")
        saved = np.asarray(previous["individual"]["source_to_t1"])
        transform = np.asarray(control["b0_to_t1"])
    else:
        ref = baseline(image, b)
    verify_mm_grid(nib.load(main.with_suffix(".nii.gz")), image, ref, t1, b, v)
    if not np.allclose(np.unique(b), [0., 1000., 2000.], rtol=0, atol=.01):
        raise ValueError("Unexpected shell schedule")
    if output.exists():
        with np.load(output, allow_pickle=False) as a:
            if a["digest"].item() != digest or a["key"].item() != t1_key(main):
                raise ValueError("Stale signals")
        return
    result = dict(digest=digest, key=t1_key(main), b=b, v=v, te=metadata["EchoTime"],
                  tr=metadata["RepetitionTime"], motion=motion["motion_mm_mean"])
    try:
        if previous is None:
            transform = rigid_alignment(ref, t1)[1]
        patch, reg, corr = aligned_prediction(model, template, t1, ref_to_t1=saved)
        mapped = b0_to_source(reg, transform)
        labels, qc = project_posterior(patch, template.affine, ref.shape, ref.affine, mapped,
                                       brain=_b0_brain(np.asarray(ref.dataobj)), occupancy=True)
    except (ValueError, RuntimeError):
        if previous is not None:
            raise
        result.update(placed=False, issue="placement")
    else:
        region = labels > 0
        if previous is not None and not np.allclose(qc["centers"], previous["individual"]["centers"],
                                                   rtol=0, atol=1e-5):
            raise ValueError("The original mask was not recovered")
        result.update(placed=True, signals=signal_reader(image)(region), counts=qc["occupancy"],
                      side=labels[region] % 10, indices=np.argwhere(region), t1_correlation=corr,
                      target_to_source=mapped, source_to_t1=reg)
    with output.open("xb") as f:
        np.savez_compressed(f, **result)
    print("Recorded", index, flush=True)


def collect(root, source, earlier, study, jobs, wait):
    folder = root / ("signals-" + study)
    folder.mkdir(mode=0o700, exist_ok=True)
    if study == "original":
        rows = panel(source, earlier)
        prior = original_visits(source)
    else:
        rows = scanner_pairs(root)
        prior = [None] * len(rows)
    if len(rows) != PANELS[study]:
        raise ValueError("Incomplete planned panel")
    deadline = time.monotonic() + wait
    pending = dict(enumerate(rows))
    if study == "transfer":
        for j, row in enumerate(rows):
            if not acquisition_issue(row):
                continue
            pending.pop(j)
            path = folder / f"{j}.npz"
            data = json.loads(row[2].with_suffix(".json").read_bytes())
            if not path.exists():
                with path.open("xb") as f:
                    np.savez_compressed(f, key=t1_key(row[2]), placed=False, issue="acquisition",
                                        te=data["EchoTime"], tr=data["RepetitionTime"])
            with np.load(path, allow_pickle=False) as saved:
                if saved["issue"].item() != "acquisition" or saved["key"].item() != t1_key(row[2]):
                    raise ValueError("Stale unsupported acquisition")
    with ProcessPoolExecutor(jobs, initializer=setup, initargs=(source,)) as pool:
        while pending:
            ready = [idx for idx, (base, n, *_) in pending.items()
                     if (base / "corrected" / str(n) / "movement.json").exists()]
            if ready:
                list(pool.map(extract, [(folder, source, j, pending.pop(j), prior[j]) for j in ready]))
            elif time.monotonic() < deadline:
                time.sleep(6)
            else:
                raise ValueError("Missing corrected acquisition")
    seal(root / f"signals-{study}.json", [signature(folder / f"{j}.npz") for j in range(len(rows))])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("earlier", type=Path)
    p.add_argument("study", choices=tuple(PANELS))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    collect(args.root, args.source, args.earlier, args.study, args.jobs, args.wait)
