"""Score registered two-shell fits and held-out signal predictions in the baseline panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from collect_icv_repeats import seal
from collect_water_baselines import collect
from measure_diffusion_repeats import templates
from pie.imaging.diffusion_repeats import posterior_samples
from pie.imaging.dwi import _b0_brain
from pie.imaging.water_protocol import coverage_audit, reference_comparison, reference_report
from prepare_paired_dwi import signature


def baseline_sample(item, *, geometry=False):
    """Check source and rotation locks before exposing a registered regional sample."""
    folder, refs, i, path, expected = item
    out = folder / "rigid" / str(i)
    record = out / "record.json"
    processed, vectors = out / "processed.nii", out / "directions.txt"
    check = json.loads(record.read_bytes())
    if (signature(record) != expected or signature(path) != check["inputs"]["source"]
            or signature(processed) != check["image"] or signature(vectors) != check["vectors"]):
        raise ValueError("Unexpected preprocessed volume or motion table")
    image = nib.load(processed)
    schedule = np.loadtxt(path.with_suffix(".bval"))
    b, v = schedule[schedule != 250], np.loadtxt(vectors)
    qc, sample = posterior_samples(image, b, v, template=nib.load(refs / "T2w.nii.gz"),
                                   template_mask=nib.load(refs / "desc-brain_mask.nii.gz"))
    if sample is None:
        return qc, None
    y, b, v, sides, region = sample
    baselines = np.asarray(image.dataobj)[..., b == 0]
    mask = binary_erosion(_b0_brain(baselines.mean(axis=-1)), iterations=2)
    result = y, b, v, sides, baselines[mask], schedule
    if geometry:
        return qc, (*result, np.argwhere(region), image, baselines.mean(axis=-1))
    return qc, result


def measure(item):
    qc, sample = baseline_sample(item)
    if sample is None:
        return dict(arms=dict.fromkeys(("one", "repeated", "calibrated")), predictions={},
                    calibration=None, issue=qc["issue"])
    y, b, v, sides, references, schedule = sample
    summary = reference_comparison(y, b, v, sides, brain_references=references,
                                   full_schedule=schedule)
    return dict(summary, issue=qc["issue"])


def run(folder, refs, jobs):
    templates(refs)
    subjects = collect(folder, jobs)
    checks = json.loads((folder / "rigid.json").read_bytes())
    if len(checks) != len(subjects):
        raise ValueError("Incomplete motion inventory")
    tasks = [(folder, refs, i, path, checks[i]) for i, path in enumerate(subjects)]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(measure, tasks):
            rows.append(row)
            print(len(rows), "of", len(tasks), flush=True)
    seal(folder / "baseline_records.json", rows)
    seal(folder / "baseline.json", reference_report(rows))
    seal(folder / "coverage.json", coverage_audit(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.refs, args.jobs)
