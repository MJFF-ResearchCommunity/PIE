"""Secondary repeat analysis of exact neighboring weights from aligned Valladolid DWI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib

from collect_icv_repeats import seal
from external_imaging_inputs import inputs, multipart_fingerprint
from measure_diffusion_panel import corrected
from measure_diffusion_repeats import gradients, templates, uncompressed
from pie.imaging.diffusion_panel import combined_design
from pie.imaging.diffusion_repeats import posterior_samples, signal_reader
from pie.imaging.water_shells import arm_report, shell_pair

PAIRS = {"lower": (500, 1400), "upper": (500, 1600), "comparison": (700, 1200)}


def measure(task):
    root, (p, order) = task
    src = p.with_suffix(".nii.gz")
    size, digest = inputs(root, "ds008695", derivatives=True)[str(src.relative_to(root))]
    if (src.stat().st_size != size or multipart_fingerprint(src, 1073741568) != digest
            or nib.load(src).shape != (128, 128, 56, 559)):
        raise ValueError("Unexpected derivative")
    prefix = p.name.removesuffix("_dwi")
    anatomy = tuple(nib.load(p.with_name(prefix + s)) for s in ("_dwi_b0_mean.nii.gz", "_brain_mask.nii.gz"))
    with uncompressed(root, p) as image:
        b, v = gradients(p)
        _, sample = posterior_samples(image, b, v, template=nib.load(root / "T2w.nii.gz"),
                                     template_mask=nib.load(root / "desc-brain_mask.nii.gz"),
                                     block=slice(len(order[0]), None), anatomy=anatomy)
        if sample is None:
            return dict.fromkeys(PAIRS)
        _, _, _, sides, region = sample
        y, b, v = combined_design(signal_reader(image)(region), b, v, order)
        return {key: shell_pair(y, b, v, sides, pair, references=11, directions=32)
                for key, pair in PAIRS.items()}


def run(root, study, jobs):
    templates(root)
    roster = corrected(root)
    people = sorted({k[0] for k in roster})
    if len(people) != 11 or len(roster) != 22:
        raise ValueError("Incomplete roster")
    tasks = [(root, roster[p, v]) for p in people for v in ("test", "retest")]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for result in pool.map(measure, tasks):
            rows.append(result)
            print(len(rows), "of", len(tasks), flush=True)
    seal(study / "near_visits.json", rows)
    seal(study / "adjacent.json", arm_report(rows, PAIRS, [("lower", "comparison"), ("upper", "comparison")]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.study, args.jobs)
