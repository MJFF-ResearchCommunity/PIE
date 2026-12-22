"""Extract the registered San Diego posterior nigral samples, fit and tabulate agreement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import templates
from pie.imaging.diffusion_repeats import posterior_samples
from pie.imaging.dwi import _b0_brain
from pie.imaging.robust_water import fit_single_reference_water
from pie.imaging.water_correction import (
    eddy_motion, estimate_reverse_field, joint_correction, phase_agreement,
)
from pie.imaging.water_noise import regional_noise
from pie.imaging.water_shells import arm_report, region_result
from prepare_native_water import acquisition, signature, visits

ARMS = ("raw", "raw_noise", "joint", "joint_half", "joint_noise")
CONTRASTS = (("joint_noise", "raw"), ("raw_noise", "raw"), ("joint", "raw"),
             ("joint_noise", "joint"), ("joint_noise", "raw_noise"))


def native_visit(task):
    study, refs, index, path, prior = task
    folder = study / "correction" / str(index)
    inputs = acquisition(path)
    raw, reverse, b, v, metadata, _ = inputs
    args = dict(directory=folder, fsl_dir=os.environ["FSLDIR"], raw_is_uncorrected=True)
    if not (folder / "field.json").is_file():
        raise ValueError("Missing field record")
    row = {}
    if prior is None:
        estimate_reverse_field(*inputs, **args)
        data = np.asarray(raw.dataobj, np.float32)
        pair = np.stack([data[..., 0], np.asarray(reverse.dataobj, np.float32)], axis=-1)
        post = np.asarray(nib.load(folder / "unwarped.nii.gz").dataobj)
        row.update(phase=phase_agreement(pair, post, _b0_brain(data[..., 0])),
                   thickness=float(metadata["SliceThickness"]), field=signature(folder / "field.json"))
        image, names = raw, ARMS[:2]
        sigma = None
    else:
        if prior["field"] != signature(folder / "field.json") or not (folder / "joint.json").is_file():
            raise ValueError("Missing or changed correction record")
        output, v = joint_correction(*inputs, **args, threads=2)
        image, names = nib.load(output), ARMS[2:]
        row.update(motion=eddy_motion(folder, image.shape), joint_hash=signature(folder / "joint.json"))
        sigma = prior.get("sigma")
    qc, sample = posterior_samples(image, b, v, template=nib.load(refs / "T2w.nii.gz"),
                                   template_mask=nib.load(refs / "desc-brain_mask.nii.gz"))
    row.update(dice=qc["dice"], issue=qc["issue"], arms=dict.fromkeys(names))
    if sample is None:
        return row
    signal, bb, vv, sides, region = sample
    if prior is None:
        try:
            diag = regional_noise(data, region, native=True)
            sigma = diag["sigma"]
            row.update(diag, relative_noise=float(sigma / np.median(signal[:, bb == 0])))
        except ValueError:
            row.update(issue="noise")
    for name in names:
        sd = 0.
        if name.endswith(("_noise", "_half")):
            if sigma is None:
                continue
            sd = sigma * (.5 if name.endswith("_half") else 1.)
        fit = fit_single_reference_water(signal, bb, vv, sigma=sd)
        row["arms"][name] = region_result(fit, sides)
    return row


def report(early, late):
    if len(early) != 12 or len(late) != 12:
        raise ValueError("Incomplete visits")
    rows = [r["arms"] | s["arms"] for r, s in zip(early, late)]
    thickness = np.array([r["thickness"] for r in early]).reshape(-1, 2)
    equal = np.repeat(thickness[:, 0] == thickness[:, 1], 2)
    if equal.sum() != 10:
        raise ValueError("Unexpected acquisition variant")
    sensitivity = [{"joint_noise": r["joint_noise"]} for r, use in zip(rows, equal) if use]
    pre, post = [np.array([r["phase"][k] for r in early]) for k in ("before", "after")]
    noise = [r["relative_noise"] for r in early if "relative_noise" in r]
    motion = [r["motion"] for r in late if "motion" in r]
    return dict(arm_report(rows, ARMS, CONTRASTS),
                same_thickness=arm_report(sensitivity, ("joint_noise",), [])["arms"]["joint_noise"],
                diagnostics=dict(phase_before=float(np.median(pre)), phase_after=float(np.median(post)),
                                 improved=int((post > pre).sum()), n_noise=len(noise),
                                 median_relative_sd=float(np.median(noise)) if noise else None,
                                 n_motion=len(motion),
                                 median_mean_rms_mm=float(np.median([m["mean_absolute_rms_mm"] for m in motion]))
                                 if motion else None,
                                 flagged=sum(m["flagged"] for m in motion),
                                 slice_volumes=sum(m["slice_volumes"] for m in motion),
                                 placement_failures=[sum(r["issue"] == "placement" for r in group)
                                                     for group in (early, late)]))


def run(study, refs, stage, jobs):
    templates(refs)
    paths = visits(study)
    raw_file = study / "raw_visits.json"
    early = json.loads(raw_file.read_bytes()) if stage == "joint" else [None]*len(paths)
    tasks = [(study, refs, i, p, early[i]) for i, p in enumerate(paths)]
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(native_visit, tasks):
            rows.append(row)
            print(stage, len(rows), flush=True)
    if stage == "raw":
        seal(study / "fields.json", [r["field"] for r in rows])
        seal(raw_file, rows)
    else:
        seal(study / "joint.json", [r["joint_hash"] for r in rows])
        seal(study / "joint_visits.json", rows)
        seal(study / "native.json", report(early, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("stage", choices=("raw", "joint"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.study, args.refs, args.stage, args.jobs)
