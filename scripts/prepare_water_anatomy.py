"""Prepare common anatomical controls for registered free-water comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from align_nigral_transfer import corrected
from collect_icv_repeats import seal
from collect_water_acquisition import prior
from collect_water_baselines import BASE, collect, inventory
from external_imaging_inputs import retrieve
from extract_freewater_support import WEIGHTS
from freewater_scanner_inputs import scanner_pairs
from measure_diffusion_repeats import templates
from measure_water_baselines import baseline_sample
from nigral_transfer_inputs import panel
from pie.imaging.diffusion_repeats import posterior_samples, signal_reader
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.nigral_sampling import b0_to_source, project_posterior
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from prepare_paired_dwi import signature
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_nigral_alignment import baseline
from validate_water_tensor import locked

INPUTS = {"original": "1cde7dc1eb9c281beaab0348ee3914762c2a40036fbc1cf43107a074d188a182",
          "transfer": "58141f19da128453a1cd9c0ce6b5bf9d6e91b356c1041d40249332b7aadd9e45"}
_STUDENT = None


def shared_t1(root, source, paths):
    members = inventory(source)
    result = []
    for i in range(0, len(paths), 2):
        who = paths[i].relative_to(source).parts[1]
        if who != paths[i+1].relative_to(source).parts[1]:
            raise ValueError("Mismatched baseline pair")
        key = f"ds006072/{who}/ses-1/anat/{who}_ses-1_acq-t1mpr0p9mm_rec-NDNORM_run-1_T1w.nii.gz"
        path = None
        if key in members:
            path = root / key
            retrieve((BASE + key, path, *members[key], None))
        result.extend((path, path))
    if len(result) != 14 or result.count(None) != 2:
        raise ValueError("Unexpected baseline T1 inventory")
    return result


def baseline_visit(item):
    global _STUDENT
    out, student, job, path, i = item
    qc, sample = baseline_sample(job, geometry=True)
    if sample is None:
        raise ValueError("Previously placed comparison changed")
    y, b, v, side, refs, schedule, coords, image, mean = sample
    result = dict(placed=True, mean=mean, affine=image.affine, refs=refs, schedule=schedule,
                  b=b, v=v, atlas_y=y, atlas_coords=coords, atlas_side=side)
    checks = dict(atlas_dice=qc["dice"], issue="no_baseline_t1")
    if path is not None:
        if _STUDENT is None:
            import torch
            torch.set_num_threads(1)
            _STUDENT = study_student(load_student(student, WEIGHTS))
        model, reference = _STUDENT
        anatomy = nib.load(path)
        if anatomy.header.get_xyzt_units()[0] != "mm":
            raise ValueError("Need anatomical millimeters")
        checks.update(t1=signature(path))
        try:
            patch, reg, corr = aligned_prediction(model, reference, anatomy)
            _, tx = rigid_alignment(nib.Nifti1Image(mean, image.affine), anatomy)
            labels, support = project_posterior(
                patch, reference.affine, mean.shape, image.affine, b0_to_source(reg, tx),
                brain=_b0_brain(mean), occupancy=True)
        except (ValueError, RuntimeError) as exc:
            checks.update(issue="placement", detail=str(exc)[:96])
        else:
            use = labels > 0
            result.update(y=signal_reader(image)(use), coords=np.argwhere(use), side=labels[use] % 10,
                          counts=support["occupancy"])
            checks.update(issue="", t1_similarity=corr)
    return dict(qc=checks, digest=store(out / f"{i}.npz", result))


def on_visit(item):
    out, i, source, input_digest, signals, earlier, row, refs = item
    if (signature(source) != input_digest or signature(signals) != earlier["digest"]):
        raise ValueError("Changed input archive")
    with np.load(source, allow_pickle=False) as a, np.load(signals, allow_pickle=False) as geo:
        if a["key"] != geo["key"] or a["key"] != earlier["key"] or a["placed"] != geo["placed"]:
            raise ValueError("Visit linkage changed")
        if not a["placed"]:
            return dict(qc=dict(issue=str(a["issue"])), digest=store(out / f"{i}.npz", dict(placed=False)))
        image, b, v, digest = corrected(row)
        if (str(geo["digest"]) != digest or not np.array_equal(b, a["b"])
                or not np.array_equal(v, a["v"]) or not np.array_equal(geo["side"], a["side"])
                or not np.array_equal(signal_reader(image)(tuple(geo["indices"].T)), a["y"])):
            raise ValueError("Anatomical or gradient correspondence changed")
        result = dict(placed=True, y=a["y"], b=b, v=v, schedule=b, side=a["side"],
                      refs=a["references"], coords=geo["indices"], counts=geo["counts"],
                      mean=np.asarray(baseline(image, b).dataobj), affine=image.affine)
        qc, sample = posterior_samples(image, b, v, template=nib.load(refs / "T2w.nii.gz"),
                                       template_mask=nib.load(refs / "desc-brain_mask.nii.gz"))
        if sample is not None:
            y, _, _, side, region = sample
            result.update(atlas_y=y, atlas_side=side, atlas_coords=np.argwhere(region))
        checks = dict(atlas_dice=qc["dice"], issue=qc["issue"], movement=float(geo["motion"]),
                      t1_similarity=float(geo["t1_correlation"]))
    return dict(qc=checks, digest=store(out / f"{i}.npz", result))


def run(a):
    templates(a.refs)
    out = a.output / a.study
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if a.study == "baseline":
        paths = collect(a.source, a.jobs)
        locks = locked(a.source / "rigid.json")
        t1 = shared_t1(a.output, a.source, paths)
        tasks = [(out, a.student, (a.source, a.refs, i, path, locks[i]), t1[i], i)
                 for i, path in enumerate(paths)]
        fn = baseline_visit
    else:
        if not (a.signals and a.earlier):
            raise ValueError("Supply signal and earlier imaging directories")
        manifest = a.source / f"inputs-{a.study}.json"
        if signature(manifest) != INPUTS[a.study]:
            raise ValueError("Changed ON-Harmony manifest")
        locks = json.loads(manifest.read_bytes())
        rows = panel(a.student, a.earlier) if a.study == "original" else scanner_pairs(a.signals)
        old = prior(a.signals, a.study)
        tasks = [(out, i, a.source / a.study / f"{i}.npz", lock,
                  a.signals / f"signals-{a.study}" / f"{i}.npz", prev, row, a.refs)
                 for i, (row, lock, prev) in enumerate(zip(rows, locks, old, strict=True))]
        fn = on_visit
    result = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for v in pool.map(fn, tasks):
            result.append(v)
            print(len(result), "of", len(tasks), flush=True)
    seal(a.output / f"prepared_{a.study}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("baseline", *INPUTS))
    for name in ("output", "source", "refs", "student"):
        parser.add_argument(name, type=Path)
    for name in ("signals", "earlier"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    run(parser.parse_args())
