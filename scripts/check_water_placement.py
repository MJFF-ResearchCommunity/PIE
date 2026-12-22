"""Compare two rigid b0-to-T1 methods using fixed individual predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from collect_water_baselines import collect
from extract_freewater_support import WEIGHTS
from pie.imaging.diffusion_repeats import signal_reader
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.nigral_sampling import b0_to_source, project_posterior
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from pie.imaging.water_geometry import rigid_moments
from pie.imaging.water_pairs import compare_measurements
from pie.imaging.water_support import score_visit
from prepare_paired_dwi import signature
from prepare_water_anatomy import shared_t1
from train_nigral_transfer import load_student
from validate_water_tensor import locked


def placement(archive, model_grid, patch, reg, tx, image):
    mean, affine = archive["mean"], archive["affine"]
    args = patch, model_grid.affine, mean.shape, affine, b0_to_source(reg, tx)
    labels, qc = project_posterior(*args)
    selected = labels > 0
    brain = _b0_brain(mean)
    atlas = nib.affines.apply_affine(affine, archive["atlas_coords"])
    centers = np.stack([atlas[archive["atlas_side"] == k].mean(0) for k in (1, 2)])
    output = dict(inside=float(brain[selected].mean()), accepted=False,
                  distance=float(np.linalg.norm(np.asarray(qc["centers"]) - centers, axis=1).mean()),
                  centers=qc["centers"], mean=None)
    if output["inside"] < .95:
        return output, None
    verified, _ = project_posterior(*args, brain=brain)
    if not np.array_equal(verified, labels):
        raise ValueError("Eligibility changed spatial selection")
    y = signal_reader(image)(selected)
    report, _ = score_visit(y, archive["b"], archive["v"], labels[selected] % 10, archive["refs"],
                            archive["schedule"], withhold=True, benchmark=False)
    output.update(accepted=True, mean=report["arms"]["full"]["weaker"]["mean"])
    return output, np.argwhere(selected)


def one(task):
    import torch

    torch.set_num_threads(1)
    root, study, student, path, j, meta, locks = task
    if path is None:
        return [None, None]
    model, template = study_student(load_student(student, WEIGHTS))
    anatomy = nib.load(path)
    patch, reg, similarity = aligned_prediction(model, template, anatomy)
    result = []
    for i in (j, j+1):
        a = root / "baseline" / f"{i}.npz"
        folder = study / "rigid" / str(i)
        record = folder / "record.json"
        image = folder / "processed.nii"
        if (signature(a) != meta[i]["digest"] or signature(path) != meta[i]["qc"]["t1"]
                or signature(record) != locks[i]
                or signature(image) != json.loads(record.read_bytes())["image"]):
            raise ValueError("Anatomical or diffusion input changed")
        with np.load(a, allow_pickle=False) as source:
            ref = nib.Nifti1Image(source["mean"], source["affine"])
            previous = rigid_alignment(ref, anatomy)[1]
            original, coords = placement(source, template, patch, reg, previous, nib.load(image))
            if (original["accepted"] != ("coords" in source)
                    or (coords is not None and not np.array_equal(coords, source["coords"]))):
                raise ValueError("Original geometry did not reproduce")
            alternative, _ = placement(source, template, patch, reg,
                                       rigid_moments(ref, anatomy), nib.load(image))
            delta = np.subtract(original["centers"], alternative["centers"])
            result.append(dict(original=original, alternative=alternative, patch=int(np.count_nonzero(patch)),
                               shift=float(np.linalg.norm(delta, axis=1).mean()), similarity=similarity))
    return result


def run(root, study, student, jobs):
    inputs = root / "prepared_baseline.json"
    if signature(inputs) != "a525d0d76c75fa44af2cf974ee0abf391356c9c474f75c66e8040977d3598bd1":
        raise ValueError("Unexpected baseline archives")
    meta = json.loads(inputs.read_bytes())
    locks = locked(study / "rigid.json")
    paths = shared_t1(root, study, collect(study, jobs))
    tasks = [(root, study, student, paths[i], i, meta, locks) for i in range(0, 14, 2)]
    all_rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(one, tasks):
            all_rows.extend(row)
            print(len(all_rows), "of 14", flush=True)
    seal(root / "placement_records.json", all_rows)
    rows = [r for r in all_rows if r]

    def mean_values(method):
        return np.array([r[method]["mean"] if r else None for r in all_rows], float).reshape(-1, 2)

    result = dict(available=len(rows), planned=14, median_center_shift=float(np.median([r["shift"] for r in rows])),
                  median_patch=float(np.median([r["patch"] for r in rows])))
    for name in ("original", "alternative"):
        item = {k: float(np.median([r[name][k] for r in rows])) for k in ("inside", "distance")}
        item.update(accepted=sum(r[name]["accepted"] for r in rows),
                    repeat=compare_measurements(mean_values(name), mean_values("original")))
        result[name] = item
    result["gained"] = sum(r["alternative"]["accepted"] and not r["original"]["accepted"] for r in rows)
    result["lost"] = sum(not r["alternative"]["accepted"] and r["original"]["accepted"] for r in rows)
    seal(root / "placement.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "study", "student"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    a = parser.parse_args()
    run(a.root, a.study, a.student, a.jobs)
