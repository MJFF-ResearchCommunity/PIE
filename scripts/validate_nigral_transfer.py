"""Measure individual regions on each corrected DWI before unlocking paired agreement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from align_nigral_transfer import corrected
from collect_icv_repeats import seal
from nigral_transfer_inputs import panel, t1_key
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_agreement import compare_placements
from pie.imaging.nigral_alignment import centroid_distances, posterior_estimate, rigid_alignment
from pie.imaging.nigral_sampling import b0_to_source, project_posterior, verify_mm_grid
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from prepare_paired_dwi import signature
from train_nigral_transfer import load_student

_MODEL = None


def init_model(root, lock):
    import torch
    global _MODEL
    torch.set_num_threads(1)
    _MODEL = study_student(load_student(root, lock))


def individual_measurement(model, source, t1, ref, transform, image, b, vectors):
    """Registration failures remain visible and cannot yield a fraction."""
    if transform is None:
        return dict(issue="b0_registration", value=None)
    try:
        patch, source_to_t1, similarity = aligned_prediction(model, source, t1)
    except (RuntimeError, ValueError) as exc:
        return dict(issue="t1_registration", value=None, error=str(exc)[:90])
    try:
        mapping = b0_to_source(source_to_t1, transform)
        labels, qc = project_posterior(patch, source.affine, ref.shape, ref.affine, mapping,
                                       brain=_b0_brain(np.asarray(ref.dataobj)))
    except (ValueError, RuntimeError) as exc:
        return dict(issue="projection", value=None, error=str(exc)[:90], correlation=similarity)
    estimate = posterior_estimate(image, b, vectors, labels)
    return dict(**qc, **estimate, correlation=similarity, source_to_t1=source_to_t1.tolist(),
                issue="coverage" if estimate["value"] is None else "")


def read_control(root, j, row):
    base = root / "alignment" / str(j)
    path = base / "control.json"
    control = json.loads(path.read_bytes())
    ref = base / "b0.nii.gz"
    if control["t1"] != t1_key(row[2]) or signature(ref) != control["ref"]:
        raise ValueError("Mismatched controls")
    return control, signature(path), nib.load(ref)


def measure_visit(job):
    root, j, row, checkpoint = job
    control, sha, ref = read_control(root, j, row)
    image, b, vectors, correction = corrected(row)
    if (correction != control["correction"] or image.shape[:3] != ref.shape
            or not np.allclose(image.affine, ref.affine, atol=1e-4, rtol=0)):
        raise ValueError("Correction and baseline differ")
    anatomical = nib.load(root / control["t1"])
    verify_mm_grid(nib.load(row[2].with_suffix(".nii.gz")), image, ref, anatomical, b, vectors)
    path = root / "visits" / f"{j}.json"
    if not path.exists():
        data = individual_measurement(*_MODEL, anatomical, ref,
                                      control["b0_to_t1"], image, b, vectors)
        seal(path, dict(individual=data, t2_guided=control["t2_guided"], lock=sha, model=checkpoint))
    existing = json.loads(path.read_bytes())
    if existing["lock"] != sha or existing["model"] != checkpoint:
        raise ValueError("Stale visit output")
    print("Measured", j, flush=True)


def measure(root, previous, checkpoint, jobs, wait):
    if signature(root / "student.pt") != checkpoint:
        raise ValueError("Incorrect model digest")
    rows = panel(root, previous)
    (root / "visits").mkdir(mode=0o700, exist_ok=True)
    deadline = time.monotonic() + wait
    pending = dict(enumerate(rows))
    with ProcessPoolExecutor(jobs, initializer=init_model, initargs=(root, checkpoint)) as pool:
        while pending:
            ready = [j for j in pending if (root / "alignment" / str(j) / "control.json").exists()]
            if ready:
                list(pool.map(measure_visit, [(root, j, pending.pop(j), checkpoint) for j in ready]))
            elif time.monotonic() < deadline:
                time.sleep(8)
            else:
                raise ValueError("Incomplete alignment inputs")
    visits = [json.loads((root / "visits" / f"{j}.json").read_bytes()) for j in range(40)]
    verify_controls(root, visits)
    seal(root / "transfer-visits.json", visits)


def verify_controls(root, visits):
    checks = json.loads((root / "controls.json").read_bytes())
    if (len(visits) != 40 or [v["lock"] for v in visits] != checks or
            {v["model"] for v in visits} != {signature(root / "student.pt")}):
        raise ValueError("Panel changed after measurement")


def compare_centers(job):
    root, i, pair = job
    references = []
    for j, row in enumerate(pair, 2*i):
        base = root / "alignment" / str(j)
        ctl = base / "control.json"
        ref = base / "b0.nii.gz"
        if signature(ctl) != row["lock"] or signature(ref) != json.loads(ctl.read_bytes())["ref"]:
            raise ValueError("Modified DWI reference")
        references.append(nib.load(ref))
    points = [v["individual"].get("centers") for v in pair]
    if any(p is None for p in points):
        return [np.nan, np.nan]
    try:
        _, transform = rigid_alignment(*references)
        return centroid_distances(*points, transform)
    except (ValueError, RuntimeError):
        return [np.nan, np.nan]


def score(root, lock, anatomy_lock, jobs):
    path = root / "transfer-visits.json"
    anatomy = root / "reference-results.json"
    if signature(path) != lock or signature(anatomy) != anatomy_lock:
        raise ValueError("Unverified acquisition or reference results")
    visits = json.loads(path.read_bytes())
    verify_controls(root, visits)
    with ProcessPoolExecutor(jobs) as pool:
        distances = list(pool.map(compare_centers, [(root, i, visits[2*i:2*i+2]) for i in range(20)]))
    results = {}
    for key, start, end in (("all", 0, 20), ("original", 0, 11), ("extension", 11, 20)):
        selected = visits[2*start:2*end]
        results[key] = compare_placements(selected, distances[start:end])
    results["anatomical_gate"] = json.loads(anatomy.read_bytes())["passed"]
    results["passed"] = results["anatomical_gate"] and results["all"]["passed"]
    seal(root / "scanner-results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("stage", choices=["measure", "score"])
    parser.add_argument("--lock", required=True)
    parser.add_argument("--anatomy-lock")
    parser.add_argument("--jobs", default=1, type=int)
    parser.add_argument("--wait", default=0, type=int)
    args = parser.parse_args()
    if args.stage == "measure":
        measure(args.root, args.previous, args.lock, args.jobs, args.wait)
    else:
        score(args.root, args.lock, args.anatomy_lock, args.jobs)
