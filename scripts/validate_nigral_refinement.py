"""Audit T1-only local registration against fixed baseline placements and repeat scans."""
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
from pie.imaging.nigral_agreement import _median
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.nigral_phase import align_phase, posterior_centers
from pie.imaging.nigral_placement import posterior_core, refine_t1
from pie.imaging.nigral_sampling import b0_to_source
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from pie.imaging.water_pairs import SEED, compare_measurements
from pie.imaging.water_support import score_visit
from prepare_paired_dwi import signature
from prepare_water_anatomy import shared_t1
from train_nigral_transfer import load_student
from validate_water_tensor import locked


def measure(a, image, template, prediction, tx):
    patch, reg, similarity = prediction
    grid, affine = a["mean"], a["affine"]
    masks, qc = posterior_core(patch, template.affine, grid.shape, affine, b0_to_source(reg, tx))
    selected = masks["full"] > 0
    inside = float(_b0_brain(grid)[selected].mean())
    atlas = nib.affines.apply_affine(affine, a["atlas_coords"])
    centers = np.stack([atlas[a["atlas_side"] == k].mean(0) for k in (1, 2)])
    result = dict(inside=inside, similarity=similarity, accepted=inside >= .95, means={},
                  distance=float(np.linalg.norm(np.asarray(qc["centers"]) - centers, axis=1).mean()))
    if result["accepted"]:
        values = signal_reader(image)(selected)
        scores, _ = score_visit(values, a["b"], a["v"], masks["full"][selected] % 10, a["refs"],
                                a["schedule"], withhold=True, benchmark=False,
                                masks={k: v[selected] > 0 for k, v in masks.items()})
        result["means"] = {k: m.get("weaker", {}).get("mean") for k, m in scores["arms"].items()}
    return result, np.argwhere(selected)


def person(task):
    import torch

    root, study, student, path, j, meta, locks, old, sidecars = task
    if path is None:
        return [None, None]
    torch.set_num_threads(1)
    model, template = study_student(load_student(student, WEIGHTS))
    anatomy = nib.load(path)
    original = aligned_prediction(model, template, anatomy)
    if sidecars:
        centers = posterior_centers(original[0], template.affine, original[1])
        local = original
    else:
        local, info = refinement(template, anatomy, original, model)
    result = []
    for i in (j, j+1):
        a = root / "baseline" / f"{i}.npz"
        folder = study / "rigid" / str(i)
        record = folder / "record.json"
        image = folder / "processed.nii"
        if (signature(a) != meta[i]["digest"] or signature(path) != meta[i]["qc"]["t1"]
                or signature(record) != locks[i]
                or signature(image) != json.loads(record.read_bytes())["image"]):
            raise ValueError("Source or registration changed")
        with np.load(a, allow_pickle=False) as source:
            base = nib.Nifti1Image(source["mean"], source["affine"])
            aligned, tx = rigid_alignment(base, anatomy)
            control, points = measure(source, nib.load(image), template, original, tx)
            prior = old[i]["original"]
            if (any(prior[k] != control[k] for k in ("accepted", "inside", "distance"))
                    or prior["mean"] != control["means"].get("full")
                    or (control["accepted"] and not np.array_equal(points, source["coords"]))):
                raise ValueError("Original placement or measurement changed")
            if sidecars:
                tx, info = align_phase(base, aligned, tx, centers, sidecars[i])
            if local is None:
                candidate = dict(accepted=False, inside=None, distance=None, means={}, issue="similarity")
            else:
                candidate, _ = measure(source, nib.load(image), template, local, tx)
            result.append(dict(original=control, refined=candidate, registration=info))
    return result


def refinement(template, anatomy, original, model):
    refined, info = refine_t1(template, anatomy, original[1])
    try:
        local = aligned_prediction(model, template, anatomy, ref_to_t1=refined)
    except ValueError as exc:
        if str(exc) != "Poor central T1 agreement":
            raise
        local = None
    return local, info


def report(rows, *, phase=False):
    def values(name, key):
        return np.array([row[name][key] if row else None for row in rows], float).reshape(-1, 2)

    def fractions(name, key):
        return np.array([row[name]["means"].get(key) if row else None for row in rows], float).reshape(-1, 2)

    result = dict(planned=len(rows), linked=sum(bool(v) for v in rows))
    for branch in ("original", "refined"):
        counts = values(branch, "accepted")
        section = dict(accepted=int(np.nansum(counts)), pairs=int((counts == 1).all(1).sum()))
        for key in ("inside", "distance"):
            x = values(branch, key).mean(1)
            section[key] = _median(x, SEED)
            section[key+"_change"] = _median(x-values("original", key).mean(1), SEED)
        for key in ("full", "fixed", "core"):
            section[key] = compare_measurements(fractions(branch, key), fractions("original", key))
        result[branch] = section
    reg = [row["registration"] for row in rows[::1 if phase else 2] if row]
    result["at_limit"] = sum(v["at_limit"] for v in reg)
    shifts = np.array([np.linalg.norm(v["offset_mm"]) for v in reg])
    result["shift_mm"] = _median(shifts.reshape(-1, 2).mean(1) if phase else shifts, SEED)
    ci = result["refined"]["inside_change"]["ci"]
    result["improvement"] = bool(ci and ci[0] > 0 and result["refined"]["accepted"] > result["original"]["accepted"])
    return result


def run(out, root, study, student, jobs, phase=False):
    inputs, prior = root / "prepared_baseline.json", root / "placement_records.json"
    if (signature(inputs) != "a525d0d76c75fa44af2cf974ee0abf391356c9c474f75c66e8040977d3598bd1"
            or signature(prior) != "5e4433899bc09b4b20e68317abceaf1b16e1c1d83db915e102463db039c0d5d5"):
        raise ValueError("Changed panel")
    meta, old = [json.loads(f.read_bytes()) for f in (inputs, prior)]
    locks = locked(study / "rigid.json")
    scans = collect(study, jobs)
    paths = shared_t1(root, study, scans)
    sidecars = [json.loads(s.with_suffix(".json").read_bytes()) for s in scans] if phase else None
    tasks = [(root, study, student, paths[i], i, meta, locks, old, sidecars) for i in range(0, 14, 2)]
    rows = []
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    with ProcessPoolExecutor(jobs) as pool:
        for pair in pool.map(person, tasks):
            rows.extend(pair)
            print(len(rows), "of 14", flush=True)
    tag = "phase" if phase else "refinement"
    seal(out / f"{tag}_records.json", rows)
    seal(out / f"{tag}.json", report(rows, phase=phase))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "root", "study", "student"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--phase", action="store_true")
    run(**vars(p.parse_args()))
