"""Reevaluate locked original and dual support on new visits and recovered anatomy."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.dwi_support import extract_brain
from pie.imaging.nigral_repeats import paired_support, prepare_sample, score_sample
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from prepare_later_dwi import roster, structural_key
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_water_tensor import locked


def predict(model, reference, path, fsl, scratch):
    anatomical = nib.load(path)
    patch, tx, _ = aligned_prediction(model, reference, anatomical)
    mask = extract_brain(anatomical, fsl, structural=True, scratch=scratch)
    return dict(patch=patch, reference=reference, reference_to_t1=tx, anatomy=anatomical,
                structural_mask=mask, fsl_dir=fsl, scratch=scratch)


def visit(directory, index, key, expected, inputs):
    root = directory / "rigid" / str(index)
    record = checked(root / "record.json", expected)
    source = directory / key
    if (signature(source) != record["inputs"]["source"]
            or signature(root / "processed.nii") != record["image"]
            or signature(root / "directions.txt") != record["vectors"]):
        raise ValueError("Changed raw or aligned scan")
    schedule = np.loadtxt(source.with_suffix(".bval"))
    keep = np.flatnonzero(schedule != 250)
    vectors = np.loadtxt(root / "directions.txt")
    return prepare_sample(nib.load(root / "processed.nii"), schedule, keep, vectors, **inputs)


def reject(issue):
    return dict(original=False, dual=False, issue=issue, reasons=[issue], mean=None, heldout=None)


def summarize(rows):
    if len(rows) != 16:
        raise ValueError("Expected 14 later visits and two previously unlinked baseline scans")
    summary = paired_support(rows[:14], required_gains=4)
    stats = [r for r in rows[:14] if "total" in r]
    summary.update(total_voxels=sum(sum(r["total"]) for r in stats),
                   valid_voxels=sum(sum(r["valid"]) for r in stats),
                   profile_missing=sum(r["signal"]["unusable"] for r in stats))
    extra = rows[14:]
    recovery = dict(covered=sum(r["dual"] for r in extra), original=sum(r["original"] for r in extra),
                    measurable=sum(r["dual"] and r["mean"] is not None for r in extra),
                    issues=dict(Counter(r["issue"] for r in extra if r["issue"])))
    return dict(later=summary, structural_recovery=recovery)


def run(out, baseline, anatomy, student, fsl, replay=False):
    import torch

    torch.set_num_threads(1)
    folder = out / "later"
    folder.mkdir(exist_ok=True)
    path = out / "later_samples.json"
    files, visits, original = roster(baseline)
    old = locked(baseline / "rigid.json")
    previous = checked(anatomy / "prepared_baseline.json", "a525d0d76c75fa44af2cf974ee0abf391356c9c474f75c66e8040977d3598bd1")
    prepared = json.loads((out / "later_sources.json").read_bytes())
    aligned = json.loads((out / "later_rigid.json").read_bytes())
    if len(prepared) != 14 or len(aligned) != 14 or not all(v["fallback"] for v in prepared[12:]):
        raise ValueError("Incorrect follow-up roster")
    if any(r["qc"].get("t1") for r in previous[12:]):
        raise ValueError("Unexpected prior anatomy")
    if not replay:
        model, reference = study_student(load_student(student, WEIGHTS))
        records = []
        for i in range(0, 14, 2):
            who = visits[i][0].split("/")[1]
            key = structural_key(who, files)
            t1 = (anatomy if (anatomy / key).is_file() else out) / key
            if (not all(r["structural"] == signature(t1) for r in prepared[i:i+2])
                    or i < 12 and signature(t1) != previous[i]["qc"]["t1"]):
                raise ValueError("Inconsistent structural reference")
            try:
                inputs = predict(model, reference, t1, fsl, out)
            except (ValueError, RuntimeError) as exc:
                print("Structural failure", str(exc)[:120], flush=True)
                inputs = None
            for j in range(i, i+(4 if i == 12 else 2)):
                folder_for_visit, group, position, lock = (
                    (out, visits[j], j, aligned[j]) if j < 14
                    else (baseline, original[j-2], j-2, old[j-2]))
                if group[0].split("/")[1] != who:
                    raise ValueError("Anatomical link crossed participants")
                if inputs is None:
                    records.append(dict(issue="structural"))
                    continue
                try:
                    data = visit(folder_for_visit, position, group[0], lock, inputs)
                except RuntimeError as exc:
                    print("Registration failure", str(exc)[:120], flush=True)
                    records.append(dict(issue="registration"))
                else:
                    records.append(dict(digest=store(folder / f"{j}.npz", data)))
                    del data
                print("Prepared", len(records), "of 16", flush=True)
            del inputs
            gc.collect()
        seal(path, records)
    records = json.loads(path.read_bytes())
    results = []
    for j, record in enumerate(records):
        if "issue" in record:
            results.append(reject(record["issue"]))
            continue
        sample = folder / f"{j}.npz"
        if signature(sample) != record["digest"]:
            raise ValueError("Sample changed")
        with np.load(sample, allow_pickle=False) as a:
            results.append(score_sample(a))
    seal(out / "later_records.json", results)
    seal(out / "later.json", summarize(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "baseline", "anatomy", "student", "fsl"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
