"""Evaluate T1 transfer and spatial sampling against locked individual manual references."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import compare_manual
from pie.imaging.nigra_evidence import segmentation_report, _summary
from pie.imaging.nigral_sampling import sampling_control
from train_nigral_transfer import PREDICTIONS
from validate_individual_nigra import cases, digest, read


def geometry_summary(rows):
    summary = {}
    for side in ("left", "right"):
        valid = [r[side] for r in rows if r is not None]
        item = dict(complete=len(valid), planned=len(rows), passed=False)
        if valid:
            mm = _summary([r["mm"] for r in valid])
            inside = _summary([r["containment"] for r in valid])
            item.update(mm=mm, containment=inside, passed=bool(len(valid) == len(rows) == 100
                        and mm["median"] <= 1 and inside["median"] >= .75))
        summary[side] = item
    summary["passed"] = all(summary[s]["passed"] for s in ("left", "right"))
    return summary


def score(root, source, lock):
    target = root / "student-predictions.npz"
    teacher = source / "predictions.npz"
    if digest(target) != lock or digest(teacher) != PREDICTIONS:
        raise ValueError("Prediction archive changed")
    records = cases(source, "val")
    outputs = {"individual": [], "prior": [], "teacher": []}
    geometry = {"individual": [], "teacher": []}
    with np.load(target, allow_pickle=False) as a, np.load(teacher, allow_pickle=False) as b:
        keys = [key for _, key in records]
        if (a["keys"].tolist() != keys or b["keys"].tolist() != keys
                or not np.array_equal(a["affines"], b["affines"])):
            raise ValueError("Prediction order or grid changed")
        student, old, prior, affines = a["masks"], b["individual"], b["prior"], b["affines"]
    with ZipFile(records[0][0]) as archive:
        for i, (_, key) in enumerate(records):
            truth = read(archive, key, "QSM_mask")
            for method, patch in (("individual", student[i]), ("prior", prior), ("teacher", old[i])):
                outputs[method].append(compare_manual(patch, truth, affines[i]))
                if method in geometry:
                    try:
                        control = sampling_control(patch, truth)
                    except ValueError:
                        control = None
                    geometry[method].append(control)
    teacher_rows = outputs.pop("teacher")
    original = segmentation_report(dict(individual=teacher_rows, prior=outputs["prior"]))
    report = segmentation_report(outputs)
    change = segmentation_report(dict(individual=outputs["individual"], prior=teacher_rows))["gain"]
    controls = {k: geometry_summary(rows) for k, rows in geometry.items()}
    seal(root / "reference-results.json", dict(
        anatomical=report, teacher=original["individual"]["bilateral"], change_vs_teacher=change,
        geometry=controls, passed=report["passed"] and controls["individual"]["passed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--lock", required=True)
    args = parser.parse_args()
    score(args.root, args.source, args.lock)
