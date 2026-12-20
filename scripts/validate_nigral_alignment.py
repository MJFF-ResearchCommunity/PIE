"""Measure three independent placement paths, then compare locked scanner pairs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import gradients, templates, uncompressed
from pie.imaging.diffusion_repeats import signal_reader
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_alignment import (
    centroid_distances, manual_overlap, posterior_estimate, project_nigra, rigid_alignment,
)
from pie.imaging.repeat_diffusion import repeat_gradients
from pie.imaging.water_agreement import _median_interval
from prepare_paired_dwi import records, signature

PD = {"PD25-atlas-mask-1mm.nii.gz": "fd7d709d3c5a23126092b945eae8131b9363a405da7d8510924904ba5143ae8d",
      "PD25-T2star-template-1mm.nii.gz": "cdf8b43004011d72b884d1ba099b699de5f204cc1a92eb58084fd35b22f96310",
      "PD25-subcortical-1mm.nii.gz": "3ee19e8c166551620f4a612e5c10486fdb295f98aa038f350a2054be0ded617b"}
SEED = 20261220


def pd_input(root, name):
    path = root / name
    if signature(path) != PD[name]:
        raise ValueError("Changed independent template")
    return nib.load(path)


def refs(root):
    templates(root)
    return nib.load(root / "T2w.nii.gz"), nib.load(root / "desc-brain_mask.nii.gz")


def control(root, evaluate):
    output = root / "prediction.nii.gz"
    lock = root / "prediction.json"
    if evaluate:
        info = json.loads(lock.read_text())
        if signature(output) != info["digest"]:
            raise ValueError("Changed prediction")
        ref = pd_input(root, "PD25-subcortical-1mm.nii.gz")
        stats = manual_overlap(nib.load(output), ref, (3, 4))
        seal(root / "manual.json", dict(stats, brain_dice=info["dice"]))
    else:
        reference = pd_input(root, "PD25-T2star-template-1mm.nii.gz")
        mask = pd_input(root, "PD25-atlas-mask-1mm.nii.gz")
        if not np.allclose(mask.affine, reference.affine, atol=1e-4):
            raise ValueError("PD25 geometry")
        labels, qc = project_nigra(reference, np.asarray(mask.dataobj) > 0, *refs(root))
        if output.exists():
            saved = nib.load(output)
            if not (np.array_equal(saved.dataobj, labels) and np.allclose(saved.affine, reference.affine)):
                raise ValueError("Different placement on repeat")
        else:
            nib.save(nib.Nifti1Image(labels.astype(np.int16), reference.affine), output)
        seal(lock, dict(dice=qc["dice"], digest=signature(output)))


def baseline(image, b):
    a = signal_reader(image)((Ellipsis, np.flatnonzero(b == 0))).mean(-1, dtype=np.float32)
    if not np.isfinite(a).all() or np.ptp(a) <= 0:
        raise ValueError("Invalid baseline")
    return nib.Nifti1Image(a, image.affine)


def arm(image, b, v, reference, atlas, structural=None):
    mask = _b0_brain(np.asarray(reference.dataobj))
    try:
        labels, qc = project_nigra(reference, mask, *atlas, structural=structural)
    except (ValueError, RuntimeError) as exc:
        return dict(issue="placement", error=type(exc).__name__, value=None)
    result = posterior_estimate(image, b, v, labels)
    return dict(qc, **result, issue="coverage" if result["value"] is None else "")


def visit(row, atlas):
    root, i, ap, _, t2 = row
    folder = root / "corrected" / str(i)
    motion = json.loads((folder / "movement.json").read_text())
    if signature(folder / "aligned.nii") != motion["digest"]:
        raise ValueError("Corrected image changed")
    prefix = ap.with_suffix("")
    with uncompressed(root, prefix) as raw:
        b, v, _ = repeat_gradients(raw.shape, *gradients(prefix), nominal=True)
        a = arm(raw, b, v, baseline(raw, b), atlas)
    fixed = nib.load(folder / "aligned.nii")
    vectors = np.asarray(motion["bvecs"])
    if not (motion["topup"] and motion["bvecs_rotated"] and not motion["eddy"]):
        raise ValueError("Incorrect preprocessing path")
    ref = baseline(fixed, b)
    direct = arm(fixed, b, vectors, ref, atlas)
    guided = arm(fixed, b, vectors, ref, atlas, nib.load(t2))
    refpath = folder / "reference.nii.gz"
    if refpath.exists():
        old = nib.load(refpath)
        if not np.array_equal(old.dataobj, ref.dataobj) or not np.allclose(old.affine, ref.affine):
            raise ValueError("Changed baseline")
    else:
        nib.save(ref, refpath)
    return dict(A=a, B=direct, C=guided, resets=motion["zero_direction_resets"],
                rotation=motion["rotation_deg_max"], reference_sha256=signature(refpath))


def measure(root, *, pending=False):
    atlas = refs(root)
    batch = records(root)
    rows = []
    for row in batch:
        i = row[1]
        folder = root / "corrected" / str(i)
        report = folder / "estimates.json"
        if pending and not (folder / "movement.json").is_file():
            continue
        if not report.exists():
            seal(report, visit(row, atlas))
        rows.append(json.loads(report.read_text()))
        print(i, "measured", flush=True)
    if len(rows) == 22:
        seal(root / "scanner-visits.json", rows)
    elif not pending:
        raise ValueError("Incomplete scanner panel")


def summary(x):
    valid = np.isfinite(x)
    return dict(_median_interval(x[valid], SEED), complete=int(valid.sum()), planned=len(x))


def result_tables(rows, distances):
    if len(rows) != 22 or np.shape(distances) != (11, 2):
        raise ValueError("Unexpected assessment panel")
    result = dict(regions={}, stability={}, contrasts={}, scans=len(rows),
                  direction_resets=sum(r["resets"] for r in rows),
                  median_max_rotation=float(np.median([r["rotation"] for r in rows])))
    values = {}
    for name in "ABC":
        arm_rows = [r[name] for r in rows]
        vals = np.array([a["value"] for a in arm_rows], float).reshape(-1, 2)
        if np.any((vals < 0) | (vals > 1)):
            raise ValueError("Bad fraction")
        delta = (vals[:, 1] - vals[:, 0]) * 100.
        values[name] = np.abs(delta)
        stats = summary(values[name])
        stats.update(signed=float(np.nanmean(delta)) if stats["complete"] else None,
                     failures=dict(Counter(a["issue"] for a in arm_rows if a["issue"])),
                     voxel_counts=dict(sum((Counter(a.get("reasons", {})) for a in arm_rows), Counter())),
                     passed=stats["complete"] == 11 and stats["median"] <= 3 and stats["ci"][1] <= 5)
        result["regions"][name] = stats
    for x, y in ("CA", "BA", "CB"):
        stats = summary(values[x] - values[y])
        result["contrasts"][x + "-" + y] = dict(stats, improved=stats["complete"] == 11
                                                  and stats["ci"][1] < 0)
    direct, guided = np.asarray(distances).T
    for name, vector in (("B", direct), ("C", guided), ("C-B", guided - direct)):
        stats = summary(vector)
        if name == "C-B":
            stats.update(improved=stats["complete"] == 11 and stats["ci"][1] < 0)
        else:
            stats.update(passed=stats["complete"] == 11 and stats["median"] <= 2.5)
        result["stability"][name] = stats
    return result


def coverage_audit(rows):
    """Post hoc descriptive counts. Preserve both scanner denominators."""
    if len(rows) != 22:
        raise ValueError("Expected eleven complete scanner assignments")
    result = {}
    for i, scanner in enumerate(("NOT1ACH001", "NOT2ING001")):
        result[scanner] = {}
        for method in "ABC":
            visits = [r[method] for r in rows[i::2]]
            counts = sum((Counter(v.get("reasons", {})) for v in visits), Counter())
            result[scanner][method] = dict(available=sum(v["value"] is not None for v in visits),
                                           planned=len(visits), voxels=dict(counts))
    return result


def evaluate(root, digest):
    path = root / "scanner-visits.json"
    if signature(path) != digest:
        raise ValueError("Use the frozen visit digest")
    rows = json.loads(path.read_text())
    distances = np.full((11, 2), np.nan)
    for i in range(11):
        refs = []
        for k in (2*i, 2*i+1):
            ref = root / "corrected" / str(k) / "reference.nii.gz"
            if signature(ref) != rows[k]["reference_sha256"]:
                raise ValueError("Changed alignment reference")
            refs.append(nib.load(ref))
        try:
            _, transform = rigid_alignment(*refs)
        except (ValueError, RuntimeError):
            continue
        for j, name in enumerate("BC"):
            pair = [rows[k][name].get("centers") for k in (2*i, 2*i+1)]
            if None not in pair:
                distances[i, j] = np.mean(centroid_distances(*pair, transform))
    results = result_tables(rows, distances)
    manual = json.loads((root / "manual.json").read_text())
    results["passed"] = (results["regions"]["C"]["passed"] and results["stability"]["C"]["passed"]
                         and manual["passed"])
    seal(root / "scanner-results.json", results)
    seal(root / "coverage.json", coverage_audit(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["predict", "manual", "measure", "score"])
    parser.add_argument("--pending", action="store_true")
    parser.add_argument("--lock")
    args = parser.parse_args()
    if args.stage == "score":
        evaluate(args.root, args.lock)
    elif args.stage == "measure":
        measure(args.root, pending=args.pending)
    else:
        control(args.root, args.stage == "manual")
