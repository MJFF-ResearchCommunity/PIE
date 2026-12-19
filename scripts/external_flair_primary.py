"""Locked Emory 49-case validation. No label paths in the prediction command.

Supply a custodian manifest and separately held binary references as described
in documentation/external_imaging_run.md. Leave the label directory unmounted
until the predictions.json digest has been recorded independently.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import warnings

import nibabel as nib
import numpy as np
import pandas as pd

from analyse_flair_wmh import mask_metrics
from apply_wmh_boundary import apply
from external_pilots import digest, get_masks
from pie.imaging import fastsurfer as fs
from pie.stats.agreement import icc21

SEED = 20261218
VENDORS = {"GE": 23, "Siemens": 26}
ARMS = ["seed", "candidate"]
GATES = {"candidate_dice": .70, "candidate_icc": .85, "delta_dice": 0., "delta_icc": 0.}


def verify_manifest(path, lock):
    if digest(path) != lock:
        raise ValueError("Manifest changed")
    info = json.loads(path.read_text())
    for field in ["independent_of_pie", "independent_of_training", "manual_reference_verified",
                  "published_split_verified", "native_inputs_verified"]:
        if info.get(field) is not True:
            raise ValueError("Missing independent verification of " + field)
    if info.get("release") != "10.5281/zenodo.18339994" or not info.get("provenance_record"):
        raise ValueError("Release or provenance missing")
    d = pd.DataFrame(info["cases"])
    if d.vendor.value_counts().to_dict() != VENDORS or len(d) != 49 or set(d.split) != {"test"}:
        raise ValueError("Expected published test panel only")
    if not all(isinstance(i, str) and re.fullmatch("[A-Za-z0-9_-]+", i) for i in d.case):
        raise ValueError("Case codes required")
    for key in ["case", "t1_sha256", "flair_sha256"]:
        if d[key].nunique() != 49:
            raise ValueError("Missing or duplicate case or image")
    if not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
               for k in ["t1_sha256", "flair_sha256", "label_sha256"] for x in d[k]):
        raise ValueError("Invalid release checksums")
    return d.sort_values("case").reset_index(drop=True)


def images(folder, row):
    t1 = folder / "scans" / (row.case + "_T1w.nii.gz")
    flair = folder / "scans" / (row.case + "_FLAIR.nii.gz")
    if digest(t1) != row.t1_sha256 or digest(flair) != row.flair_sha256:
        raise ValueError("Changed source image")
    return t1, flair


def predict(folder, data, lock):
    if platform.machine().lower() not in ("amd64", "x86_64") or version("truenet") != "2.0.2":
        raise RuntimeError("Requires original x86-64 deployment and TrUE-Net 2.0.2")
    record = folder / "predictions.json"
    if record.exists() or (folder / "masks").exists() or (folder / "fs").exists():
        raise FileExistsError("Fresh prediction directory required")
    for row in data.itertuples():
        images(folder, row)
    results = {}
    for row in data.itertuples():
        sid = row.case
        out = folder / "masks" / sid
        t1, flair = images(folder, row)
        try:
            sd = folder / "fs"
            fs.segment(t1, sd, sid, threads=2)
            if not fs.complete_segmentation(sd, sid):
                raise RuntimeError("Incomplete FastSurfer")
            fs.finish_stats(sd, sid, threads=2)
            apply(flair, out, fastsurfer=sd / sid)
            get_masks(folder, sid)
            results[sid] = {k: digest(out / (k + ".nii.gz")) for k in ARMS}
        except (RuntimeError, ValueError, OSError, nib.filebasedimages.ImageFileError) as exc:
            results[sid] = {"failure": type(exc).__name__}
            print(sid, "technical failure", repr(exc))
    with record.open("x") as f:
        json.dump({"manifest": lock, "architecture": platform.machine(), "predictions": results}, f, indent=2)
    print("Lock this SHA256 before releasing references", digest(record))


def scored_case(ref, seed, candidate, vox):
    """The failure indicator is shared. A failed case never contributes a successful-pair volume."""
    if not np.isin(ref, (0, 1)).all() or ref.ndim != 3 or not np.isfinite(vox) or vox <= 0:
        raise ValueError("Invalid label or geometry")
    failed = seed is None
    if failed != (candidate is None):
        raise ValueError("Unpaired masks")
    if not failed:
        for m in (seed, candidate):
            if m.shape != ref.shape or not np.isin(m, (0, 1)).all():
                raise ValueError("Invalid mask")
        if np.any(seed > candidate):
            raise ValueError("Non-nested masks")
    ml = vox / 1000
    d = {"ok": not failed, "ref": float(np.count_nonzero(ref) * ml)}
    for key, x in zip(ARMS, [seed, candidate]):
        if failed:
            x = np.zeros_like(ref)
        metrics = mask_metrics(ref, x, vox)
        d[key] = metrics["vol_pred_mm3"] / 1000 if not failed else np.nan
        for k in ("dice", "lesion_recall", "lesion_f1"):
            d[key + "_" + k] = metrics[k] if d["ref"] else np.nan
    d["added_fp_ml"] = float(np.sum((candidate > seed) & (ref == 0)) * ml) if not failed else np.nan
    return d


def icc(x, y):
    paired = np.column_stack([x, y])
    if len(x) < 3 or not np.isfinite(paired).all() or np.ptp(paired) == 0:
        return np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return icc21(paired)


def describe(d):
    pos = d[d.ref > 0]
    good = d[d.ok]
    neg = good[good.ref == 0]
    res = {"n": len(d), "success": len(good), "positive": len(pos), "negative": len(d)-len(pos),
           "negative_scored": len(neg), "added_fp_ml_mean": good.added_fp_ml.mean(),
           "added_fp_ml_total": good.added_fp_ml.sum(min_count=1)}
    for key in ARMS:
        diff = good[key] - good.ref
        bias, sd = diff.mean(), diff.std(ddof=1)
        res[key] = {"median_dice": pos[key + "_dice"].median(), "icc": icc(good[key], good.ref),
                    "icc_zero_if_failure": icc(d[key].fillna(0.), d.ref),
                    "bias_ml": bias, "limits_ml": [bias-1.96*sd, bias+1.96*sd],
                    "mean_lesion_recall": pos[key + "_lesion_recall"].mean(),
                    "mean_lesion_f1": pos[key + "_lesion_f1"].mean(),
                    "negative_fp_count": int((neg[key] > 0).sum()), "negative_mean_fp_ml": neg[key].mean()}
    return res


def draws(d, b):
    rng = np.random.default_rng(SEED)
    idx = np.column_stack([rng.choice(g, size=(b, len(g))) for g in d.groupby("vendor").indices.values()])
    stat = {}
    ref, ok = d.ref.to_numpy(), d.ok.to_numpy()
    for name in ARMS:
        metric = d[name + "_dice"].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stat[name + "_dice"] = np.nanmedian(metric[idx], axis=1)
        pred = d[name].to_numpy()
        stat[name + "_icc"] = np.array([icc(pred[i[ok[i]]], ref[i[ok[i]]]) for i in idx])
    for suffix in ["_dice", "_icc"]:
        stat["delta" + suffix] = stat["candidate" + suffix] - stat["seed" + suffix]
    return stat


def summarise(d, b=10000):
    if len(d) != 49 or d.vendor.value_counts().to_dict() != VENDORS or d.case.nunique() != 49:
        raise ValueError("Wrong test set")
    overall = describe(d)
    intervals = {}
    for name, x in draws(d, b).items():
        keep = x[np.isfinite(x)]
        intervals[name] = {"valid": len(keep), "ci95": np.percentile(keep, [2.5, 97.5]).tolist()
                           if len(keep) >= .95 * b else [None, None]}
    passed = {k: item["ci95"][0] is not None and item["ci95"][0] > GATES[k]
              for k, item in intervals.items() if k in GATES}
    return {"expected": 49, "draws": b, "overall": overall,
            "vendor": {v: describe(g) for v, g in d.groupby("vendor")},
            "differences": {k: overall["candidate"][k] - overall["seed"][k] for k in ["median_dice", "icc"]},
            "intervals": intervals, "gates": passed,
            "passes_numeric_criteria": bool(b == 10000 and d.ok.all() and all(passed.values()))}


def score(folder, data, lock, labels, prediction_sha):
    record = folder / "predictions.json"
    if digest(record) != prediction_sha:
        raise ValueError("Changed predictions")
    meta = json.loads(record.read_text())
    if meta["architecture"].lower() not in ("amd64", "x86_64") or meta["manifest"] != lock:
        raise ValueError("Invalid prediction provenance")
    if set(meta["predictions"]) != set(data.case):
        raise ValueError("Incomplete case inventory")
    rows = []
    for row in data.itertuples():
        sid = row.case
        raw = nib.load(images(folder, row)[1])
        def load_grid(path, expected):
            if digest(path) != expected:
                raise ValueError("Checksum mismatch")
            img = nib.load(path)
            if (img.shape != raw.shape or img.header.get_xyzt_units()[0] != "mm"
                    or not np.allclose(img.affine, raw.affine, atol=.001, rtol=0)):
                raise ValueError("Incompatible native grid")
            return np.asarray(img.dataobj)
        truth = load_grid(labels / (sid + ".nii.gz"), row.label_sha256)
        pred = meta["predictions"][sid]
        ms = ([None, None] if "failure" in pred else
              [load_grid(folder / "masks" / sid / (k + ".nii.gz"), pred[k]) for k in ARMS])
        rows.append(dict(case=sid, vendor=row.vendor, **scored_case(truth, *ms, float(np.prod(raw.header.get_zooms())))))
    return summarise(pd.DataFrame(rows))


def cleaned(x):
    if isinstance(x, dict):
        return {k: cleaned(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cleaned(z) for z in x]
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["predict", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("manifest_sha256")
    p.add_argument("--labels", type=Path)
    p.add_argument("--prediction-sha256")
    a = p.parse_args()
    table = verify_manifest(a.folder / "manifest.json", a.manifest_sha256)
    if a.operation == "predict":
        if a.labels or a.prediction_sha256:
            p.error("Keep labels concealed")
        predict(a.folder, table, a.manifest_sha256)
    else:
        if not a.labels or not a.prediction_sha256:
            p.error("Missing labels or prediction digest")
        print(json.dumps(cleaned(score(a.folder, table, a.manifest_sha256, a.labels, a.prediction_sha256)),
                         indent=2, allow_nan=False))
