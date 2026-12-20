"""Run the locked follow-up of reference-free 2D motion review.

Use separate measure, predict and score invocations. Provide the preceding
record's digest at each transition, after saving it outside the input folder.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from calibrate_clinical_motion import checked, clinical_ratings, groups, threshold_description
from collect_icv_repeats import seal
from pie.imaging.clinical_t1 import paired_transfer_summary
from pie.imaging.motion_artifacts import artifact_features, fit_artifact_review
from pie.imaging.motion_calibration import fit_slice_review, slice_set_features

SELECTION = "4392ee02b0580379cf537eaebdc99d6613b85b3d4ba8f0624662a4c1a0277e6a"
PRIOR = "8e9257480015a4364b204326202fc3a115f4551a936704a45c8d1bd433d88e74"
PRIOR_FILES = "8d6848f20d64839bf15bef1a927926f1adb33546f3fdf20f825bd3935c354b07"
GRADES = "ad93a7b697d5df9c63b00d45aaab55e8cd1c52278708b0d42050fb231c7799d9"
PANELS = {"T1ce": (144, 60, 21), "T2w": (60, 46, 64), "FLAIR": (60, 46, 76)}
METHODS = {"candidate": fit_artifact_review, "comparator": fit_slice_review}


def inventory(old, root):
    prior = json.loads(checked(old / "selection.json", PRIOR))
    new = json.loads(checked(root / "selection.json", SELECTION))
    previous_ids = {row["filename"].split("/")[2] for row in prior.values()}
    if previous_ids.intersection(row["filename"].split("/")[2] for row in new.values()):
        raise ValueError("Overlap with previous release selection")
    for row in prior.values():
        row.update(seq="T1ce", split="calibration" if row["split"] == "calibration" else "fit")
    if set(prior) & set(new):
        raise ValueError("Duplicate image key")
    return prior, new


def _extract(task):
    tag, files = task
    for path, digest in files:
        checked(path, digest)
    paths = [path for path, _ in files]
    new, ids = artifact_features(paths)
    base, other_ids = slice_set_features(paths)
    if ids != other_ids:
        raise ValueError("Mismatched inputs")
    return tag, {"candidate": new, "comparator": base}, ids


def measure(old, root, file_digest, jobs):
    prior, new = inventory(old, root)
    tasks = []
    for directory, rows, digest in ((old, prior, PRIOR_FILES), (root, new, file_digest)):
        files = json.loads(checked(directory / "files.json", digest))
        if set(files) != set(rows):
            raise ValueError("Incomplete source")
        for tag, keys in groups(rows).items():
            tasks.append((tag, [(directory / "slices" / (k + ".nii.gz"), files[k]) for k in keys]))
    features, seen = {}, set()
    with ProcessPoolExecutor(jobs) as pool:
        for tag, values, ids in pool.map(_extract, tasks):
            if tag in features or seen.intersection(ids):
                raise ValueError("Repeated acquisition or image content")
            seen.update(ids)
            features[tag] = values
            if len(features) % 100 == 0:
                print("Acquisitions measured", len(features), flush=True)
    if len(features) != 1154 or len(seen) != 7910:
        raise ValueError("Unexpected number of acquisitions or slices")
    seal(root / "features.json", features)


def partition(rows):
    data = []
    for tag, keys in groups(rows).items():
        entry = rows[keys[0]]
        if len({rows[k]["seq"] for k in keys}) != 1:
            raise ValueError("Mixed acquisition")
        data.append(dict(tag=tag, person=entry["person"], seq=entry["seq"],
                         split=entry["split"], role=None if entry["split"] == "test" else entry["role"]))
    frame = pd.DataFrame(data).set_index("tag").sort_index()
    counts = frame.groupby(["seq", "split", "person"]).size()
    if not counts.eq(2).all() or counts.index.get_level_values("person").has_duplicates:
        raise ValueError("Each participant must belong to a single panel and partition")
    expected = {(seq, part): 2*n for seq, sizes in PANELS.items()
                for part, n in zip(("fit", "calibration", "test"), sizes)}
    if frame.groupby(["seq", "split"]).size().to_dict() != expected:
        raise ValueError("Changed clinical partitions")
    return frame


def predict(frame, features):
    """Use only the defined features. A model has no access to partner identities."""
    if set(frame.index) != set(features) or frame.loc[frame.split == "test", "role"].notna().any():
        raise ValueError("Incomplete features or visible test roles")
    locks, predictions = {}, {}
    for seq, panel in frame.groupby("seq"):
        fit = panel.loc[panel.split == "fit"]
        cal = panel.loc[(panel.split == "calibration") & (panel.role == 0)]
        test = panel.loc[panel.split == "test"]
        if len(cal) != PANELS[seq][1]:
            raise ValueError("Incomplete calibration data")
        locks[seq] = {}
        for method, trainer in METHODS.items():
            protocol = "Ma-v2/2D/" + ("T1w-to-T1ce" if seq == "T1ce" else seq) + "/" + method
            x = pd.DataFrame.from_dict({k: features[k][method] for k in panel.index}, orient="index")
            model = trainer(x.loc[fit.index], fit.person, fit.role, protocol=protocol)
            rule = model.calibrate(x.loc[cal.index], cal.person)
            locks[seq][method] = dict(threshold=threshold_description(rule),
                                      model_sha256=sha256(pickle.dumps(model.estimator, protocol=5)).hexdigest())
            scores = model.score(x.loc[test.index], test.person, protocol=protocol)
            flags = rule.apply(scores, test.person, protocol=protocol)
            for key, score, flag in zip(test.index, scores, flags):
                predictions.setdefault(key, {})[method] = {"score": float(score), "flag": int(flag)}
    return locks, predictions


def paired_auc_difference(frame):
    """Bootstrap the paired difference, sharing one multiplicity per patient."""
    def kernel(method):
        mat = frame.pivot(index="sub", columns="motion", values=method).sort_index()
        ref, case = mat[[0, 1]].to_numpy(dtype=float).T
        return (case[:, None] > ref).astype(float) + .5 * (case[:, None] == ref)
    delta = kernel("candidate") - kernel("comparator")
    n = len(delta)
    draws = np.random.default_rng(20261222).integers(0, n, (10000, n))
    weights = np.zeros_like(draws, dtype=float)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1.)
    diff = ((weights @ delta) * weights).sum(axis=1) / (n*n)
    return dict(estimate=float(delta.mean()), ci95=np.percentile(diff, [2.5, 97.5]).tolist())


def score(rows, predictions, grades):
    records = []
    for tag, keys in groups(rows).items():
        item = rows[keys[0]]
        if item["split"] != "test":
            continue
        levels = [grades.get(Path(rows[k]["filename"]).name.removesuffix(".nii.gz")) for k in keys]
        grade = "unknown" if None in levels else str(max(levels))
        records.append(dict(tag=tag, sub=item["person"], motion=item["role"], seq=item["seq"], grade=grade))
    frame = pd.DataFrame(records).set_index("tag")
    if set(frame.index) != set(predictions):
        raise ValueError("Changed prediction list")
    results = {}
    for seq, panel in frame.groupby("seq"):
        report = {}
        paired = panel.copy()
        for method in METHODS:
            s = np.array([predictions[k][method]["score"] for k in panel.index])
            flags = np.array([predictions[k][method]["flag"] for k in panel.index])
            paired[method] = s
            evaluated = panel.assign(audit_score=s, audit_flag=flags)
            summary = paired_transfer_summary(evaluated, expected=PANELS[seq][2])
            if summary["missing_scans"]:
                raise ValueError("Incomplete scores")
            summary["grades"] = {
                f"{int(role)}_{grade}": dict(n=len(group), flagged=int(group.audit_flag.sum()))
                for (role, grade), group in evaluated.groupby(["motion", "grade"])}
            report[method] = summary
        delta = paired_auc_difference(paired)
        np.testing.assert_allclose(delta["estimate"], report["candidate"]["auc"] - report["comparator"]["auc"],
                                   atol=1.e-12)
        report["auc_difference"] = delta
        results[seq] = report
    if set(results) != set(PANELS):
        raise ValueError("Missing panel")
    primary = results["T1ce"]
    return dict(panels=results, primary_improvement=bool(primary["candidate"]["cutoff_pass"]
                                                       and primary["auc_difference"]["ci95"][0] > 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "predict", "score"))
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("digest", help="SHA-256 of files.json, features.json or lock.json respectively")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    root = a.root
    if a.action == "measure":
        measure(a.old, root, a.digest, a.jobs)
    elif a.action == "predict":
        prior, new = inventory(a.old, root)
        frame = partition({**prior, **new})
        features = json.loads(checked(root / "features.json", a.digest))
        models, predictions = predict(frame, features)
        seal(root / "models.json", models)
        seal(root / "predictions.json", predictions)
        seal(root / "lock.json", dict(features=a.digest, **{
            name: sha256((root / (name + ".json")).read_bytes()).hexdigest()
            for name in ("models", "predictions")}))
    else:
        lock = json.loads(checked(root / "lock.json", a.digest))
        for name in ("features", "models"):
            checked(root / (name + ".json"), lock[name])
        predictions = json.loads(checked(root / "predictions.json", lock["predictions"]))
        _, rows = inventory(a.old, root)
        grades = clinical_ratings(checked(a.old / "ratings-2D.tsv", GRADES))
        seal(root / "results.json", score(rows, predictions, grades))


if __name__ == "__main__":
    main()
