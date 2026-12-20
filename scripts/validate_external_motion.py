"""Frozen sequence motion calibration and independent paired evaluation.

Keep all participant-level files in a private study directory. Separate CLI
steps seal scores and predictions before attaching roles and observer grades.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import pickle

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from calibrate_clinical_motion import checked
from collect_icv_repeats import seal
from external_motion_inputs import COUNTS, SEQUENCES, select, source_files, verify
from external_open_inputs import checked as download
from validate_clinical_t1 import calibration
from validate_motion_artifacts import inventory, partition
from pie.imaging.clinical_t1 import audit_transfer, paired_transfer_summary, transfer_measures
from pie.imaging.motion_artifacts import fit_artifact_review
from pie.imaging.sequence_motion import calibrate_sequence_ranks, stack_artifact_features
from pie.imaging.t1_reliability import fit_t1_review


SELECTION = "e4af64bc9e7bb08163fc1b9b48d1e40498c1532400423ce21ca7312368993605"
PREVIOUS = "fad9aab9cd25b21f9718c37c9dc804cae65f2768027167815531a8d0cc6f6a72"
ORIGIN = {"t2tse": "T2w", "t1tirm": "T1ce"}
PROTOCOLS = {s: "ds004332/pmcoff/wore/" + s + "/v1" for s in SEQUENCES}


def frozen_2d(old, previous):
    """Rebuild from original fitting people without inspecting evaluation outcomes."""
    record = json.loads(checked(previous / "lock.json", PREVIOUS))
    x = json.loads(checked(previous / "features.json", record["features"]))
    models = json.loads(checked(previous / "models.json", record["models"]))
    frame = partition({k: row for panel in inventory(old, previous) for k, row in panel.items()})
    output = {}
    for seq, panel in ORIGIN.items():
        fit = frame.loc[(frame.seq == panel) & (frame.split == "fit")]
        data = pd.DataFrame.from_dict({k: x[k]["candidate"] for k in fit.index}, orient="index")
        model = fit_artifact_review(data, fit.person, fit.role, protocol=PROTOCOLS[seq])
        ref = models[panel]["candidate"]
        if sha256(pickle.dumps(model.estimator, protocol=5)).hexdigest() != ref["model_sha256"]:
            raise ValueError("Original score changed")
        output[seq] = model, ref["threshold"]["cutoff"]
    return output


def inputs(root):
    rows = json.loads(checked(root / "selection.json", SELECTION))
    if rows != select(source_files(root)):
        raise ValueError("Changed sequence selection")
    return rows


def measure(task):
    key, path, seq = task
    try:
        if seq in ORIGIN:
            values, image_hash = stack_artifact_features(nib.load(path))
        else:
            values = transfer_measures(path)
            image_hash = values.pop("voxel_digest")
    except ValueError as error:
        return key, dict(issue=str(error))
    return key, dict(values=values, image_hash=image_hash)


def extract(root, image_digest, jobs):
    rows = inputs(root)
    hashes = json.loads(checked(root / "images.json", image_digest))
    if set(hashes) != set(rows):
        raise ValueError("Missing input")
    tasks = []
    for key in sorted(rows):
        path = root / "scans" / (key + ".nii")
        if verify(path, rows[key]) != hashes[key]:
            raise ValueError("Changed image contents")
        tasks.append((key, path, rows[key]["sequence"]))
    with ProcessPoolExecutor(jobs) as pool:
        measured = dict(pool.map(measure, tasks))
    ids = [v["image_hash"] for v in measured.values() if "image_hash" in v]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate voxel data")
    seal(root / "measurements.json", measured)
    print("Measurement failures", len(rows) - len(ids))


def blinded_frame(rows):
    """Expose still status for calibration references only. All test roles are masked."""
    data = {}
    for key, row in rows.items():
        part = row["partition"]
        data[key] = dict(person=row["person"], sequence=row["sequence"], partition=part,
                         reference=part == "calibration" and row["motion"] == 0)
    frame = pd.DataFrame.from_dict(data, orient="index").sort_index()
    complete = frame.loc[frame.partition != "ranking"]
    if complete.groupby("person").partition.nunique().max() != 1:
        raise ValueError("Calibration patient entered evaluation")
    return frame


def local_review(scores, panel, seq):
    refs = panel.loc[panel.reference]
    test = panel.loc[panel.partition == "test"]
    if len(refs) != 10 or refs.person.nunique() != 10 or len(test) != 24 or test.person.nunique() != 12:
        raise ValueError("Unexpected local calibration panel")
    arr = scores.reindex(refs.index)
    if arr.isna().any():
        return {"issue": "incomplete calibration"}, {}
    protocol = PROTOCOLS[seq]
    ranks = calibrate_sequence_ranks(arr, refs.person, protocol=protocol)
    available = test.loc[test.index.isin(scores.index)]
    flags = {}
    if len(available):
        values = scores.loc[available.index]
        flags = dict(zip(available.index, ranks.apply(values, available.person, protocol=protocol).astype(int).tolist()))
    return dict(n=ranks.n, rank=ranks.rank, cutoff=ranks.cutoff, alpha=ranks.alpha,
                marginal_bound=ranks.marginal_bound, violation_bound=ranks.violation_bound), flags


def predict(root, digest, old, previous, mrart, jobs):
    frame = blinded_frame(inputs(root))
    measures = json.loads(checked(root / "measurements.json", digest))
    if set(frame.index) != set(measures):
        raise ValueError("Incomplete measurement inventory")
    source = frozen_2d(old, previous)
    cache = root / "source-measures"
    cache.mkdir(exist_ok=True, mode=0o700)
    with ProcessPoolExecutor(jobs) as pool:
        training = calibration(mrart, cache, pool)
    model3 = fit_t1_review(training)
    if set(training.voxel_digest) & {m.get("image_hash") for m in measures.values()}:
        raise ValueError("Training volume in external data")
    predictions, rules = {}, {}
    for seq, panel in frame.groupby("sequence"):
        data = pd.DataFrame.from_dict({k: measures[k]["values"] for k in panel.index
                                       if "values" in measures[k]}, orient="index")
        s = pd.Series(dtype=float)
        original = {}
        if len(data) and seq in ORIGIN:
            model, threshold = source[seq]
            s = pd.Series(model.score(data, panel.loc[data.index, "person"], protocol=PROTOCOLS[seq]),
                          index=data.index)
            original = (s > threshold).astype(int).to_dict()
        elif len(data) and seq == "mprage":
            target = PROTOCOLS[seq]
            result = audit_transfer(model3, data.assign(sub=panel.person, protocol=target),
                                    target_protocol=target)
            s = result.audit_score
            original = result.audit_flag.astype(int).to_dict()
        elif len(data) and seq == "flair":
            s = -data.gradient_concentration
        local = {}
        if seq != "flair":
            rules[seq], local = local_review(s, panel, seq)
        for tag in panel.index:
            predictions[tag] = dict(score=s.get(tag), source=original.get(tag), local=local.get(tag))
    seal(root / "predictions.json", dict(measurements=digest, rules=rules, predictions=predictions))

def observer_grades(root, rows):
    files = source_files(root)
    grades = {}
    columns = ["radiographer_1_score", "radiographer_2_score", "neuroradiologist_score"]
    for seq, suffix in SEQUENCES.items():
        name = f"ds004332/derivatives/observer_scores/acq-{seq}_{suffix}.tsv"
        payload = download(name, files[name])
        t = pd.read_csv(BytesIO(payload), sep="\t", dtype=str)
        t = t.set_index(["participant_id", "sequence"])
        if not t.index.is_unique:
            raise ValueError("Duplicate observer-rating key")
        t = t[columns].apply(pd.to_numeric, errors="coerce")
        ratings = t.loc[t.isin([1, 2, 3, 4, 5]).all(axis=1)]
        weighted = ratings.to_numpy() @ np.array([.25, .25, .5])
        lookup = dict(zip(ratings.index, weighted))
        for key, row in rows.items():
            if row["sequence"] != seq:
                continue
            path = Path(row["path"])
            person, sequence = path.stem.split("_", 1)
            grades[key] = lookup.get((person, sequence))
    return grades


def quality_summary(panel):
    observed = panel.dropna(subset=["quality", "score"])
    q = observed.pivot(index="sub", columns="motion", values="quality").reindex(columns=[0, 1])
    s = observed.pivot(index="sub", columns="motion", values="score").reindex(columns=[0, 1])
    unequal = q.dropna().loc[lambda d: d[0] != d[1]]
    signed = (unequal[1] - unequal[0]) * (s.loc[unequal.index, 1] - s.loc[unequal.index, 0])
    summary = dict(missing_ratings=int(panel.quality.isna().sum()),
                   comparable_pairs=len(unequal), lower_quality_higher_score=int((signed < 0).sum()))
    if (panel.partition == "test").any():
        test = observed.loc[observed.partition == "test"].dropna(subset=["local"])
        for label, part in (("below_4", test[test.quality < 4]), ("at_least_4", test[test.quality >= 4])):
            summary[label] = dict(n=len(part), flagged=int(part.local.sum()))
    return summary


def ranking(panel):
    """Paired ordering without defining a decision threshold for 3D FLAIR."""
    d = panel.pivot(index="sub", columns="motion", values="score")[[0, 1]].dropna().sort_index()
    n = len(d)
    if not n:
        return dict(complete_pairs=0)
    ref, case = d.to_numpy(float).T
    wins, ties = int((case > ref).sum()), int((case == ref).sum())
    test = binomtest(wins, n).proportion_ci()
    p = float(binomtest(wins, n-ties, alternative="greater").pvalue) if n > ties else 1.
    k = (case[:, None] > ref).astype(float) + .5 * (case[:, None] == ref)
    draws = np.random.default_rng(20261222).integers(n, size=(10000, n))
    boot = k[draws[:, :, None], draws[:, None, :]].mean(axis=(1, 2))
    return dict(complete_pairs=n, higher=dict(success=wins, fraction=wins/n, ci95=[test.low, test.high]),
                ties=ties, sign_p=p, auc=float(k.mean()), auc_ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def summarize(rows, saved, grades):
    if set(rows) != set(saved["predictions"]) or set(rows) != set(grades):
        raise ValueError("Changed evaluation population")
    data = {k: dict(sub=row["person"], motion=row["motion"], sequence=row["sequence"],
                    partition=row["partition"], quality=grades[k], **saved["predictions"][k])
            for k, row in rows.items()}
    frame = pd.DataFrame.from_dict(data, orient="index")
    out = {}
    for seq, panel in frame.groupby("sequence"):
        if len(panel) != 2*COUNTS[seq] or not (panel.groupby(["sub", "motion"]).size() == 1).all():
            raise ValueError("Incomplete pairs")
        report = dict(missing_scores=int(panel.score.isna().sum()), quality=quality_summary(panel))
        if seq == "flair":
            report["ranking"] = ranking(panel)
        else:
            test = panel.loc[panel.partition == "test"]
            rule = saved["rules"][seq]
            report["calibration"] = {k: v for k, v in rule.items() if k != "cutoff"}
            for label, subset, method, n in (("external", panel, "source", 22),
                                             ("source_on_test", test, "source", 12),
                                             ("local", test, "local", 12)):
                if method == "local" and "issue" in rule:
                    report[label] = dict(cutoff_pass=False, issue=rule["issue"])
                    continue
                metric_frame = subset.assign(audit_score=subset.score, audit_flag=subset[method])
                metrics = paired_transfer_summary(metric_frame, expected=n)
                if report["missing_scores"]:
                    metrics["cutoff_pass"] = False
                report[label] = metrics
        out[seq] = report
    return dict(primary_t2_pilot=out["t2tse"]["local"]["cutoff_pass"], panels=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["measure", "predict", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("digest", help="Digest of images, measurements or predictions, respectively")
    p.add_argument("--old", type=Path, help="Original unenhanced T1 clinical slice directory")
    p.add_argument("--previous", type=Path, help="Previous clinical motion v2 private directory")
    p.add_argument("--mrart", type=Path, help="Historical T1 QC source directory")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.step == "measure":
        extract(a.root, a.digest, a.jobs)
    elif a.step == "predict":
        if not all([a.old, a.previous, a.mrart]):
            p.error("Prediction requires --old, --previous and --mrart")
        predict(a.root, a.digest, a.old, a.previous, a.mrart, a.jobs)
    else:
        saved = json.loads(checked(a.root / "predictions.json", a.digest))
        checked(a.root / "measurements.json", saved["measurements"])
        rows = inputs(a.root)
        grades = observer_grades(a.root, rows)
        seal(a.root / "results.json", summarize(rows, saved, grades))


if __name__ == "__main__":
    main()
