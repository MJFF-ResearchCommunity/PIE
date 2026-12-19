"""Reproducible clinical threshold follow-up. No performance output before prediction lock."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_slice_inputs import checked_inventory, hash_key, reader_table
from clinical_t1_inputs import plan
from collect_icv_repeats import seal
from pie.imaging.clinical_t1 import paired_transfer_summary
from pie.imaging.motion_calibration import calibrate_review, fit_slice_review, slice_set_features

PROTOCOL = "Ma-v2/2D/T1w/slice-set-v1"
PRIOR = {"T1w": "37e5081d5ce9424eec7a2d28d3329f72ffca178ed78978e4f95a7ec8802ea760",
         "T1ce": "700ab3c1338ef54e28318eaa661fc2b709213a0290a4e64ed50444ab7f6b8481"}


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("File differs from frozen digest")
    return raw


def groups(rows):
    result = defaultdict(list)
    for key, row in sorted(rows.items()):
        result[row["group"]].append(key)
    for keys in result.values():
        if len({(rows[k]["person"], rows[k]["role"], rows[k]["split"]) for k in keys}) != 1:
            raise ValueError("Ambiguous acquisition")
    return dict(sorted(result.items()))


def extract_one(task):
    group, paths = task
    for path, digest in paths:
        checked(path, digest)
    features, ids = slice_set_features([path for path, _ in paths])
    return group, features, ids


def extract(root, rows, digest, jobs):
    files = json.loads(checked(root / "files.json", digest))
    if set(files) != set(rows):
        raise ValueError("Missing slice")
    tasks = [(g, [(root / "slices" / (k + ".nii.gz"), files[k]) for k in keys])
             for g, keys in groups(rows).items()]
    result, distinct = {}, {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for group, features, ids in pool.map(extract_one, tasks):
            for h in ids:
                if h in distinct:
                    raise ValueError("Repeated image content requires review before inference")
                distinct[h] = group
            result[group] = features
    if len(result) != 408 or len(distinct) != 2576:
        raise ValueError("Incomplete extraction")
    seal(root / "measurements.json", result)


def masks(rows):
    index = []
    for group, keys in groups(rows).items():
        meta = rows[keys[0]]
        index.append(dict(tag=group, sub=meta["person"], split=meta["split"],
                          motion=meta["role"] if meta["split"] != "test" else None))
    d = pd.DataFrame(index).set_index("tag")
    if (d.groupby("sub").split.nunique().max() != 1 or
            d.groupby("split").size().to_dict() != {"calibration": 120, "fit": 160, "test": 128}):
        raise ValueError("Changed splits")
    return d


def threshold_description(rule):
    return dict(cutoff=rule.cutoff, n=rule.n, rank=rule.rank,
                violation_bound=rule.violation_bound, protocol=rule.protocol)


def fit(root, rows, digest):
    frame = masks(rows)
    data = pd.DataFrame.from_dict(json.loads(checked(root / "measurements.json", digest)), orient="index")
    if set(frame.index) != set(data.index):
        raise ValueError("Changed acquisition list")
    train = frame[frame.split == "fit"]
    ref = frame[(frame.split == "calibration") & (frame.motion == 0)]
    if len(ref) != 60:
        raise ValueError("Incorrect calibration sample")
    model = fit_slice_review(data.loc[train.index], train["sub"], train.motion, protocol=PROTOCOL)
    rule = model.calibrate(data.loc[ref.index], ref["sub"])
    scale, logistic = model.estimator.steps[0][1], model.estimator.steps[1][1]
    x0 = data.loc[train.index[train.motion == 0], list(model.columns)].to_numpy(float)
    old = float(np.quantile(model.estimator.decision_function(x0), .95))
    record = dict(columns=model.columns, center=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                  coeff=logistic.coef_.ravel().tolist(), intercept=float(logistic.intercept_[0]),
                  threshold=threshold_description(rule), comparator=old, features=digest)
    return record, model, rule, data, frame[frame.split == "test"]


def data_3d(source, sequence):
    rows = pd.DataFrame([dict(tag=tag, sub=person, filename=entry.filename, motion=role)
                         for tag, person, kind, role, entry in plan(source) if kind == sequence])
    table = pd.read_csv(BytesIO(checked(source / (sequence + "-locked.csv"), PRIOR[sequence])),
                        dtype={"tag": str})
    if set(rows.tag) != set(table.tag) or table.audit_score.isna().any():
        raise ValueError("Incomplete prior data")
    d = rows.merge(table, on="tag", validate="1:1").set_index("tag")
    keys = sorted(d["sub"].unique(), key=lambda s: hash_key("PIE-motion-3D-v1|" + s))
    if sequence == "T1ce":
        cal = d[d["sub"].isin(keys[:60]) & (d.motion == 0)]
        test = d[d["sub"].isin(keys[60:])]
        if len(cal) != 60 or len(test) != 120:
            raise ValueError("Incorrect contrast partition")
    else:
        cal, test = d[d.motion == 0], d
        if len(cal) != 18 or len(test) != 36:
            raise ValueError("Incorrect noncontrast panel")
    return cal, test


def refit_3d(source):
    result = {}
    for sequence in ("T1ce", "T1w"):
        refs, _ = data_3d(source, sequence)
        protocol = "Ma-v2/3D/" + sequence + "/transfer-v1"
        if sequence == "T1ce":
            rule = calibrate_review(refs.audit_score, refs["sub"], protocol=protocol)
            result[sequence] = threshold_description(rule)
        else:
            result[sequence] = dict(n=len(refs), protocol=protocol, cutoff=None,
                                    leave_one_out={s: float(refs.loc[refs["sub"] != s, "audit_score"].max())
                                                   for s in refs["sub"]})
    return result


def freeze_fit(source, root, rows, digest):
    record, *_ = fit(root, rows, digest)
    record["previous"] = refit_3d(source)
    seal(root / "fit.json", record)


def predict(source, root, rows, digest):
    # Reconstruct only the locked fitting/calibration calculations. Never load a pickle.
    record = json.loads(checked(root / "fit.json", digest))
    replay, model, cutoff, data, test = fit(root, rows, record["features"])
    replay["previous"] = refit_3d(source)
    if json.loads(json.dumps(replay)) != record:
        raise ValueError("Score or cutoff changed after lock")
    score = model.score(data.loc[test.index], test["sub"], protocol=PROTOCOL)
    flag = cutoff.apply(score, test["sub"], protocol=PROTOCOL)
    out = {"2D": {k: [float(s), int(f), int(s >= record["comparator"])]
                  for k, s, f in zip(test.index, score, flag)}}
    for seq in ("T1w", "T1ce"):
        refs, d = data_3d(source, seq)
        r = record["previous"][seq]
        if seq == "T1ce":
            rule = calibrate_review(refs.audit_score, refs["sub"], protocol=r["protocol"])
            flags = rule.apply(d.audit_score, d["sub"], protocol=r["protocol"])
        else:
            flags = d.audit_score.to_numpy() > d["sub"].map(r["leave_one_out"]).to_numpy()
        out[seq] = {k: [float(s), int(f), int(b)]
                    for k, s, f, b in zip(d.index, d.audit_score, flags, d.audit_flag)}
    seal(root / "predictions.json", out)


def clinical_ratings(raw):
    table = pd.read_csv(BytesIO(raw), sep="\t")
    if set(table) != {"name", "level"}:
        raise ValueError("Unexpected release rating columns")
    unique = table[~table.name.duplicated(keep=False)]
    return {str(key).removesuffix(".nii.gz"): int(level)
            for key, level in zip(unique.name, unique.level) if level in (1, 2, 3)}


def summarize(d, n, *, folded=False):
    if len(d) != 2*n or not d[["score", "flag", "base"]].notna().all().all():
        raise ValueError("Incomplete predictions")
    report = paired_transfer_summary(d.assign(audit_score=d.score, audit_flag=d.flag), expected=n)
    report.pop("ordering_pass")
    report.pop("cutoff_pass")
    if folded:
        for metric in ("specificity", "sensitivity"):
            report[metric].pop("ci95")
    for role, name in ((0, "reference"), (1, "motion")):
        q = d.loc[d.motion == role]
        report[name] = dict(previous_flags=int(q.base.sum()), new_flags=int(q.flag.sum()),
                            newly_flagged=int(((q.flag == 1) & (q.base == 0)).sum()),
                            newly_unflagged=int(((q.flag == 0) & (q.base == 1)).sum()),
                            flag_change_pp=float((q.flag-q.base).mean() * 100),
                            unknown_rating=int(q.severity.isna().sum()),
                            levels={str(i): dict(n=int((q.severity == i).sum()),
                                                 flagged=int(q.loc[q.severity == i, "flag"].sum()))
                                    for i in (1, 2, 3)})
    return report


def score(source, root, rows, prediction_digest, fit_digest, rating_digests):
    predictions = json.loads(checked(root / "predictions.json", prediction_digest))
    model = json.loads(checked(root / "fit.json", fit_digest))
    report = {}
    for seq, n in (("2D", 64), ("T1ce", 60), ("T1w", 18)):
        raw = checked(root / ("ratings-2D.tsv" if seq == "2D" else "ratings-3D.tsv"),
                      rating_digests["2D" if seq == "2D" else "3D"])
        lookup = clinical_ratings(raw)
        def grade(paths):
            levels = [lookup.get(Path(p).name.removesuffix(".nii.gz")) for p in paths]
            return max(levels) if levels and None not in levels else None
        if seq == "2D":
            mapping = {}
            for key, keys in groups(rows).items():
                item = rows[keys[0]]
                if item["split"] == "test":
                    mapping[key] = dict(sub=item["person"], motion=item["role"],
                                        severity=grade([rows[k]["filename"] for k in keys]))
            meta = pd.DataFrame.from_dict(mapping, orient="index")
            rule = model["threshold"]
        else:
            _, panel = data_3d(source, seq)
            meta = panel[["sub", "motion"]].copy()
            meta["severity"] = panel.filename.map(lambda name: grade([name]))
            rule = {k: v for k, v in model["previous"][seq].items() if k != "leave_one_out"}
        pred = pd.DataFrame.from_dict(predictions[seq], orient="index", columns=["score", "flag", "base"])
        if set(meta.index) != set(pred.index):
            raise ValueError("Mismatched clinical keys")
        result = summarize(meta.join(pred, validate="1:1"), n, folded=seq == "T1w")
        result["rule"] = rule
        if seq == "2D":
            passed = (result["complete_pairs"] == 64 and result["sensitivity"]["fraction"] >= .8
                      and result["specificity"]["fraction"] >= .9 and result["sign_p"] < .05
                      and result["higher"]["fraction"] > .5)
            result["decision"] = "pass" if passed else "fail"
            result["comparator_cutoff"] = model["comparator"]
        else:
            result["decision"] = "descriptive"
        report[seq] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["measure", "fit", "predict", "ratings", "score"])
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    record = json.loads(args.lock.read_bytes())
    checked(args.root / "selection.json", record["selection"])
    selected = checked_inventory(args.source, args.root)
    if args.action == "measure":
        extract(args.root, selected, record["files"], args.jobs)
    elif args.action == "fit":
        freeze_fit(args.source, args.root, selected, record["measurements"])
    elif args.action == "predict":
        predict(args.source, args.root, selected, record["fit"])
    elif args.action == "ratings":
        checked(args.root / "predictions.json", record["predictions"])
        for dim in ("2D", "3D"):
            data = reader_table(args.source, dim.lower())
            path = args.root / ("ratings-" + dim + ".tsv")
            if path.exists():
                checked(path, sha256(data).hexdigest())
            else:
                with path.open("xb") as f:
                    f.write(data)
            print(path.name, sha256(data).hexdigest())
    elif args.action == "score":
        result = score(args.source, args.root, selected, record["predictions"],
                       record["fit"], record["ratings"])
        print(json.dumps(result, indent=2, allow_nan=False))
