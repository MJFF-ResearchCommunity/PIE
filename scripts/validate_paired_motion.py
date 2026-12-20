"""Prespecified clinical paired-difference comparison. Keep local records private."""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from calibrate_clinical_motion import checked, groups
from collect_icv_repeats import seal
from pie.imaging.motion_artifacts import artifact_features, fit_artifact_review
from pie.imaging.paired_motion import fit_paired_artifact_review
from validate_motion_artifacts import PRIOR, SELECTION

EXTRA = "635e1c1671f7e38c4aa650b9c66846a677a8d4e9c93025f1e50960f204e456ca"
SLICES = "5fadfd197f2c689b2c4bd853cdf401f1951f880ae0344be8e97909597b6a8ab4"
FEATURES = "aa7e894903be94682ffe5d7488a1950edf845d70bb5eca8911c8e9f1363b82c7"


def panels(old, prior, new, *, blinded):
    data = []
    for root, digest in [(old, PRIOR), (prior, SELECTION), (new, EXTRA)]:
        rows = json.loads(checked(root / "selection.json", digest))
        for tag, keys in groups(rows).items():
            r = rows[keys[0]]
            hide = blinded and r["split"] in ("test", "extra")
            data.append(dict(tag=tag, person=r["person"], seq=r.get("seq", "T1w"),
                             split=r["split"], role=None if hide else r["role"]))
    d = pd.DataFrame(data).set_index("tag").sort_index()
    if (len(d) != 1170 or not d.index.is_unique or not d.groupby("person").size().eq(2).all()
            or not d.groupby(["person", "seq", "split"]).size().eq(2).all()):
        raise ValueError("Participant overlap, partition or pairing error")
    return d


def features(prior, new):
    values = json.loads(checked(prior / "features.json", FEATURES))
    data = {k: v["candidate"] for k, v in values.items()}
    raw = json.loads(checked(new / "selection.json", EXTRA))
    hashes = json.loads(checked(new / "files.json", SLICES))
    seen = set()
    for tag, keys in groups(raw).items():
        paths = [new / "slices" / (k + ".nii.gz") for k in keys]
        for path, key in zip(paths, keys, strict=True):
            checked(path, hashes[key])
        f, ids = artifact_features(paths)
        if seen.intersection(ids) or tag in data:
            raise ValueError("Repeated input")
        seen.update(ids)
        data[tag] = f
    return pd.DataFrame.from_dict(data, orient="index")


def predict(d, x):
    if set(d.index) != set(x.index):
        raise ValueError("Incomplete panel")
    out = {}
    for seq in sorted(d.seq.unique()):
        dev = d[d.seq == ("T1w" if seq == "T1ce" else seq)]
        fit = dev[dev.split == "fit"]
        ref = dev[(dev.split == "calibration") & (dev.role == 0)]
        test = d[(d.seq == seq) & d.split.isin(["test", "extra"])]
        if len(fit) != (160 if seq.startswith("T1") else 120) or len(ref) != (60 if seq.startswith("T1") else 46):
            raise ValueError("Unexpected partition")
        if test.role.notna().any():
            raise ValueError("Test roles visible")
        for method, learner in [("paired", fit_paired_artifact_review), ("forest", fit_artifact_review)]:
            protocol = "WestChina2D/" + ("T1w" if seq == "T1ce" else seq) + "/" + method
            m = learner(x.loc[fit.index], fit.person, fit.role, protocol=protocol)
            rule = m.calibrate(x.loc[ref.index], ref.person)
            scores = m.score(x.loc[test.index], test.person, protocol=protocol)
            flags = rule.apply(scores, test.person, protocol=protocol)
            for k, s, flag in zip(test.index, scores, flags, strict=True):
                out.setdefault(k, {})[method] = dict(score=float(s), flag=bool(flag), cutoff=float(rule.cutoff))
    return out


def rate(k, n):
    ci = binomtest(int(k), n).proportion_ci(method="exact")
    return dict(count=int(k), n=n, interval=[float(ci.low), float(ci.high)])


def score(d, predictions):
    out = {}
    test = d[d.split.isin(["test", "extra"])]
    if set(test.index) != set(predictions):
        raise ValueError("Missing predictions")
    for (split, seq), panel in test.groupby(["split", "seq"]):
        key = split + "_" + seq
        out[key] = {}
        for method in ("paired", "forest"):
            tab = panel.join(pd.DataFrame.from_dict({i: predictions[i][method] for i in panel.index}, orient="index"))
            flags = tab.pivot(index="person", columns="role", values="flag")
            scores = tab.pivot(index="person", columns="role", values="score")
            n = len(flags)
            if flags.isna().any().any() or scores.isna().any().any():
                raise ValueError("Missing pair")
            out[key][method] = dict(detect=rate(flags[1].sum(), n), retain=rate((~flags[0]).sum(), n),
                                     ordered=rate((scores[1] > scores[0]).sum(), n))
    main = out["test_T1w"]["paired"]
    out["passed"] = main["detect"]["count"] >= .8 * 64 and main["retain"]["count"] >= .9 * 64
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "prior", "new"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--score-digest")
    a = parser.parse_args()
    frame = panels(a.old, a.prior, a.new, blinded=a.score_digest is None)
    path = a.new / "paired-predictions.json"
    if a.score_digest:
        seal(a.new / "motion-results.json", score(frame, json.loads(checked(path, a.score_digest))))
    else:
        seal(path, predict(frame, features(a.prior, a.new)))
