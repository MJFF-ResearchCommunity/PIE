"""Exploratory held-out scanner correction and a tensor control. See imaging_followup_addendum.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyse_travelling_onharmony as study
from pie.imaging.covbat import covbat, covbat_apply
from pie.imaging.dwi_tensor_qc import tensor_measurements


def offsets(train, test, keys):
    """Balanced log-scale fixed effects. Transform each test image independently."""
    if set(train["sub"]) & set(test["sub"]):
        raise ValueError("Test person in training data")
    if not (pd.crosstab(train["sub"], train["scanner"]) == 1).all().all():
        raise ValueError("Complete training panels required")
    if not set(test.scanner) <= set(train.scanner):
        raise ValueError("Uncalibrated scanner")
    logs = np.log(train[keys])
    resid = logs - logs.groupby(train["sub"]).transform("mean")
    shift = resid.groupby(train["scanner"]).mean()
    out = test.copy()
    out[keys] = test[keys].to_numpy() / np.exp(shift.loc[test["scanner"]].to_numpy())
    return out


def evaluate(d, b=2000):
    keys = study.KEYS
    first = d[d.usable & d.rep.eq(1)].copy().reset_index(drop=True)
    if len(first) != 120 or first["sub"].nunique() != 20 or first.groupby("sub").phase.nunique().max() != 1:
        raise ValueError("Expected 20 travellers with six first sessions per person")
    if not np.isfinite(first[keys]).all().all() or not (first[keys] > 0).all().all():
        raise ValueError("Invalid reliability volumes")
    arms = {"raw": [], "combat": [], "covbat": [], "paired": []}
    counts, pcs = [], []
    for ph, scanners in study.PHASES.items():
        block = first[first.phase.eq(ph)]
        if set(block.scanner) != set(scanners) or block["sub"].nunique() != 10:
            raise ValueError("Unexpected phase")
        for person in sorted(block["sub"].unique()):
            train, test = block[block["sub"] != person], block[block["sub"] == person]
            if len(test) != 6 or set(test.scanner) != set(scanners):
                raise ValueError("Incomplete test panel")
            features = [k for k in study.FEATURES if np.isfinite(train[k]).all() and (train[k] > 0).all()]
            if not set(keys) <= set(features):
                raise ValueError("Lost a key volume")
            counts.append(len(features))
            cov = [k for k in study.COVARS if train[k].nunique() > 1]
            arms["raw"].append(test)
            arms["paired"].append(offsets(train, test, keys))
            arms["combat"].append(study._fit_apply(train, test, features)[0])
            _, model = covbat(train, features, "scanner", cov, nonlinear=(), percent_var=.95, score_eb=False)
            pcs.append(int(model["n_pc"]))
            arms["covbat"].append(covbat_apply(model, test))

    res, between = {}, {}
    for name, parts in arms.items():
        z = pd.concat(parts, verify_integrity=True).sort_index()
        if not z.index.equals(first.index) or not np.isfinite(z[keys]).all().all() or not (z[keys] > 0).all().all():
            raise ValueError("Missing or nonphysical predictions")
        v, df, phase, _ = study._spread(z, keys)
        idx = study._boot(phase, b, np.random.default_rng(20261217))
        draws = np.vstack([study._pooled(v, df), study._pooled(v, df, idx)])
        res[name] = np.column_stack(list(study._by_structure(draws, keys, study.STRUCT).values()))
        between[name] = z.groupby("sub")[keys].mean().std(ddof=1).to_numpy()
    comparisons = {}
    for name, ref in [("paired", "combat"), ("paired", "raw"), ("combat", "raw"),
                      ("covbat", "combat"), ("covbat", "raw")]:
        ratio = res[name] / res[ref]
        median = np.median(ratio, axis=1)
        comparisons[name + "_over_" + ref] = {
            "median": float(median[0]), "ci95": np.percentile(median[1:], [2.5, 97.5]).tolist(),
            "per_structure": dict(zip(study.STRUCT, ratio[0].tolist()))}
    retention = {name: dict(zip(keys, (s / between["raw"]).tolist())) for name, s in between.items() if name != "raw"}
    promote = all(comparisons["paired_over_" + k]["ci95"][1] < 1 for k in ["raw", "combat"])
    return {"participants": 20, "sessions": len(first), "draws": b, "training_features_range": [min(counts), max(counts)],
            "covbat_pc_range": [min(pcs), max(pcs)], "comparisons": comparisons,
            "sd_pct": {name: dict(zip(study.STRUCT, a[0].tolist())) for name, a in res.items()},
            "between_person_retention": retention,
            "advance": bool(promote and all(.90 <= r <= 1.10 for r in retention["paired"].values()))}


def phantom():
    # Fibonacci hemisphere, with antipodal symmetry of the diffusion tensor.
    k = np.arange(60)
    z, angle = (k + .5) / 60, k * np.pi * (3 - np.sqrt(5))
    x = np.sqrt(1 - z**2)
    vec = np.column_stack([np.zeros(3), np.vstack([x*np.cos(angle), x*np.sin(angle), z])])
    b = np.r_[0., np.full(60, 1000.)]
    eig = np.array([1.1, .7, .6]) * 1e-3
    true_fa = np.sqrt(1.5 * ((eig - eig.mean())**2).sum() / (eig**2).sum())
    tissue = np.exp(-b * (eig @ (vec**2)))
    water = np.exp(-b * .003)
    frac = np.array([0, .05, .10, .20])
    out = tensor_measurements(tissue + frac[:, None] * (water - tissue), b, vec)
    return {"fractions": frac.tolist(), "true_fa": float(true_fa), "true_md": float(eig.mean()),
            "pure_recovered": bool(abs(out["md"][0] - eig.mean()) < 1e-8 and abs(out["fa"][0] - true_fa) < 1e-8),
            **{k: out[k].tolist() for k in ("accepted", "fa", "md", "relative_rmse")}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="BIDS parent containing ds004712")
    p.add_argument("--work", type=Path, required=True, help="PIE processed parent containing ds004712")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    frame, flow = study.load(a.data, a.work)
    result = {"design": "exploratory", "flow": flow, "travellers": evaluate(frame), "tensor_synthetic": phantom()}
    text = json.dumps(result, indent=2, allow_nan=False)
    with a.out.open("x") as f:
        f.write(text)
