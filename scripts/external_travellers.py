"""Registered two-site validation and the separate restricted SRPBS panel.

The SRPBS reader expects the complete, locked, QC-passing first-scan table
as documented. Never use this on participants selected by model performance.
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from external_pilots import K, STRUCT, get_t1, offsets, study, digest
from pie.imaging import fastsurfer as fs
from pie.imaging.features import _clean

SDSHA = "eb72ee6d2d59758820d3d070628c6faa63118b593a9aa0c67f9b0cc53a67b86a"
FEATURES = study.FEATURES


def panel(d, two_sites):
    if (d["sub"].nunique() != 9 or d[["sub","scanner"]].isna().any().any()
            or not (pd.crosstab(d["sub"], d.scanner) == 1).all().all()
            or not np.isfinite(d[K + ["age", "sex"]]).all().all() or not (d[K] > 0).all().all()
            or not set(d.sex) <= {0, 1}):
        raise ValueError("Invalid or incomplete nine-person cohort")
    if two_sites and set(d.scanner) != {"cfmri", "sdsu"}:
        raise ValueError("Expected SDSU machines only")
    if not two_sites and d.scanner.nunique() < 3:
        raise ValueError("At least three scanners required")
    return d.sort_values(["sub", "scanner"]).reset_index(drop=True)


def cv(x):
    """Pooled CV in percent on a complete (person, scanner, label) cube."""
    v = (x.std(1, ddof=1) / x.mean(1)) ** 2
    return np.array(list(study._by_structure(100 * np.sqrt(v.mean(0)), K, STRUCT).values()))


def crossfit(d, combat=True, weights=None):
    # Duplicate bootstrap copies are kept as weights. All copies of the test
    # person are removed together from the training pool.
    people = sorted(d["sub"].unique())
    weights = np.ones(len(people), int) if weights is None else np.asarray(weights, int)
    if len(weights) != len(people) or (weights < 0).any() or np.count_nonzero(weights) < 3:
        raise ValueError("Need two or more distinct training people per fold")
    groups = [d[d["sub"] == p].sort_values("scanner") for p in people]
    out, feature_counts = [], []
    for i, test in enumerate(groups):
        if weights[i] == 0:
            continue
        parts = [g for j, g in enumerate(groups) if i != j for _ in range(weights[j])]
        # Each repeated training panel gets a distinct local code for demeaning.
        train = pd.concat(parts, ignore_index=True)
        if set(train["sub"]) & set(test["sub"]):
            raise ValueError("Participant leakage")
        train["sub"] = np.repeat(np.arange(len(parts)), len(test))
        test = test.assign(sub=-1)
        matched = [test, offsets(train, test, K)]
        if combat:
            feats = [f for f in FEATURES if f in train and np.isfinite(train[f]).all() and (train[f] > 0).all()]
            if not set(K) <= set(feats):
                raise ValueError("Incomplete training features")
            feature_counts.append(len(feats))
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                matched.append(study._fit_apply(train, test, feats)[0])
        values = np.stack([v[K].to_numpy(float) for v in matched])
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid predictions")
        out.extend([values] * weights[i])
    cubes = np.stack(out, axis=1)
    raw, adj = cubes[:2]
    spreads = [cv(x) for x in cubes]
    denominators = [spreads[0]] + spreads[2:]
    between = raw.mean(1).std(0, ddof=1)
    if np.any(np.array(denominators) <= 0) or np.any(between <= 0):
        raise ValueError("Undefined ratio")
    ratio = spreads[1] / np.stack(denominators)
    retention = adj.mean(1).std(0, ddof=1) / between
    comparisons = ["raw", "combat"][:len(ratio)]
    return {"median_offset_over_" + k: float(np.median(r)) for k, r in zip(comparisons, ratio)} | {
        "cv_pct": {k: dict(zip(STRUCT, v.tolist())) for k, v in zip(["raw","offset","combat"], spreads)},
        "ratios": {k: dict(zip(STRUCT, r.tolist())) for k, r in zip(comparisons, ratio)},
        "retention": dict(zip(K, retention.tolist())),
        "retained": int(((retention >= .90) & (retention <= 1.10)).sum()),
        "training_feature_counts": feature_counts}


def permutations(d):
    """Closed form for a complete two-site panel. Refit under every swap.

    A paired log-offset fit subtracts the OTHER people's mean log contrast.
    For positive a,b their sample CV = sqrt(2)*abs(tanh(log(a/b)/2)).
    """
    x = d.sort_values(["sub","scanner"])[K].to_numpy(float).reshape(-1, 2, len(K))
    n = len(x)
    signs = np.array(list(product([1, -1], repeat=n)))
    contrasts = signs[:, :, None] * (np.log(x[:, 0]) - np.log(x[:, 1]))
    other = (contrasts.sum(1, keepdims=True) - contrasts) / (n-1)
    adjusted = 100 * (2 * np.mean(np.tanh((contrasts-other) / 2)**2, axis=1))**.5
    spread = np.column_stack(list(study._by_structure(adjusted, K, STRUCT).values()))
    return np.median(spread / cv(x), axis=1)


FAIL = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError)


def sdsu(d):
    d = panel(d, True)
    etiv = bool((np.isfinite(d.eTIV) & (d.eTIV > 0)).all())
    result = crossfit(d, combat=etiv)
    null = permutations(d)
    if not np.isclose(null[0], result["median_offset_over_raw"], atol=1e-10, rtol=0):
        raise RuntimeError("Permutation and direct fits disagree")
    p = float(np.mean(null <= null[0] + 1e-12))
    medians = []
    for person in sorted(d["sub"].unique()):
        try:
            r = crossfit(d[d["sub"] != person], combat=etiv)
            medians.append({k: v for k,v in r.items() if k.startswith("median_offset")})
        except FAIL:
            medians.append(None)
    passed = (etiv and p <= .05 and result["median_offset_over_raw"] < 1
              and result["median_offset_over_combat"] < 1 and result["retained"] == len(K)
              and all(r is not None for r in medians))
    return {**result, "complete_etiv": etiv, "delete_one_medians": medians, "p_exact": p,
            "permutations": len(null), "tail": int(round(p * len(null))), "screen_pass": passed if etiv else None}


def read_sdsu(folder):
    path = folder / "selection.json"
    if digest(path) != SDSHA:
        raise ValueError("Input inventory changed")
    selected = json.loads(path.read_text())
    for r in selected:
        for k, (size, md5) in r["objects"].items():
            scan = folder / "scans" / (r["tag"] + "_T1w.nii.gz")
            if scan.stat().st_size != size or hashlib.md5(scan.read_bytes()).hexdigest() != md5:
                raise ValueError("Image changed")
    rows, errors = [], Counter()
    for x in selected:
        sub = folder / "fs" / x["tag"]
        try:
            stats = sub / fs.STATS_FILE
            t1 = get_t1(stats)
            volumes = {"vol_" + _clean(k): v for k, v in fs.parse_stats(stats).items() if not k.endswith("Vol")}
            rows.append({**x, **t1, **volumes, "eTIV": fs.valid_etiv(sub / "mri")})
        except (KeyError, OSError, ValueError) as exc:
            errors[type(exc).__name__] += 1
    out = {"selection_sha256": SDSHA, "expected": 18, "t1_usable": len(rows),
           "valid_etiv": sum(int(np.isfinite(z["eTIV"]) and z["eTIV"] > 0) for z in rows),
           "screen_pass": None, "t1_failures": dict(errors)}
    if len(rows) == 18:
        try:
            out.update(sdsu(pd.DataFrame(rows)))
        except FAIL as exc:
            out["inconclusive"] = type(exc).__name__
    return out


def srpbs(d, b=10000):
    d = panel(d, False)
    if (not np.isfinite(d.eTIV).all() or (d.eTIV <= 0).any() or set(FEATURES) - set(d.columns)
            or not d.qc_pass.eq(1).all()):
        raise ValueError("Require complete QC, features and eTIV")
    result = crossfit(d)
    weights = np.random.default_rng(20261218).multinomial(9, np.ones(9)/9, size=b)
    combos, counts = np.unique(weights, axis=0, return_counts=True)
    samples = []
    for w, n in zip(combos, counts):
        try:
            fit = crossfit(d, weights=w)
            samples.extend([[fit["median_offset_over_raw"], fit["median_offset_over_combat"]]] * n)
        except FAIL:
            continue
    intervals = (np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()
                 if len(samples) >= .95*b else [[None, None], [None, None]])
    ok = (b == 10000 and len(samples) >= .95*b and result["retained"] == 15
          and max(r[1] for r in intervals) < 1 and result["median_offset_over_raw"] < 1
          and result["median_offset_over_combat"] < 1)
    return {**result, "people": 9, "scanners": sorted(d.scanner.unique()), "draws": b,
            "estimable": len(samples), "ci95": dict(zip(["raw","combat"], intervals)),
            "passes_numeric_criteria": ok}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=["sdsu", "srpbs"])
    p.add_argument("path", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    if args.cohort == "sdsu":
        result = read_sdsu(args.path)
    else:
        if digest(args.path) != args.sha256:
            raise ValueError("Need frozen table digest")
        result = srpbs(pd.read_csv(args.path, dtype={"sub":str,"scanner":str}))
    print(json.dumps(result, indent=2, allow_nan=False))
