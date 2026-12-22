"""Evaluation of matched anatomical leakage and weak-component sensitivity."""
from collections import Counter

import numpy as np

from .signal_map_evidence import interval
from .tract_challenge import FRACTIONS, METHODS


MIXED = tuple(k for k, f in FRACTIONS.items() if f and f < 1.)


def _error(row):
    return float(np.mean([row["tract"]["scenes"][k]["error"] for k in MIXED]))


def _calls(rows, limits, rule):
    score = "norm" if rule == "fixed" else rule
    decision = {}
    for key in FRACTIONS:
        a = np.array([v["tract"]["scenes"][key][score] for v in rows]).reshape(-1, 2)
        decision[key] = a >= .03 if rule == "fixed" else a > limits[rule]
    counts = {}
    for k, hits in decision.items():
        names = np.array(["neither", "anatomy", "scanner", "both"])
        counts[k] = dict(Counter(names[hits[:, 0].astype(int)+2*hits[:, 1]].tolist()))
    false_a = int(sum(decision["silent"][:, 0] | decision["scanner"][:, 0]))
    false_s = int(sum(decision["silent"][:, 1] | decision["anatomy"][:, 1]))
    pure = [int(decision[k][:, i].sum()) for i, k in enumerate(("anatomy", "scanner"))]
    weak = {k: int(decision[k][:, 0 if FRACTIONS[k] < .5 else 1].sum()) for k in MIXED if k != "a50"}
    checks = dict(complete=len(rows) >= 54, specificity=max(false_a, false_s) <= 3, pure=min(pure) >= 54,
                  moderate=all(counts[k].get("both", 0) >= 48 for k in ("a25", "a50", "a75")),
                  weak=all(counts[k].get("both", 0) >= 42 for k in ("a10", "a90")))
    return dict(counts=counts, false_anatomy=false_a, false_scanner=false_s, pure=pure, weak=weak,
                missing=60-len(rows), checks=checks, passed=all(checks.values()))


def _summary(rows, limits):
    used = [r for r in rows if "failure" not in r]
    table = dict(complete=len(used), failed=dict(Counter(v["failure"] for v in rows if "failure" in v)))
    table["available"] = (np.sum([r["available"] for r in used], axis=0).tolist() if used else [0]*3)
    for method in METHODS:
        table[method] = {k: interval([r[method]["spatial"][k] for r in used])
                         for k in ("target", "target_error", "noise", "peduncle", "lemniscus", "cst")}
    spatial = table["tract"]
    reduction = interval([r["smooth"]["spatial"]["cst"]-r["tract"]["spatial"]["cst"] for r in used])
    table["reduction"] = reduction
    table["spatial_pass"] = (len(used) >= 54 and reduction["lower"] > 0
                             and spatial["target"]["median"] >= .75 and spatial["noise"]["median"] <= .5
                             and spatial["target_error"]["median"]-table["smooth"]["target_error"]["median"] <= .05)
    table["errors"] = interval([_error(r) for r in used])
    for rule in ("agreement", "norm", "fixed"):
        table[rule] = (_calls(used, limits, rule) if rule == "fixed" or rule in limits
                       else dict(passed=False, missing=60, failure="no_calibration"))
    return table


def evidence(rows, limits, schedule):
    if len(rows) != 60:
        raise ValueError("Expected 60 held-out cases")
    keys = ("original", "selected")
    result = {k: _summary([r[k] for r in rows], limits[k]) for k in keys}
    paired = [r for r in rows if all("failure" not in r[k] for k in keys)]
    change = interval([_error(r["original"])-_error(r["selected"]) for r in paired])
    passed = (len(paired) >= 54 and change["lower"] > 0
              and schedule["selected"]["factor"] < schedule["original"]["factor"])
    result["design"] = dict(reduction=change, passed=passed)
    return result


def intervention_summary(rows, limits):
    """Paired recovery of both components in the two 10% stress conditions."""
    if len(rows) != 60 or set(limits) != {"original", "no_exterior", "no_noise", "neither"}:
        raise ValueError("Incomplete intervention study")
    result, recovered = {}, {}
    for name, thresholds in limits.items():
        summary = _summary([r[name] for r in rows], thresholds)
        result[name] = summary["agreement"]
        if "agreement" not in thresholds:
            continue
        hit = {}
        for i, row in enumerate(rows):
            if "failure" in row[name]:
                continue
            scenes = row[name]["tract"]["scenes"]
            per_case = [np.all(np.array(scenes[k]["agreement"]) > thresholds["agreement"])
                        for k in ("a10", "a90")]
            hit[i] = float(np.mean(per_case))
        recovered[name] = hit
    changes = {}
    for a, b in (("no_noise", "original"), ("no_exterior", "original"), ("neither", "original"),
                 ("no_exterior", "no_noise")):
        x, y = recovered.get(a, {}), recovered.get(b, {})
        delta = np.asarray([x[i]-y[i] for i in sorted(x.keys() & y.keys())])
        record = dict(n=len(delta))
        if len(delta) >= 2:
            draws = np.random.default_rng(20261226).choice(delta, size=(10000, len(delta)))
            low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
            record.update(mean=float(delta.mean()), lower=float(low), upper=float(high))
        changes[a+"_minus_"+b] = record
    return dict(results=result, changes=changes)
