"""Anatomy-level scoring for the registered cross-fitted regional signal study."""
from collections import Counter

import numpy as np

from .region_uncertainty import fraction_interval, interval_multiplier
from .regional_signal import UnresolvedRegion

CALIBRATION = tuple(range(4000, 4064))
EVALUATION = tuple(range(5000, 5064))
PANELS = {"primary": (CALIBRATION, EVALUATION),
          "original": (tuple(range(2000, 2064)), tuple(range(3000, 3064)))}
ARMS = {"joint": ("fixed", "previous", "matched", "joint"),
        "robust": ("joint", "uncalibrated", "robust"),
        "combined": ("repeat", "pooled", "ridge", "combined")}


def check_panel(rows, ids, condition, arms):
    if ([(r["case"], r["position"]) for r in rows] != [(i, j) for i in ids for j in (0, 1)]
            or any(r["condition"] != condition or set(r["methods"]) != set(arms)
                   or any(len(a) != 5 for a in r["methods"].values()) for r in rows)
            or any(a["truth"] != b["truth"] for a, b in zip(rows[::2], rows[1::2]))):
        raise ValueError("Missing, duplicated or mismatched anatomy records")


def calibrate(rows, panel="primary"):
    check_panel(rows, PANELS[panel][0], "routine", ("robust",))
    def panel(key):
        return np.array([r["methods"]["robust"][0].get(key, np.nan) for r in rows]).reshape(64, 2)
    try:
        value = interval_multiplier([r["truth"] for r in rows[::2]], panel("f"), panel("sd"))
    except UnresolvedRegion:
        value = None
    return dict(groups=64, order=62, multiplier=value)


def summarize(values):
    if not np.size(values):
        return None
    return float(np.median(values))


def contrast(control, candidate):
    delta = np.asarray(control)-np.asarray(candidate)
    if delta.shape != (64,) or not np.isfinite(delta).all():
        raise ValueError("Expected paired anatomy-level losses")
    draws = np.random.default_rng(2026122211).choice(delta, (10000, 64))
    lo, a, b, hi = np.percentile(np.median(draws, 1), [2.5/3, 2.5, 97.5, 100-2.5/3])
    return dict(reduction=summarize(delta), ci95=[float(a), float(b)], adjusted=[float(lo), float(hi)])


def _metrics(rows, method, multiplier):
    states = [r["methods"][method] for r in rows]
    base = [s[0] for s in states]
    truth = np.array([r["truth"] for r in rows])
    f = np.array([[s.get("f", np.nan) for s in group] for group in states])*100
    usable = np.isfinite(f)
    ok = usable[:, 0]
    if not np.array_equal(usable, [[s["status"] == "ok" for s in group] for group in states]):
        raise ValueError("Fit availability and estimate disagree")
    bias = f[:, 0]-100*truth
    summary = dict(status=dict(Counter(s["status"] for group in states for s in group)),
                   boundary=sum(s.get("boundary", False) for group in states for s in group),
                   limited=sum(s.get("limited", 0) for group in states for s in group),
                   complete=int(usable.reshape(64, -1).all(1).sum()),
                   bias=summarize(bias[ok]))
    errors = {"fraction": np.abs(bias)}
    for key in ("signal", "center"):
        errors[key] = np.array([r.get(key, np.nan) for r in base])
    for index, (key, expected) in enumerate((("target", 5.), ("neighbor", 0.),
                                             ("new_target", 5.), ("new_neighbor", 0.)), 1):
        errors[key] = abs(f[:, index]-f[:, 0]-expected)
    widths, scores = np.full(128, np.nan), np.full(128, np.nan)
    covered = np.zeros(128, bool)
    for i, b in enumerate(base):
        if ok[i] and multiplier is not None and b["sd"] > 0:
            lo, hi = fraction_interval(b["f"], b["sd"], multiplier)
            widths[i] = 100*(hi-lo)
            scores[i] = widths[i]+4000*max(lo-truth[i], truth[i]-hi, 0.)
            covered[i] = lo <= truth[i] <= hi
    errors.update(width=widths, score=scores)
    summary.update(covered=int(covered.sum()), both=int(covered.reshape(64, 2).all(1).sum()),
                   intervals=int(np.isfinite(widths).sum()))
    losses = {}
    for key, x in errors.items():
        values = x.reshape(64, 2)
        penalty = {"center": 10., "score": 4100.}.get(key, 100.)
        reducer = np.max if key == "score" else np.mean
        losses[key] = reducer(np.where(np.isfinite(values), values, penalty), 1)
    errors["repeat"] = abs(f[::2, 0]-f[1::2, 0])
    losses["repeat"] = np.where(np.isfinite(errors["repeat"]), errors["repeat"], 100.)
    for key, a in losses.items():
        valid = np.isfinite(errors[key].reshape(64, -1)).all(1)
        summary[key] = dict(loss=summarize(a), paired=int(valid.sum()), paired_loss=summarize(a[valid]))
    return summary, losses


def _report(rows, candidate, multiplier):
    metrics, losses = {}, {}
    for key in ARMS[candidate]:
        scale = multiplier if key == "robust" else 1.96
        metrics[key], losses[key] = _metrics(rows, key, scale)
    out = metrics[candidate]
    checks = dict(available=out["complete"] >= 61, repeat=out["repeat"]["loss"] <= 3.,
                  target=out["target"]["loss"] <= 1.5, neighbor=out["neighbor"]["loss"] <= 1.)
    differences = {}
    for key in ARMS[candidate][:-1]:
        differences[key] = {k: contrast(v, losses[candidate][k]) for k, v in losses[key].items()}
    def improved(key, metric):
        return differences[key][metric]["adjusted"][0] > 0.
    if candidate == "joint":
        checks.update(center=improved("matched", "center"), previous=improved("previous", "fraction"),
                      matched=improved("matched", "fraction"),
                      fixed_margin=differences["fixed"]["fraction"]["reduction"] >= -.5)
    elif candidate == "robust":
        checks.update(calibration=multiplier is not None, coverage=out["both"] >= 58,
                      width=out["width"]["loss"] <= 12., score=improved("joint", "score"),
                      fraction_margin=differences["joint"]["fraction"]["reduction"] >= -.5)
    else:
        checks.update({k: improved(k, "fraction") for k in ("repeat", "pooled", "ridge")})
        checks.update(signal=improved("repeat", "signal"))
    return dict(metrics=metrics, reductions=differences, criteria=checks,
                passed=all(checks.values()) if rows[0]["condition"] == "routine" else None)


def analyze(rows, candidate, *, joint=None, multiplier=None, series="primary"):
    roster = PANELS[series][1]
    if len(rows) != 256:
        raise ValueError("Incomplete experiment")
    report = {}
    for level in ("routine", "stress"):
        panel = [r for r in rows if r["condition"] == level]
        if candidate == "robust":
            original = [r for r in joint if r["condition"] == level]
            check_panel(original, roster, level, ARMS["joint"])
            check_panel(panel, roster, level, ("robust",))
            paired = []
            for a, b in zip(panel, original, strict=True):
                if a["truth"] != b["truth"] or a["initial_offset"] != b["initial_offset"]:
                    raise ValueError("Mismatched simulation truth")
                paired.append(dict(a, methods=dict(joint=b["methods"]["joint"],
                                                   uncalibrated=a["methods"]["robust"], **a["methods"])))
            panel = paired
        check_panel(panel, roster, level, ARMS[candidate])
        report[level] = _report(panel, candidate, multiplier)
    return report
