"""Whole-person inference for directional power and localization checks."""
from collections import Counter

import numpy as np

from .origin_pairs import ARMS, bilateral


def interval(values):
    """Median and paired-person percentile interval, with explicit denominator."""
    x = np.array([v for v in values if v is not None], float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Need finite observations or missing endpoints")
    result = dict(n=len(x), median=None, lower=None, upper=None)
    if len(x):
        result["median"] = float(np.median(x))
    if len(x) >= 2:
        ids = np.random.default_rng(20261225).integers(len(x), size=(10000, len(x)))
        result["lower"], result["upper"] = np.percentile(np.median(x[ids], axis=1), [2.5, 97.5]).tolist()
    return result


def panel_summary(records, expected, threshold):
    if len(records) != expected or expected < 2 or threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("Incomplete panel or invalid threshold")
    result = dict(people=expected)
    for name in ARMS:
        rows = [bilateral(r[name]) for r in records]
        metrics = {k: interval([r[k] for r in rows]) for k in rows[0]}
        metrics["detections"] = sum(r["two"] is not None and r["two"] >= threshold for r in rows)
        sides = [side for record in records for side in record[name]]
        readings = [v for s in sides for v in s["power"]]
        metrics["support"] = {k: sum(v.get("zones", {}).get(k, {}).get("mode") is not None
                                     for v in readings) for k in ("core", "interface", "exterior")}
        metrics["failures"] = dict(Counter(("center" if k == "center" else "shift")+"_"+v["failure"]
                                           for s in sides for k, v in s["scores"].items() if "failure" in v))
        result[name] = metrics
    high = result["high"]
    diff = high["change_mode"]
    direction = "unresolved"
    if diff["n"] >= .9*expected and high["exterior_mode"]["median"] > 0:
        if diff["lower"] > 0:
            direction = "enrichment"
        elif diff["upper"] < 0:
            direction = "attenuation"
    result["gradient"] = direction
    two, specificity, shuffled = high["two"], high["advantage"], result["shuffled"]["two"]
    result["posterior_checks"] = dict(
        coverage=all(v["n"] >= .9*expected for v in (two, specificity, shuffled)),
        repeat=two["lower"] is not None and two["lower"] > 0 and two["median"] >= threshold,
        spatial=specificity["lower"] is not None and specificity["lower"] > 0,
        negative=shuffled["median"] is not None and shuffled["median"] < threshold)
    result["posterior_pass"] = all(result["posterior_checks"].values())
    return result
