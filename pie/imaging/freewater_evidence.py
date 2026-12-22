"""Participant-level summaries for a fixed, ordered pair of scanner acquisitions."""
from collections import Counter

import numpy as np

from .nigral_agreement import _median, scanner_agreement

METHODS = ("dipy", "linear", "penalized")
REGIONS = ("full", "interior")
CANDIDATE = "penalized_interior"


def _totals(items):
    counts = Counter()
    for item in items:
        counts.update(item)
    return dict(counts)


def _values(rows, method, region):
    return np.array([r["fits"][method][region]["mean"] if r["placed"] else None
                     for r in rows], float).reshape(-1, 2)


def _coverage(rows, method, region):
    failures = Counter()
    total = np.zeros(2, int)
    valid = np.zeros(2, int)
    for r in rows:
        if not r["placed"]:
            failures[r["issue"]] += 1
            continue
        item = r["fits"][method][region]
        n, k = np.array(item["total"]), np.array(item["valid"])
        if (n.shape != (2,) or k.shape != n.shape or (k < 0).any() or (k > n).any()
                or (region == "full" and k.sum() != r["fits"][method]["counts"].get("physical", 0))):
            raise ValueError("Inconsistent hemisphere counts")
        good = (k >= 3) & (k >= .8 * n)
        if good.all() != (item["mean"] is not None and np.isfinite(item["mean"])):
            raise ValueError("Inconsistent visit coverage")
        if not good.all():
            failures["both" if not good.any() else ("right" if good[0] else "left")] += 1
        total += n
        valid += k
    return dict(total=total.tolist(), valid=valid.tolist(), failures=dict(failures))


def _scanner_summary(rows, seed):
    placed = [r for r in rows if r["placed"]]
    predictions = [r["predictive"] for r in placed]
    support = _totals({k: p[k] for k in ("common", "total", "linear", "penalized")}
                      for p in predictions)
    if any(not 0 <= p["common"] <= min(p["linear"], p["penalized"]) <=
           max(p["linear"], p["penalized"]) <= p["total"] for p in predictions):
        raise ValueError("Impossible prediction support")
    prediction = {k: _median([r["predictive"][k] if r["placed"] else None for r in rows], seed)
                  for k in ("linear_rmse", "penalized_rmse", "change")}
    change = prediction["change"]
    prediction.update(support=support, passed=bool(change["complete"] == len(placed)
                      and len(placed) > 0 and change["median"] <= .005))
    reasons = {m: _totals(r["fits"][m]["counts"] for r in placed) for m in METHODS}
    return dict(planned=len(rows), placed=len(placed), reasons=reasons, prediction=prediction,
                transitions=_totals(r["transitions"] for r in placed),
                wls=_totals(r["wls"] for r in placed))


def _metrics(row):
    values = dict(row["metrics"])
    if row["placed"]:
        full = row["fits"]["dipy"]["full"]["total"]
        interior = row["fits"]["dipy"]["interior"]["total"]
        values["retention"] = sum(interior) / sum(full)
        for side, n, k in zip(("left", "right"), full, interior):
            values[f"full_{side}"] = n
            values[f"interior_{side}"] = k
        for key, item in row["strata"].items():
            values[key + "_cv"] = item["cv"]
            values[key + "_tensor_rate"] = item["tensor_rate"]
    return values


def paired_scanner_report(visits, *, seed=20261221):
    """Use ordered person-major rows including explicit failed visits.

    Signal and rejection rates use the scan as the unit. Changes in absolute
    disagreement are in percentage points on the intersection of usable pairs.
    """
    if len(visits) < 4 or len(visits) % 2:
        raise ValueError("Expected at least two planned pairs")
    if any(r.get("placed") is not True and (r.get("placed") is not False or
           r.get("issue") not in ("acquisition", "placement")) for r in visits):
        raise ValueError("Unaccounted visit failure")
    scanners = [_scanner_summary(visits[j::2], seed) for j in range(2)]
    metrics = [_metrics(r) for r in visits]
    signals = {}
    for key in sorted(set().union(*metrics)):
        x = np.array([r.get(key) for r in metrics], float).reshape(-1, 2)
        if np.isinf(x).any():
            raise ValueError("Invalid signal diagnostic")
        signals[key] = dict(first=_median(x[:, 0], seed), second=_median(x[:, 1], seed),
                            change=_median(x[:, 1] - x[:, 0], seed))
    comparisons = {}
    baseline = _values(visits, "dipy", "full")
    for method in METHODS:
        for region in REGIONS:
            values = _values(visits, method, region)
            stats = scanner_agreement(values, seed=seed)
            error = 100 * (np.abs(values[:, 1] - values[:, 0])
                           - np.abs(baseline[:, 1] - baseline[:, 0]))
            delta = _median(error, seed)
            stats.update(matched_change=delta, superior=bool(delta["complete"] == len(values)
                         and delta["ci"][1] < 0), coverage=[
                             _coverage(visits[j::2], method, region) for j in range(2)])
            comparisons[f"{method}_{region}"] = stats
    return dict(scanners=scanners, signals=signals, comparisons=comparisons,
                agreement_passed=comparisons[CANDIDATE]["passed"],
                prediction_passed=all(s["prediction"]["passed"] for s in scanners))
