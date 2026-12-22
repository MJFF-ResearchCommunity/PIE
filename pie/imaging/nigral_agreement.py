"""Physical coverage, paired agreement and repeat placement for nigral fractions."""
from collections import Counter

import numpy as np

from .icv_reliability import _icc_a1
from .water_agreement import _median_interval, coverage_audit


def _median(x, seed):
    values = np.asarray(x, float)
    usable = values[np.isfinite(values)]
    stats = _median_interval(usable, seed)
    if len(usable) == 1:
        stats["median"] = float(usable[0])
    return dict(stats, planned=len(values), complete=len(usable))


def scanner_agreement(values, *, seed=20261221):
    """Agreement on person × scanner pairs, with failed visits represented by NaN.

    Fractional inputs are converted to percentage points for differences.
    Missingness cannot improve the decision by restricting the denominator.
    """
    a = np.asarray(values, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or np.any((a < 0) | (a > 1))):
        raise ValueError("Expected two fractions per person, NaN for unavailable")
    values = a[np.isfinite(a).all(axis=1)]
    n = len(values)
    delta = 100. * (a[:, 1] - a[:, 0])
    paired = delta[np.isfinite(delta)]
    out = _median(np.abs(delta), seed)
    out.update(usable=np.isfinite(a).sum(0).tolist(), bias=None, limits=None,
               icc_a1=None, icc_ci=None, finite_draws=0,
               passed=bool(n == len(a) and out["median"] <= 3 and out["ci"][1] <= 5))
    if n < 3:
        return out
    if np.ptp(paired) > 0:
        out["limits"] = (paired.mean() + np.array([-1., 1.])*1.96*paired.std(ddof=1)).tolist()
    out["bias"] = float(paired.mean())
    icc = float(_icc_a1(values))
    if np.isfinite(icc):
        index = np.random.default_rng(seed).integers(n, size=(10000, n))
        draws = _icc_a1(values[index])
        finite = draws[np.isfinite(draws)]
        out.update(icc_a1=icc, finite_draws=len(finite))
        if len(finite) >= 9500:
            out["icc_ci"] = np.percentile(finite, [2.5, 97.5]).tolist()
    return out


def placement_stability(distances, *, seed=20261221):
    """Distances use both sides in mm, no single-side substitution."""
    d = np.asarray(distances, float)
    if (d.ndim != 2 or d.shape[1] != 2 or len(d) < 2 or (d < 0).any()
            or np.isinf(d).any() or np.any(np.isnan(d[:, 0]) != np.isnan(d[:, 1]))):
        raise ValueError("Invalid bilateral distances")
    stats = _median(d.mean(1), seed)
    stats["passed"] = bool(stats["complete"] == len(d) and stats["median"] <= 2.5)
    return stats


def _coverage(rows):
    usable = []
    failures = Counter()
    reasons = Counter()
    for row in rows:
        if row["issue"]:
            failures[row["issue"]] += 1
        if row["issue"] not in ("", "coverage"):
            if row["value"] is not None:
                raise ValueError("Value for rejected placement")
            continue
        if bool(row["issue"]) != (row["value"] is None):
            raise ValueError("Unrecorded coverage failure")
        valid = np.asarray(row["valid"])
        if valid.sum() != row["reasons"].get("physical", 0):
            raise ValueError("Physical count mismatch")
        usable.append(dict(row, counts=row["reasons"]))
        reasons.update(row["reasons"])
    return dict(coverage_audit(usable), issues=dict(failures), reasons=dict(reasons))


def compare_placements(visits, distances, *, seed=20261221):
    """Compare matched scanner errors on common participants only."""
    if len(visits) != 2 * len(distances):
        raise ValueError("Incomplete scanner pair structure")
    out, errors = {}, {}
    for key in ("individual", "t2_guided"):
        rows = [visit[key] for visit in visits]
        values = np.asarray([row["value"] for row in rows], float).reshape(-1, 2)
        out[key] = scanner_agreement(values, seed=seed)
        out[key]["coverage"] = _coverage(rows)
        out[key]["scanner_coverage"] = [_coverage(rows[j::2]) for j in range(2)]
        errors[key] = np.abs(values[:, 1] - values[:, 0]) * 100.
    out["stability"] = placement_stability(distances, seed=seed)
    out["matched_change"] = _median(errors["individual"] - errors["t2_guided"], seed)
    out["passed"] = out["individual"]["passed"] and out["stability"]["passed"]
    return out
