"""Paired agreement with two scanners and optional within-scanner replicates."""
from collections import Counter

import numpy as np

from .nigral_agreement import _median, scanner_agreement
from .water_acquisition import MODEL_NAMES, TIMES


def _matrix(values, repeats):
    array = np.asarray(values, float)
    if (array.ndim != 3 or array.shape[1:] != (2, repeats) or len(array) < 2
            or np.any((array < 0) | (array > 1))):
        raise ValueError("Need person by scanner by run fractions with NaN for unavailable")
    return array


def _contrasts(array):
    # Ordinary mean propagates missing repeats. Never substitute the only usable scan.
    if array.shape[2] == 1:
        return {"between": array[:, :, 0]}
    return {"averages": array.mean(axis=2),
            "first_scanner": array[:, 0, :], "second_scanner": array[:, 1, :],
            "between_first": array[:, :, 0], "between_second": array[:, :, 1]}


def _absolute(x):
    return 100. * np.abs(x[:, 1] - x[:, 0])


def acquisition_agreement(values, baseline, *, seed=20261221):
    """Fractions in [0,1], participant-level uncertainty, differences in points."""
    raw = np.asarray(values, float)
    if raw.ndim != 3 or raw.shape[-1] not in (1, 2) or np.shape(baseline) != raw.shape:
        raise ValueError("One or two runs per scanner with matching control required")
    x = _matrix(raw, raw.shape[-1])
    base = _contrasts(_matrix(baseline, raw.shape[-1]))
    comparisons = {}
    for key, pair in _contrasts(x).items():
        stats = scanner_agreement(pair, seed=seed)
        stats["change"] = _median(_absolute(pair) - _absolute(base[key]), seed)
        comparisons[key] = stats
    report = dict(contrasts=comparisons, passed=all(c["passed"] for c in comparisons.values()))
    if x.shape[-1] == 2:
        within = 50. * np.abs(x[:, :, 1] - x[:, :, 0]).sum(axis=1)
        between = 50. * np.abs(x[:, 1] - x[:, 0]).sum(axis=1)
        change = comparisons["averages"]["change"]
        report.update(within=_median(within, seed), between=_median(between, seed),
                      excess=_median(between - within, seed),
                      primary_superiority=bool(change["complete"] == len(x) and change["ci"][1] < 0))
    return report


def _participant_stat(values, repeats, seed):
    return _median(np.asarray(values, float).reshape(-1, repeats).mean(axis=1), seed)


def _prediction(records, key, repeats, seed):
    placed = np.array([r["placed"] for r in records], bool)
    entries = [r[key] or {} for r in records]
    totals = {k: sum(d.get(k, 0) for d in entries) for k in ("common", "total", "linear", "combined")}
    for d in entries:
        if not d:
            continue
        if (not 0 <= d["common"] <= min(d["linear"], d["combined"]) <=
                max(d["linear"], d["combined"]) <= d["total"]
                or (d["common"] > 0) != (d["change"] is not None)):
            raise ValueError("Inconsistent prediction support")
    complete = int(placed.reshape(-1, repeats).all(axis=1).sum())
    usable = sum(d.get("common", 0) > 0 for d in entries)
    stats = {name: _participant_stat([d.get(name) for d in entries], repeats, seed)
             for name in ("change", "linear_rmse", "combined_rmse", "linear_bias", "combined_bias")}
    change = stats["change"]
    out = dict(stats, counts=totals, placed_people=complete, placed_scans=int(placed.sum()),
               contributing_scans=usable)
    if key == "heldout":
        out["passed"] = bool(complete and usable >= .9 * placed.sum()
                             and change["complete"] >= .8 * complete and change["median"] <= .005)
    return out


def _scanner(records, repeats, seed):
    summaries = {}
    for method in MODEL_NAMES:
        reasons, failures = Counter(), Counter()
        near_limit = 0
        n = 0
        for r in records:
            item = r["fits"].get(method)
            if item is None:
                if not r["issue"]:
                    raise ValueError("Missing fit without failure reason")
                failures[r["issue"]] += 1
                continue
            valid = np.asarray(item["valid"])
            total = np.asarray(item["total"])
            if (valid.shape != (2,) or total.shape != (2,) or (valid < 0).any()
                    or (valid > total).any() or valid.sum() != item["counts"].get("physical", 0)
                    or total.sum() != sum(item["counts"].values())
                    or not 0 <= item["at_limit"] <= valid.sum()):
                raise ValueError("Fit count mismatch")
            accepted = (valid >= 3) & (valid >= .8 * total)
            if accepted.all() != (item["mean"] is not None and np.isfinite(item["mean"])):
                raise ValueError("Invalid coverage decision")
            if accepted.all():
                n += 1
            else:
                failures["both" if not accepted.any() else ("right" if accepted[0] else "left")] += 1
            reasons.update(item["counts"])
            near_limit += item["at_limit"]
        summaries[method] = dict(usable=n, counts=dict(reasons), failures=dict(failures),
                                 at_limit=near_limit)
    metrics = []
    for row in records:
        data = dict(row["calibration"])
        for key in ("global_cv", "regional_cv"):
            if data.get(key) is not None and data.get(key + "_after") is not None:
                data[key + "_change"] = data[key + "_after"] - data[key]
        metrics.append(data)
    diagnostics = {key: _participant_stat([item.get(key) for item in metrics], repeats, seed)
                   for key in sorted(set().union(*metrics))}
    return dict(planned=len(records), methods=summaries, calibration=diagnostics,
                heldout=_prediction(records, "heldout", repeats, seed),
                extrapolation=_prediction(records, "extrapolation", repeats, seed))


def water_study(records, *, repeats, seed=20261221):
    """Records must already be identity-verified and ordered person, scanner, run."""
    if repeats not in (1, 2) or len(records) % (2 * repeats) or len(records) < 4 * repeats:
        raise ValueError("Missing records in factorial scanner design")
    if any(not r["placed"] and (r["fits"] or r["timing"] or r["heldout"] or r["extrapolation"])
           for r in records):
        raise ValueError("Measurements for a placement failure")
    scans = [_scanner([r for j, r in enumerate(records) if (j // repeats) % 2 == site],
                      repeats, seed) for site in (0, 1)]
    x = {m: np.array([r["fits"].get(m, {}).get("mean") for r in records], float).reshape(-1, 2, repeats)
         for m in MODEL_NAMES}
    agreement = {m: acquisition_agreement(a, x["linear"], seed=seed) for m, a in x.items()}
    timing = {}
    for tissue in TIMES:
        values = np.array([r["timing"].get(str(tissue)) for r in records], float).reshape(-1, 2, repeats)
        if not np.array_equal(np.isnan(values), np.isnan(x["combined"])):
            raise ValueError("Unexpected change of support for timing sensitivity")
        summary = acquisition_agreement(values, x["combined"], seed=seed)
        timing[str(tissue)] = {k: v for k, v in summary["contrasts"].items()
                               if k == "averages" or k.startswith("between")}
    return dict(planned=len(records) // (2 * repeats), repeats=repeats, scanners=scans,
                agreement=agreement, timing=timing, agreement_passed=agreement["combined"]["passed"],
                prediction_passed=all(s["heldout"]["passed"] for s in scans))
