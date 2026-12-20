"""Participant-level repeated free-water comparisons, including failures."""
import numpy as np


def _median_interval(x, seed):
    if len(x) < 2:
        return dict(median=None, ci=None)
    draws = np.random.default_rng(seed).choice(x, size=(10000, len(x)))
    bounds = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
    return dict(median=float(np.median(x)), ci=bounds.tolist())


def water_agreement(values, *, seed=20261220):
    """Each array is person x prespecified pair x two acquisitions in fraction units.

    Equal weight per complete participant irrespective of the number of
    visits. Compare methods only on their intersection, preserving the full
    denominator in all decisions.
    """
    if set(values) != {"dipy", "robust", "linear"}:
        raise ValueError("Need all three prespecified methods")
    shape = np.shape(values["dipy"])
    if len(shape) != 3 or shape[0] < 2 or shape[1] < 1 or shape[2] != 2:
        raise ValueError("Expected person by pair by two visits")
    errors, out = {}, {}
    for name, array in values.items():
        a = np.asarray(array, float)
        if a.shape != shape or np.any((a < 0) | (a > 1)):
            raise ValueError("Inconsistent shape or fraction outside [0,1]")
        delta = (a[:, :, 1] - a[:, :, 0]) * 100.
        valid = np.isfinite(delta)
        ok = valid.all(axis=1)
        errors[name] = np.mean(np.abs(delta), axis=1)
        summary = _median_interval(errors[name][ok], seed)
        out[name] = dict(summary, n=len(ok), complete=int(ok.sum()),
                         planned_pairs=valid.size, pairs=int(valid.sum()),
                         signed=float(np.mean(delta[ok])) if ok.any() else None,
                         passed=bool(ok.all() and summary["median"] <= 3 and summary["ci"][1] <= 5))
    differences = errors["robust"] - errors["dipy"]
    matched = np.isfinite(differences)
    stats = _median_interval(differences[matched], seed)
    out["comparison"] = dict(stats, common=int(matched.sum()),
                             superior=bool(matched.all() and stats["ci"][1] < 0))
    return out


def coverage_audit(rows):
    """Summarize side-wise QC failures without exposing individual measurements.

    Input rows contain one method's results after successful placement.
    Voxel rejection counts pool both sides. They cannot identify which
    rejected voxel caused an individual side to fall short.
    """
    from collections import Counter

    failures = Counter()
    rejected = Counter()
    total = usable = 0
    for row in rows:
        counts = row["counts"]
        valid, size = (np.asarray(row[k]) for k in ("valid", "total"))
        if (any(x.shape != (2,) or x.dtype.kind not in "iu" for x in (valid, size))
                or (valid < 0).any() or (valid > size).any() or (size <= 0).any()
                or any(not isinstance(n, int) or n < 0 for n in counts.values())
                or sum(counts.values()) != size.sum() or counts.get("physical", 0) != valid.sum()):
            raise ValueError("Inconsistent side and voxel counts")
        failed = int((valid < np.maximum(3, .8 * size)).sum())
        total += 1
        value = row["value"]
        if failed:
            if value is not None:
                raise ValueError("Value reported despite inadequate coverage")
            failures[failed] += 1
            rejected.update({k: n for k, n in counts.items() if k != "physical"})
        elif value is None or not 0 <= value <= 1:
            raise ValueError("Missing or invalid value despite adequate coverage")
        else:
            usable += 1
    return dict(placed=total, usable=usable, one_side_failed=failures[1],
                both_sides_failed=failures[2], rejected_in_failed_scans=dict(rejected))
