"""Physical containment for hard or averaged annotations and paired reporting."""
import numpy as np

from .nigral_agreement import _median
from .nigral_sampling import _affine, _rigid, _subsamples


def _memberships(selection, grid, reference, reference_grid, transform, *, side, code=None):
    """Integrate the specified side against manual codes or marginal frequencies.

    Sample 125 equal-volume subvoxel centers and count points outside the
    reference as misses. Caller must verify orientation and reader provenance.
    """
    mask, values = np.asarray(selection), np.asarray(reference)
    if (mask.ndim != 3 or values.ndim != 3 or side not in (101, 102)
            or code is not None and (not isinstance(code, (int, np.integer)) or code <= 0)):
        raise ValueError("Require a 3D selection, reference and a positive side code")
    mapping = np.linalg.inv(_affine(reference_grid)) @ _rigid(transform) @ _affine(grid)
    points = np.argwhere(mask == side)
    if len(points) == 0:
        return np.empty(0, float)
    idx = _subsamples(points, mapping, 5).reshape(-1, 3)
    inside = np.all((idx >= 0) & (idx < values.shape), axis=1)
    sample = values[tuple(idx[inside].T)]
    if not np.isfinite(sample).all():
        raise ValueError("Invalid reference sample")
    if code is not None:
        sample = sample == code
    if np.any((sample < 0) | (sample > 1)):
        raise ValueError("Invalid annotation frequency")
    integrals = np.zeros(len(idx), float)
    integrals[inside] = sample
    return integrals.reshape(len(points), 125)


def side_containment(selection, grid, reference, reference_grid, transform, *, side, code=None):
    """Return the volume fraction without discarding out-of-field points."""
    scores = _memberships(selection, grid, reference, reference_grid, transform, side=side, code=code)
    if not len(scores):
        return None
    return float(scores.mean())


def containment_ceiling(selection, grid, reference, reference_grid, transform, *, side, code=None):
    """Reference-only upper bound. Never return voxel identities for downstream use."""
    from .nigral_reference import sample_count

    scores = _memberships(selection, grid, reference, reference_grid, transform, side=side, code=code)
    n = sample_count(grid, 96.)
    if len(scores) < n:
        return None
    subset = np.sort(scores.mean(1))[-n:]
    if code is not None:
        return float(np.rint(subset*125).sum()/(125*n))
    return float(subset.mean())


def rank_comparison(records, *, planned, baseline="core", comparators=("soft", "assisted")):
    """Compare matched equal-volume selections on two sides at two positions.

    A missing or undersized side must be represented as None. All scheduled
    cases contribute to success rates, including incomplete selections.
    """
    if len(records) != planned or planned < 2:
        raise ValueError("Incomplete scheduled cohort")
    result = {"planned": planned}
    if not comparators or baseline in comparators or len(set(comparators)) != len(comparators):
        raise ValueError("Require distinct named comparisons")
    for name in (baseline, *comparators):
        x = np.asarray([r[name] for r in records], float)
        if (x.shape != (planned, 2, 2) or np.isinf(x).any() or np.any((x < 0) | (x > 1))):
            raise ValueError("Need ordered position and side pairs in [0,1]")
        worst = 100*x.min(axis=(1, 2))
        sensitivity = 100*np.abs(x[:, 0]-x[:, 1]).mean(1)
        success = worst >= 75
        row = dict(complete=int(np.isfinite(worst).sum()), adequate=int(success.sum()),
                   worst_percent=_median(worst, 20261221), sensitivity_pp=_median(sensitivity, 20261221))
        if name == baseline:
            base, movement, passes = worst, sensitivity, success
        else:
            change = _median(worst-base, 20261221)
            shifts = _median(sensitivity-movement, 20261221)
            gains, losses = int((success & ~passes).sum()), int((passes & ~success).sum())
            improvement = (change["complete"] == planned and change["ci"][0] > 0
                           and gains > losses and shifts["median"] <= 1.)
            row.update(change_pp=change, sensitivity_change_pp=shifts, gained=gains,
                       lost=losses, improved=bool(improvement))
        result[name] = row
    return result


def posterior_reference_proxy(truth, affine, codes):
    """Descriptive posterior half in the manual image's native RAS coordinates.

    This is a geometric sensitivity metric, never a manual posterior label.
    """
    values = np.asarray(truth)
    grid = _affine(affine)
    if values.ndim != 3 or len(codes) != 2 or codes[0] == codes[1] or min(codes) <= 0:
        raise ValueError("Require two separate labeled sides")
    proxy = np.zeros(values.shape, dtype=np.uint8)
    for side, code in enumerate(codes, 1):
        points = np.argwhere(values == code)
        if not len(points):
            raise ValueError("Missing manual reference")
        y = points @ grid[1, :3] + grid[1, 3]
        take = y < np.median(y)
        if not take.any():
            raise ValueError("Cannot establish posterior extent")
        proxy[tuple(points[take].T)] = side
    return proxy


def posterior_comparison(records, *, planned, baseline="core", comparators=("soft", "assisted")):
    """Summarize side/position minima against a geometric proxy without a pass threshold."""
    if len(records) != planned or planned < 2:
        raise ValueError("Incomplete scheduled cohort")
    if not comparators or baseline in comparators or len(set(comparators)) != len(comparators):
        raise ValueError("Require distinct named comparisons")
    result = {}
    for name in (baseline, *comparators):
        x = np.asarray([r[name] for r in records], float)
        if x.shape != (planned, 2, 2) or np.any((x < 0) | (x > 1)):
            raise ValueError("Need ordered position and side pairs in [0,1]")
        worst = 100*x.min(axis=(1, 2))
        row = dict(worst_percent=_median(worst, 20261221))
        if name == baseline:
            base = worst
        else:
            delta = worst-base
            paired = _median(delta, 20261221)
            direction = "uncertain"
            if paired["complete"] == planned:
                if paired["ci"][0] > 0:
                    direction = "higher"
                elif paired["ci"][1] < 0:
                    direction = "lower"
            row.update(change_pp=paired, direction=direction, higher=int((delta > 1.e-9).sum()),
                       lower=int((delta < -1.e-9).sum()), tied=int((np.abs(delta) <= 1.e-9).sum()))
        result[name] = row
    return result
