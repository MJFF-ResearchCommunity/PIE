"""Repeatability of named, acquired shell pairs with a common denominator."""
from collections import Counter

import numpy as np

from .diffusion_repeats import bilateral_fraction
from .nigral_agreement import _median, scanner_agreement
from .robust_water import fit_robust_water


def region_result(fit, sides):
    """Count invalid tensors and boundary estimates before reducing by side."""
    f, valid = fit["f"], fit["physical"]
    return dict(bilateral_fraction(f, valid, sides), counts=fit["counts"],
                low=int(np.sum(valid & (f <= .001))), high_limit=int(np.sum(valid & (f >= .999))))


def shell_pair(signal, bvals, bvecs, sides, shells, *, references, directions):
    """Subset the aligned, run-normalized acquisition without substituting nearby weights."""
    b, v, y = np.asarray(bvals), np.asarray(bvecs), np.asarray(signal)
    if (len(shells) != 2 or not 50 < shells[0] < shells[1] <= 2050
            or b.ndim != 1 or v.shape != (3, len(b)) or y.shape != (len(sides), len(b))
            or not np.isfinite(b).all() or np.any(b < 0) or (b == 0).sum() != references
            or any((b == weight).sum() != directions for weight in shells)):
        raise ValueError("Acquired shell pair, count or dimensions differ from plan")
    selected = np.isin(b, [0, *shells])
    return region_result(fit_robust_water(y[:, selected], b[selected], v[:, selected], loss="linear"), sides)


def arm_report(rows, arms, contrasts, *, seed=20261221):
    """Rows in participant × two visits order. Missing measurements remain in the denominator."""
    if len(rows) < 4 or len(rows) % 2 or any(set(row) != set(arms) for row in rows):
        raise ValueError("Require both visit records and all named arms, including failures")
    stats, errors = {}, {}
    for key in arms:
        group = [r[key] for r in rows]
        means = np.array([s["mean"] if s else np.nan for s in group], float).reshape(-1, 2)
        errors[key] = np.abs(100. * (means[:, 1] - means[:, 0]))
        reasons = Counter()
        for s in group:
            if s:
                reasons.update(s["counts"])
        stats[key] = dict(agreement=scanner_agreement(means, seed=seed),
                          measured=int(np.isfinite(means).sum()), fits=dict(reasons),
                          unavailable_before_fit=group.count(None),
                          low=sum(s["low"] for s in group if s),
                          high_limit=sum(s["high_limit"] for s in group if s))
    changes = {a + "_minus_" + b: _median(errors[a] - errors[b], seed) for a, b in contrasts}
    return dict(arms=stats, paired_error_change=changes)
