"""Participant-level comparisons for independent repeat pairs and method variants."""
import numpy as np


def paired_errors(first, second, *, variant_first=None, variant_second=None, seed=20261219):
    """Summarize signed change and absolute errors on identical paired support.

    Inputs are aligned 1D arrays with one entry per expected participant.
    Missing values are NaN. The variant must cover exactly the same people.
    """
    if (variant_first is None) != (variant_second is None):
        raise ValueError("Both variant measurements are required")
    compare = variant_first is not None
    variant = (variant_first, variant_second) if compare else (first, second)
    a, b, c, d = [np.asarray(x, float) for x in (first, second, *variant)]
    if (a.ndim != 1 or a.size == 0 or any(x.shape != a.shape or np.isinf(x).any()
                                          for x in (a, b, c, d))):
        raise ValueError("Expected aligned repeat vectors")
    keep = np.isfinite(a) & np.isfinite(b)
    if not np.array_equal(keep, np.isfinite(c) & np.isfinite(d)):
        raise ValueError("Different paired support")
    n = int(keep.sum())
    result = dict(expected=len(a), pairs=n, complete=n == len(a))
    if n < 2:
        return result
    index = np.random.default_rng(seed).integers(0, n, size=(10000, n))

    def median_summary(y):
        draws = np.median(y[index], axis=1)
        return dict(median=float(np.median(y)), ci95=np.percentile(draws, [2.5, 97.5]).tolist())

    x, y = (b - a)[keep], (d - c)[keep]
    estimates = [("original", x)]
    if compare:
        estimates.append(("variant", y))
    for key, diff in estimates:
        result[key] = dict(bias=float(diff.mean()),
                           limits=(diff.mean() + np.array([-1.96, 1.96]) * diff.std(ddof=1)).tolist(),
                           absolute=median_summary(np.abs(diff)))
    if compare:
        result["absolute_change"] = median_summary(np.abs(y) - np.abs(x))
    return result
