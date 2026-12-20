"""Independent participant-level evaluation against ordinal MRI quality ratings."""
import numpy as np
from scipy.stats import rankdata

from .motion_calibration import _ids, _protocol


def _unit_ranks(values):
    ranks = rankdata(values, axis=-1, method="average")
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    return centered / np.where(norm > 0, norm, np.nan)


def ordinal_review(people, scores, grades, *, protocols, higher_grade_is_worse,
                   expected, seed=20261219):
    """Assess one sequence and correction arm, with one row per person.

    Scores must increase with suspected degradation. Use the independent
    reader's documented scale direction. Preserve missing scores/grades as
    NaNs. All rows, including incomplete rows, count toward the inventory.
    The one-sided Monte Carlo test permutes participants under exchangeability.
    Bootstrap intervals condition on the observed sample and fixed score.
    """
    keys = _ids(people)
    names = [_protocol(p) for p in protocols]
    if (len(set(keys)) != len(keys) or len(keys) != expected
            or len(names) != len(keys) or len(set(names)) != 1):
        raise ValueError("Need one observation per person and a single protocol and arm")
    if not isinstance(higher_grade_is_worse, bool):
        raise ValueError("Specify the documented grade direction")
    x, y = np.asarray(scores, dtype=float), np.asarray(grades, dtype=float)
    if (x.shape != (expected,) or y.shape != x.shape
            or np.isinf(x).any() or np.isinf(y).any()
            or not np.isin(y[~np.isnan(y)], [1, 2, 3, 4, 5]).all()):
        raise ValueError("Expected scalar scores and five-level grades, NaN for missing")
    complete = np.isfinite(x) & np.isfinite(y)
    info = dict(expected=len(keys), complete=int(complete.sum()),
                missing_scores=int(np.isnan(x).sum()), missing_grades=int(np.isnan(y).sum()),
                rho=None, one_sided_p=None, ci95=None)
    x, y = x[complete], y[complete]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return info
    if not higher_grade_is_worse:
        y = -y
    a, b = _unit_ranks(x), _unit_ranks(y)
    rho = float(np.sum(a*b))
    rng = np.random.default_rng(seed)
    extreme = 0
    boot = []
    # Use bounded batches. Re-rank each bootstrap draw to handle ties.
    for _ in range(100):
        null = rng.permuted(np.broadcast_to(b, (100, len(b))), axis=1)
        extreme += int(np.count_nonzero((null*a).sum(axis=1) >= rho - 1.e-12))
        idx = rng.integers(len(x), size=(100, len(x)))
        sample = (_unit_ranks(x[idx]) * _unit_ranks(y[idx])).sum(axis=1)
        boot.extend(sample[np.isfinite(sample)])
    info.update(rho=float(np.clip(rho, -1, 1)), one_sided_p=(extreme + 1) / 10001,
                valid_bootstrap=len(boot))
    if len(boot) >= 9500:
        info["ci95"] = np.clip(np.percentile(boot, [2.5, 97.5]), -1, 1).tolist()
    return info
