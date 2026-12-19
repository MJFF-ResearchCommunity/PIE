"""Person-level repeatability and cross-system agreement for positive MRI volumes.

Coordinates are labelled columns in acquisition order and rows are unique people.
The same bootstrap rows are used for an optional matched comparator.
"""
from itertools import combinations

import numpy as np
import pandas as pd


def _checked_frame(data):
    if (not isinstance(data, pd.DataFrame) or data.shape[1] < 2 or len(data) < 2 or
            not data.index.is_unique or not data.columns.is_unique or data.index.hasnans or
            data.columns.hasnans or any(not isinstance(k, str) or not k.strip() for k in data.columns)):
        raise ValueError("Supply unique people and named acquisition columns")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("All paired volumes must be positive and finite")
    return values


def _icc_a1(x):
    """Two-way single-measure absolute agreement, over the last two axes."""
    n, k = x.shape[-2:]
    grand = x.mean(axis=(-1, -2), keepdims=True)
    person = x.mean(axis=-1, keepdims=True)
    system = x.mean(axis=-2, keepdims=True)
    ms_person = k * np.sum((person - grand)**2, axis=(-1, -2)) / (n - 1)
    ms_system = n * np.sum((system - grand)**2, axis=(-1, -2)) / (k - 1)
    ms_error = np.sum((x - person - system + grand)**2, axis=(-1, -2)) / ((n - 1) * (k - 1))
    denom = ms_person + (k - 1) * ms_error + k * (ms_system - ms_error) / n
    # A sample containing only copies of a single person cannot identify the ICC.
    ok = (denom > 0) & (np.ptp(x, axis=-2) > 0).any(axis=-1)
    return np.divide(ms_person - ms_error, denom, out=np.full(np.shape(denom), np.nan), where=ok)


def _indices(n, strata, seed, draws):
    rng = np.random.default_rng(seed)
    index = np.empty((draws, n), dtype=int)
    for level in sorted(set(strata)):
        positions = np.flatnonzero(strata == level)
        index[:, positions] = rng.choice(positions, size=(draws, len(positions)))
    return index


def _interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def _spread(x):
    # Exactly the absolute symmetric percentage difference for two columns.
    return 100 * np.ptp(x, axis=1) / x.mean(axis=1)


def _describe(x, columns, idx):
    spreads = _spread(x)
    icc = float(_icc_a1(x))
    # Limit the temporary 3D array for large panels.
    draws = np.concatenate([_icc_a1(x[chunk]) for chunk in np.array_split(idx, 50)])
    valid = draws[np.isfinite(draws)]
    pairs = []
    for j, k in combinations(range(len(columns)), 2):
        diff_ml = (x[:, k] - x[:, j]) / 1000.
        pct = 200 * (x[:, k] - x[:, j]) / (x[:, k] + x[:, j])
        pairs.append(dict(start=columns[j], end=columns[k], mean_pct=float(pct.mean()),
                          median_abs_pct=float(np.median(np.abs(pct))),
                          mean_ml=float(diff_ml.mean()),
                          limits_ml=(diff_ml.mean() + np.array([-1., 1.]) *
                                     1.96 * diff_ml.std(ddof=1)).tolist()))
    return dict(n=int(len(x)), median_pct=float(np.median(spreads)),
                median_ci95=_interval(np.median(spreads[idx], axis=1)),
                max_pct=float(spreads.max()),
                median_cv_pct=float(np.median(100 * x.std(axis=1, ddof=1) / x.mean(axis=1))),
                within3=int((spreads <= 3).sum()), within5=int((spreads <= 5).sum()),
                icc_a1=icc if np.isfinite(icc) else None, icc_draws=int(len(valid)),
                icc_ci95=_interval(valid) if len(valid) >= 9500 else None, pairs=pairs)


def volume_stability(volumes, *, comparator=None, strata=None, seed=20261224):
    """Describe within-person stability in mm³ without silently deleting rows.

    Pass a DataFrame with distinct participant keys and a column per condition.
    Rows are sorted by key. Supply an identically labelled comparator in mm³
    or a Series of strata indexed by the same people to preserve sampling blocks.
    Contrast is median of paired differences in range, in percentage points.
    ICC(A,1) assumes the column conditions are shared across people. With mixed
    protocols, interpret the result conditional on the selected conditions.
    """
    _checked_frame(volumes)
    ordered = volumes.sort_index()
    x = ordered.to_numpy(dtype=float)
    if strata is None:
        labels = np.zeros(len(x), dtype=int)
    else:
        if (not isinstance(strata, pd.Series) or not strata.index.is_unique or
                len(strata) != len(x) or strata.reindex(ordered.index).isna().any()):
            raise ValueError("Need one resampling stratum for every person")
        labels = strata.reindex(ordered.index).astype(str).to_numpy()
    idx = _indices(len(x), labels, seed, 10000)
    report = dict(estimate=_describe(x, list(ordered.columns), idx))
    if comparator is not None:
        _checked_frame(comparator)
        if (not comparator.columns.equals(ordered.columns) or
                not comparator.sort_index().index.equals(ordered.index)):
            raise ValueError("Comparator must have identical people and acquisition order")
        other = comparator.loc[ordered.index].to_numpy(dtype=float)
        report["comparator"] = _describe(other, list(ordered.columns), idx)
        delta = _spread(x) - _spread(other)
        report["paired_change_pp"] = dict(median=float(np.median(delta)),
                                          ci95=_interval(np.median(delta[idx], axis=1)),
                                          lower=int((delta < 0).sum()), tied=int((delta == 0).sum()))
    return report
