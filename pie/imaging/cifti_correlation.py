"""Audit unweighted Workbench-style correlations on exported CIFTI time series.

This opt-in path reproduces legacy storage precision. It leaves the float64
feature path unchanged. Arrays are retained frames by parcels.
"""
import numpy as np

from .fmri_connectivity import network_means
from .rest_audit import _table


def cifti_pearson(series, *, products):
    """Return float32 Pearson correlations with explicit product precision.

    Promoted products use double operands. Single products use float32.
    Block4 uses promoted products on complete groups of four frames and
    single products on the remainder, assuming no alignment prefix.
    All accumulate in double. Fully missing parcels retain missing rows.
    """
    if products not in ("promoted", "single", "block4"):
        raise ValueError("Specify a supported product precision")
    a = np.asarray(series, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 3 or np.isinf(a).any():
        raise ValueError("Expected at least three frames and finite or missing signals")
    use = ~np.isnan(a).all(axis=0)
    if use.sum() < 2 or not np.isfinite(a[:, use]).all():
        raise ValueError("Insufficient parcels or partial gaps")
    # Round separately at each stage including the product of the norms.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x = np.ascontiguousarray(a[:, use].T, dtype=np.float32)
        if (x == x[:, :1]).all(axis=1).any() or not np.isfinite(x).all():
            raise ValueError("Constant or unrepresentable float32 parcel")
        x -= x.mean(axis=1, dtype=np.float64, keepdims=True).astype(np.float32)
        norm = np.sqrt(np.sum(x * x, axis=1, dtype=np.float64)).astype(np.float32)
        denominator = norm[:, None] * norm
        if not np.isfinite(denominator).all() or np.any(denominator <= 0):
            raise ValueError("Unrepresentable centered norm")
        if products != "single":
            stop = x.shape[1]
            if products == "block4":
                stop -= stop % 4
            y = x[:, :stop].astype(np.float64)
            cross = y @ y.T
            for col in x[:, stop:].T:
                cross += np.outer(col, col)
        else:
            # Do not allocate an N parcels x N parcels x T array.
            cross = np.empty(denominator.shape, dtype=np.float64)
            for i, row in enumerate(x):
                cross[i, :i + 1] = np.sum(x[:i + 1] * row, axis=1, dtype=np.float64)
                cross[:i, i] = cross[i, :i]
        values = cross / denominator
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite correlation")
    np.fill_diagonal(values, 1.)
    result = np.full((len(use), len(use)), np.nan, dtype=np.float32)
    result[np.ix_(use, use)] = np.clip(values, -1, 1).astype(np.float32)
    return result


def _upper(matrix):
    return np.asarray(matrix, float)[np.triu_indices(len(matrix), 1)]


def _fisher(r):
    return np.arctanh(np.clip(r, -1 + 1e-7, 1 - 1e-7))


def compare_edges(predicted, reference):
    """Compare aligned matrices without imputing or rounding differences."""
    p, q = (np.asarray(x, float) for x in (predicted, reference))
    if p.ndim != 2 or p.shape[0] != p.shape[1] or q.shape != p.shape:
        raise ValueError("Expected aligned square matrices")
    for m in (p, q):
        if ((np.abs(m) > 1 + 1e-12).any()
                or not np.allclose(m, m.T, atol=1e-12, rtol=0, equal_nan=True)):
            raise ValueError("Invalid Pearson matrix")
    a, b = _upper(p), _upper(q)
    mask = np.isfinite(a)
    valid = mask & np.isfinite(b)
    same = np.array_equal(mask, np.isfinite(b))
    dr = np.abs(a[valid] - b[valid])
    dz = np.abs(_fisher(a[valid]) - _fisher(b[valid]))
    return dict(edges=len(dr), mask=bool(same), exact=int((dr == 0).sum()),
                outside=int((dz > 1e-6).sum()), max_r=float(dr.max()) if dr.size else None,
                max_z=float(dz.max()) if dz.size else None,
                passed=bool(same and dz.size and dz.max() <= 1e-6))


def aligned_cifti(timeseries, reference, labels):
    """Read and align a time series, Pearson reference and atlas by parcel name."""
    ts, ref, meta = [_table(p, precision="round_trip") for p in (timeseries, reference, labels)]
    ref = ref.set_index("Node")
    meta = meta.loc[meta["index"] > 0].sort_values("index")
    names = meta["name" if "name" in meta else "label"].tolist()
    if (not meta["index"].is_unique or not all(isinstance(n, str) and n.strip() for n in names)
            or len(names) != len(set(names)) or not ref.index.is_unique
            or any(set(keys) != set(names) for keys in (ts.columns, ref.columns, ref.index))):
        raise ValueError("Parcel label mismatch")
    signals = ts.loc[:, names].to_numpy(float)
    expected = ref.loc[names, names].to_numpy(float)
    return signals, expected, meta


def audit_cifti(timeseries, reference, labels, *, products):
    """Return comparison counts and aligned features derived from signals alone."""
    signals, expected, meta = aligned_cifti(timeseries, reference, labels)
    actual = cifti_pearson(signals, products=products)
    present = ~np.isnan(signals).all(axis=0)
    classic = np.full_like(expected, np.nan)
    classic[np.ix_(present, present)] = np.corrcoef(signals[:, present].T)
    stats = dict(classic=compare_edges(classic, expected), candidate=compare_edges(actual, expected))
    cortex = meta["network_label"].notna().to_numpy()
    fc = network_means(_fisher(_upper(actual[np.ix_(cortex, cortex)])),
                       meta.loc[cortex, "network_label"].tolist())
    return stats, _fisher(_upper(actual)), fc
