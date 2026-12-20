"""Test a row-alignment explanation for Workbench product rounding.

Only a diagnostic of released data. The constraints use the reference and
must never determine the arithmetic of a predictive feature.
"""
import numpy as np

from .cifti_correlation import _upper, compare_edges


def vector_correlations(signals):
    """Return two fixed arithmetic paths, with zero and four scalar products first."""
    a = np.asarray(signals, dtype=np.float32)
    if a.ndim != 2 or len(a) < 4 or np.isinf(a).any():
        raise ValueError("Expected at least four observations")
    keep = ~np.isnan(a).all(axis=0)
    x = a[:, keep].copy()
    if keep.sum() < 2 or not np.isfinite(x).all() or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Insufficient data or partial missingness")
    x -= x.mean(axis=0, dtype=np.float64).astype(np.float32)
    norm = np.sqrt(np.sum(x*x, axis=0, dtype=np.float64)).astype(np.float32)
    denominator = np.outer(norm, norm)
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("Unrepresentable correlation")
    stop = len(x) - len(x) % 4

    def compute(start):
        total = np.zeros(denominator.shape, np.float64)
        for frame in x[:start]:
            total += np.outer(frame, frame)
        lanes = np.zeros((4, *total.shape), np.float64)
        for i in range(start, stop):
            frame = x[i].astype(np.float64)
            lanes[i % 4] += np.outer(frame, frame)
        total += (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
        for frame in x[stop:]:
            total += np.outer(frame, frame)
        out = np.full((len(keep), len(keep)), np.nan, np.float32)
        out[np.ix_(keep, keep)] = np.clip(total / denominator, -1., 1.)
        np.fill_diagonal(out, np.where(keep, 1., np.nan))
        return out

    return compute(0), compute(4)


def prefix_consistency(zero, four, reference):
    """Check whether one binary offset per parcel explains a whole matrix."""
    masks = [compare_edges(x, reference)["mask"] for x in (zero, four)]
    q = _upper(reference)
    finite = np.isfinite(q)
    z, f = (_upper(x) == q for x in (zero, four))
    required = f & ~z
    forbidden = z & ~f
    i, j = np.triu_indices(len(reference), 1)
    marked = np.zeros(len(reference), bool)
    marked[i[required]] = True
    marked[j[required]] = True
    conflicts = forbidden & marked[i] & marked[j]
    missed = finite & ~z & ~f
    return dict(mask=all(masks), edges=int(finite.sum()), both=int((z & f).sum()),
                only_zero=int(forbidden.sum()), only_four=int(required.sum()),
                neither=int(missed.sum()), conflicts=int(conflicts.sum()), forced=int(marked.sum()),
                compatible=bool(all(masks) and finite.any() and not conflicts.any() and not missed.any()))


def eight_frame_pearson(signals):
    """Unweighted CIFTI Pearson with promoted blocks of eight and a float32 tail.

    A fixed implementation choice, independent of any reference matrix.
    Double-precision lane sums use the available BLAS implementation.
    """
    x = np.asarray(signals, dtype=np.float32)
    if x.ndim != 2 or len(x) < 3 or np.isinf(x).any():
        raise ValueError("Expected at least three observations")
    keep = ~np.isnan(x).all(axis=0)
    x = x[:, keep].copy()
    if keep.sum() < 2 or not np.isfinite(x).all() or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Insufficient data or partial missingness")
    x -= x.mean(axis=0, dtype=np.float64).astype(np.float32)
    norms = np.sqrt(np.sum(x*x, axis=0, dtype=np.float64)).astype(np.float32)
    denominator = np.outer(norms, norms)
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("Unrepresentable correlation")
    stop = len(x) - len(x) % 8
    lanes = []
    for k in range(8):
        v = np.ascontiguousarray(x[k:stop:8], dtype=np.float64)
        lanes.append(v.T @ v)
    for count in (4, 2, 1):
        for k in range(count):
            lanes[k] += lanes[k + count]
    total = lanes[0]
    for frame in x[stop:]:
        total += np.outer(frame, frame)
    result = np.full((len(keep), len(keep)), np.nan, np.float32)
    result[np.ix_(keep, keep)] = np.clip(total / denominator, -1, 1)
    np.fill_diagonal(result, np.where(keep, 1., np.nan))
    return result
