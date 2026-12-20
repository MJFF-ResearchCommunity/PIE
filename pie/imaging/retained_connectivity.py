"""Cortical connectivity on explicitly matched support and retained duration."""
import numbers

import numpy as np
from scipy.sparse import csr_matrix

from .fmri_connectivity import network_means


def cortical_series(series, atlas, indices):
    """Average surface signals by atlas, matching hemisphere and vertex number.

    The row positions of cortical vertices need not agree between CIFTIs.
    Exclude the medial wall and noncortical structures, never missing parcels.
    """
    import nibabel as nib
    if not all(isinstance(x, nib.Cifti2Image) for x in (series, atlas)):
        raise ValueError("CIFTI inputs required")
    if not (isinstance(series.header.get_axis(0), nib.cifti2.SeriesAxis)
            and isinstance(atlas.header.get_axis(0), nib.cifti2.LabelAxis) and atlas.shape[0] == 1):
        raise ValueError("Expected time series and one label map")
    targets = np.asarray(indices)
    if (targets.ndim != 1 or not len(targets) or targets.dtype.kind not in "iu"
            or np.any(targets <= 0) or len(targets) != len(set(targets))):
        raise ValueError("Invalid cortical atlas IDs")
    idx = {i: pos for pos, i in enumerate(targets)}
    source, labels = [im.header.get_axis(1) for im in (series, atlas)]
    values = np.asarray(atlas.dataobj)[0]
    if not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all():
        raise ValueError("Nonintegral labels")
    rows, cols = [], []
    for side in ("LEFT", "RIGHT"):
        name = "CIFTI_STRUCTURE_CORTEX_" + side
        if name not in source.nvertices or source.nvertices[name] != labels.nvertices.get(name):
            raise ValueError("Mismatched surface mesh")
        ii, jj = np.flatnonzero(source.name == name), np.flatnonzero(labels.name == name)
        for axis, positions in ((source, ii), (labels, jj)):
            v = axis.vertex[positions]
            if len(np.unique(v)) != len(v) or (v < 0).any() or (v >= axis.nvertices[name]).any():
                raise ValueError("Invalid surface mapping")
        table = np.zeros(labels.nvertices[name], dtype=int)
        table[labels.vertex[jj]] = values[jj]
        matched = table[source.vertex[ii]]
        take = np.isin(matched, targets)
        rows.extend(idx[j] for j in matched[take])
        cols.extend(ii[take])
    count = np.bincount(rows, minlength=len(targets))
    if not np.all(count):
        raise ValueError("Empty cortical parcel")
    reducer = csr_matrix((1. / count[rows], (rows, cols)), shape=(len(count), series.shape[1]))
    return (reducer @ np.asarray(series.dataobj).T).T, count


def retained_rows(signals, mask):
    """Accept dense or already compacted timeseries only with an exact mask match."""
    data, keep = np.asarray(signals), np.asarray(mask)
    if (data.ndim != 2 or keep.ndim != 1 or not np.isin(keep, (0, 1)).all()
            or not np.any(keep)):
        raise ValueError("Invalid retention mask")
    if len(data) == len(keep):
        data = data[keep.astype(bool)]
    elif len(data) != keep.sum():
        raise ValueError("Mask and series disagree")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite retained signal")
    return data


def window_features(signals, networks, *, tr=None, minutes=None):
    """Pearson connectivity and mean Fisher z for each network pair."""
    data = np.asarray(signals, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(networks):
        raise ValueError("Expected frames by cortical parcels")
    if minutes is not None:
        if not all(isinstance(v, numbers.Real) and np.isfinite(v) and v > 0 for v in (tr, minutes)):
            raise ValueError("Expected positive duration and TR")
        frames = int(np.ceil(minutes * 60 / tr))
        if frames > len(data):
            raise ValueError("Too few retained frames")
        data = data[:frames]
    if len(data) < 3 or not np.isfinite(data).all() or (np.ptp(data, axis=0) == 0).any():
        raise ValueError("Invalid cortical signal")
    r = np.corrcoef(data.T)[np.triu_indices(len(networks), 1)]
    z = np.arctanh(np.clip(r, -1. + 1e-7, 1. - 1e-7))
    if not np.isfinite(z).all():
        raise ValueError("Undefined correlation")
    values = network_means(z, networks)
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Incomplete network pair")
    return np.array([values[k] for k in sorted(values)])


def motion_indices(fd, frame_count, rng, *, cutoff=.20):
    """Return observation, low-motion and equal-count random frame indices."""
    d = np.asarray(fd, float)
    if (d.shape != (frame_count,) or (d < 0).any() or np.isinf(d).any()
            or not np.isfinite(cutoff) or cutoff < 0):
        raise ValueError("Invalid frame displacement or frame alignment")
    observed = np.flatnonzero(np.isfinite(d))
    kept = np.flatnonzero(d <= cutoff)
    sample = np.sort(rng.choice(observed, len(kept), replace=False))
    return observed, kept, sample


def consistency(panel):
    """ICC(3,1) across repeated sessions, last axes person, session, feature."""
    a = np.asarray(panel, float)
    if a.ndim < 3 or min(a.shape[-3:-1]) < 2 or not np.isfinite(a).all():
        raise ValueError("Need at least two complete people and sessions")
    k = a.shape[-2]
    centered = a - a.mean(axis=-3, keepdims=True)
    person = centered.mean(axis=-2, keepdims=True)
    between = k * (person * person).sum(axis=(-3, -2))
    within = ((centered - person)**2).sum(axis=(-3, -2)) / (k - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (between - within) / (between + (k - 1)*within)


def paired_reliability(panels, contrasts, *, seed=20261220):
    """Median network ICC with a joint person bootstrap for matched conditions."""
    names = list(panels)
    x = np.stack([panels[k] for k in names])
    if x.ndim != 4 or x.shape[1] < 2 or not x.shape[-1]:
        raise ValueError("Expected matched condition panels")
    point = consistency(x)
    if not np.isfinite(point).all():
        raise ValueError("Unestimable feature")
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(100):
        ids = rng.integers(x.shape[1], size=(100, x.shape[1]))
        block = np.median(consistency(x[:, ids]), axis=-1)
        blocks.append(block[:, np.isfinite(block).all(axis=0)])
    boot = np.concatenate(blocks, axis=1)
    med = np.median(point, axis=-1)
    def stats(value, draws):
        return dict(median=float(value),
                    ci=np.percentile(draws, [2.5, 97.5]).tolist() if len(draws) else None)
    out = {name: stats(med[i], boot[i]) for i, name in enumerate(names)}
    for lhs, rhs in contrasts:
        i, j = names.index(lhs), names.index(rhs)
        out[lhs + "-" + rhs] = stats(med[i]-med[j], boot[i]-boot[j])
    return dict(n=x.shape[1], repeats=x.shape[2], pairs=x.shape[3],
                valid_draws=boot.shape[1], metrics=out)
