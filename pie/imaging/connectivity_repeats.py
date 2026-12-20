"""CIFTI alignment and paired reliability over complete, matched sessions."""
import numpy as np
import nibabel as nib

from .cifti_correlation import _fisher
from .fmri_connectivity import network_means


def read_parcels(path, metadata, *, series=False):
    """Read native CIFTI in the order of the supplied 4S atlas table."""
    image = nib.load(path)
    if not isinstance(image, nib.Cifti2Image) or image.ndim != 2:
        raise ValueError("Expected a CIFTI matrix")
    names = metadata["label_7network"].fillna(metadata["label"]).tolist()
    if (not metadata["index"].is_unique or not metadata["label"].is_unique
            or not all(isinstance(n, str) and n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid atlas labels")
    data = np.asarray(image.dataobj, dtype=np.float64)
    for axis in (0, 1):
        mapping = image.header.get_axis(axis)
        if series and axis == 0:
            if not isinstance(mapping, nib.cifti2.SeriesAxis):
                raise ValueError("Missing time axis")
            continue
        if not isinstance(mapping, nib.cifti2.ParcelsAxis):
            raise ValueError("Missing parcel axis")
        order = {n: i for i, n in enumerate(mapping.name)}
        if len(order) != data.shape[axis] or set(order) != set(names):
            raise ValueError("CIFTI parcel mismatch")
        data = np.take(data, [order[n] for n in names], axis=axis)
    if np.isinf(data).any():
        raise ValueError("Infinite input")
    if not series and (np.any(np.abs(data) > 1) or
                       not np.array_equal(data, data.T, equal_nan=True)):
        raise ValueError("Bad correlation matrix")
    return data


def matched_networks(correlations, networks):
    """Compute equal-support network means with no response-dependent weights.

    The last two axes are parcels. Earlier axes can index people, visits or
    runs. Supply cortical parcels only. Any missing edge is dropped from
    every observation. Report the retained count so coverage is auditable.
    """
    x = np.asarray(correlations, dtype=float)
    n = len(networks)
    if (x.ndim < 3 or n < 2 or x.shape[-2:] != (n, n) or np.any(np.abs(x) > 1)
            or not np.array_equal(x, x.swapaxes(-1, -2), equal_nan=True)):
        raise ValueError("Invalid correlation panel")
    i, j = np.triu_indices(n, 1)
    edges = x.reshape(-1, n, n)[:, i, j]
    keep = np.isfinite(edges).all(axis=0)
    if not keep.any():
        raise ValueError("No shared edges")
    z = _fisher(edges)
    z[:, ~keep] = np.nan
    rows = [network_means(row, networks) for row in z]
    keys = sorted(rows[0])
    values = np.array([[row[k] for k in keys] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError("Network pair with no common finite edges")
    return values.reshape(*x.shape[:-2], -1), keys, int(keep.sum())


def _consistency(observations):
    """Two-visit ICC(3,1) by feature, centering each visit across participants."""
    centered = observations - observations.mean(axis=-3, keepdims=True)
    a, b = centered[..., 0, :], centered[..., 1, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * (a * b).sum(axis=-2) / (a*a + b*b).sum(axis=-2)


def run_averaging(panel, *, seed=20261220):
    """Paired bootstrap for a people × 2 visits × 2 runs × features array."""
    x = np.asarray(panel, float)
    if (x.ndim != 4 or x.shape[0] < 3 or x.shape[1:3] != (2, 2)
            or not x.shape[3] or not np.isfinite(x).all()):
        raise ValueError("Need complete paired observations")
    arms = np.stack([x[:, :, 0], x[:, :, 1], x.mean(axis=2)])
    point = _consistency(arms)
    if not np.isfinite(point).all():
        raise ValueError("Unestimable feature")
    medians = np.median(point, axis=-1)
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(100):
        indices = rng.integers(len(x), size=(100, len(x)))
        boot = np.median(_consistency(arms[:, indices]), axis=-1)
        blocks.append(boot[:, np.isfinite(boot).all(axis=0)])
    draws = np.concatenate(blocks, axis=1)
    result = dict(n=len(x), features=x.shape[-1], valid_draws=draws.shape[1])

    def describe(value, samples):
        ci = np.percentile(samples, [2.5, 97.5]).tolist() if samples.size else None
        return dict(median=float(value), ci=ci)

    for i, name in enumerate(("first", "second", "average")):
        result[name] = dict(describe(medians[i], draws[i]), coefficients=point[i].tolist())
    result["gain"] = describe(medians[2] - medians[0], draws[2] - draws[0])
    result["passed"] = bool(draws.shape[1] >= 9500 and medians[2] >= .40
                            and result["gain"]["ci"][0] > 0)
    return result
