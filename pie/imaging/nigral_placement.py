"""Local T1 alignment and posterior sampling under physical position uncertainty."""
from itertools import product

import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve

from .individual_nigra import CROP, require_grid
from .nigral_reference import fixed_volume, sample_count
from .nigral_sampling import MANUAL, ORIGIN, _rigid, project_posterior
from .nigral_transfer import resample_registered_t1, scaled_t1


def _window_sum(data, shape):
    """Sum all fully contained cuboids, without padding the image values."""
    for axis, size in enumerate(shape):
        data = np.moveaxis(data, axis, 0)
        total = np.cumsum(data, axis=0, dtype=np.float64)
        total[size:] = total[size:] - total[:-size]
        data = np.moveaxis(total[size-1:], 0, axis)
    return data


def local_translation(template, search):
    """Normalized correlation on equal-size windows. Return offset from center in voxels."""
    t, x = np.asarray(template, float), np.asarray(search, float)
    if t.ndim != 3 or x.ndim != 3 or not np.isfinite(t).all() or not np.isfinite(x).all():
        raise ValueError("Expected finite template and search volumes")
    extra = np.subtract(x.shape, t.shape)
    if min(t.shape) < 3 or (extra < 0).any() or (extra % 2).any() or np.ptp(t) == 0:
        raise ValueError("Need a nonconstant patch centered in the search volume")
    t = t - t.mean()
    x = x - x.mean()
    var = _window_sum(x*x, t.shape) - _window_sum(x, t.shape)**2 / t.size
    good = var > np.finfo(float).eps * t.size * np.max(x*x) * 32
    corr = np.full(var.shape, -np.inf)
    cross = fftconvolve(x, t[::-1, ::-1, ::-1], mode="valid")
    corr[good] = cross[good] / np.sqrt((t*t).sum() * var[good])
    center = extra // 2
    peak = np.unravel_index(np.argmax(corr), corr.shape)
    if (not np.isfinite(corr[tuple(center)]) or corr[peak] <= 0.
            or np.count_nonzero(np.isclose(corr, corr[peak], atol=1.e-10, rtol=0)) != 1):
        raise ValueError("Insufficient contrast or ambiguous registration")
    return np.subtract(peak, center), float(corr[tuple(center)]), float(corr[peak])


def refine_t1(reference, anatomical, initial):
    """Refine the sampling map for the model's central patch only, without DWI input."""
    require_grid(reference)
    aligned = resample_registered_t1(reference, anatomical, _rigid(initial))
    radius = np.array([15, 15, 5])
    border = np.array([18, 18, 7])
    start = np.array([s.start for s in CROP]) - border
    stop = np.array([s.stop for s in CROP]) + border
    center = tuple(map(slice, start, stop))
    search = tuple(map(slice, start-radius, stop+radius))
    delta, before, after = local_translation(np.asarray(reference.dataobj)[center], scaled_t1(aligned)[search])
    # Moving intensities at x + delta match the template at x. Compose on the right.
    step = np.eye(4)
    step[:3, 3] = reference.affine[:3, :3] @ delta
    return initial @ step, dict(offset_mm=step[:3, 3].tolist(), before=before, after=after,
                                 at_limit=bool((np.abs(delta) == radius).any()))


def posterior_core(patch, source_affine, target_shape, target_affine, to_source, *,
                   volume_mm3=96., sigma_mm=1., brain=None):
    """Compare same-volume posterior cores. Candidate membership is never expanded.

    Smooth each predicted whole side in physical units to approximate Gaussian
    registration uncertainty. Integrate on a 4³ subgrid per diffusion voxel.
    Undersized sides remain empty, consistent with the fixed-volume selection.
    """
    if not np.isscalar(sigma_mm) or not np.isfinite(sigma_mm) or sigma_mm <= 0:
        raise ValueError("Position uncertainty must be positive")
    labels, qc = project_posterior(patch, source_affine, target_shape, target_affine,
                                   to_source, occupancy=True, brain=brain)
    counts = qc["occupancy"]
    fixed = fixed_volume(labels, counts, target_affine, volume_mm3=volume_mm3)
    n = sample_count(target_affine, volume_mm3)
    mapping = np.linalg.inv(source_affine) @ to_source @ target_affine
    sigma = sigma_mm / np.linalg.norm(np.asarray(source_affine)[:3, :3], axis=0)
    offsets = (np.array(list(product(range(4), repeat=3))) + .5) / 4. - .5
    core = np.zeros_like(labels)
    for side, code in enumerate(MANUAL, 101):
        points = np.argwhere(labels == side)
        if len(points) < n:
            continue
        density = gaussian_filter((np.asarray(patch) == code).astype(float), sigma, mode="constant")
        where = apply_affine(mapping, points[:, None, :] + offsets) - ORIGIN
        prob = map_coordinates(density, where.transpose(2, 0, 1), order=1, mode="grid-constant").mean(1)
        posterior = counts[labels[labels > 0] == side, 0].astype(int)
        order = np.lexsort((np.arange(len(points)), -posterior, -np.round(prob, 12)))
        core[tuple(points[order[:n]].T)] = side
    return {"full": labels, "fixed": fixed, "core": core}, qc
