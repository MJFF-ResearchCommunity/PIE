"""Geometry-aware linear separation and grouped prediction interval calibration."""
import math

import numpy as np
from scipy.linalg import solve

from .regional_signal import UnresolvedRegion, _proportions, tissue_weights


def robust_weights(fractions, responses, slopes, *, noise_sd):
    """Minimum variance weights under a linearized random spatial perturbation.

    Slopes are derivatives of voxel fractions for the three translations,
    dilation and blur. Only out-of-fold tissue responses should be supplied.
    The covariance includes uncertainty in each spatial parameter shared
    across all voxels. The target is region zero.
    """
    x = _proportions(fractions)
    tissue_weights(x)
    b, d = np.asarray(responses, float), np.asarray(slopes, float)
    if (b.ndim != 2 or b.shape[0] != x.shape[1] or not b.shape[1]
            or d.shape != (5, *x.shape) or not np.isfinite(b).all() or not np.isfinite(d).all()
            or not np.isfinite(noise_sd) or noise_sd <= 0):
        raise ValueError("Invalid spatial uncertainty inputs")
    scales = np.array([.24, .24, .24, .025, .12])
    # Compress the many training frames to the response column space.
    root = np.linalg.qr(b.T, mode="reduced")[1].T / np.sqrt(b.shape[1])
    u = (scales[:, None, None]*(d @ root)).transpose(1, 0, 2).reshape(len(x), -1)
    # The common noise factor cancels from the constrained GLS weights.
    c = u.T @ u + noise_sd**2*np.eye(u.shape[1])
    cinv_x = x-u @ solve(c, u.T @ x, assume_a="pos")
    target = np.eye(x.shape[1])[0]
    weights = cinv_x @ solve(x.T @ cinv_x, target, assume_a="pos")
    if (not np.allclose(weights @ x, target, rtol=0., atol=1.e-8)
            or np.linalg.norm(weights) > 1.):
        raise UnresolvedRegion("uncertain_weights")
    sd = np.hypot(noise_sd*np.linalg.norm(weights), np.linalg.norm(weights @ u))
    return weights, float(sd)


def interval_multiplier(truth, estimated, scales, *, coverage=.95):
    """Split conformal quantile using one worst score per independent group.

    Rows are independent calibration anatomies. Columns are repeat positions.
    Missing estimates or scales are scored as infinite rather than dropped.
    """
    y, x, s = [np.asarray(a, float) for a in (truth, estimated, scales)]
    if (y.ndim != 1 or x.ndim != 2 or x.shape[0] != len(y) or min(x.shape) < 1
            or s.shape != x.shape or not np.isfinite(y).all() or np.any((y < 0) | (y > 1))
            or not 0 < coverage < 1):
        raise ValueError("Invalid calibration panel")
    k = math.ceil((len(y)+1)*coverage)
    if k > len(y):
        raise UnresolvedRegion("insufficient_calibration")
    good = np.isfinite(x) & np.isfinite(s) & (s > 0) & (x >= 0) & (x <= 1)
    scores = np.full_like(s, np.inf)
    np.divide(np.abs(x-y[:, None]), s, out=scores, where=good)
    bound = np.sort(scores.max(1))[k-1]
    if not np.isfinite(bound):
        raise UnresolvedRegion("missing_calibration")
    return float(bound)


def fraction_interval(estimate, scale, multiplier):
    """A clipped interval for a bounded signal fraction."""
    if (not np.isfinite([estimate, scale, multiplier]).all()
            or not 0 <= estimate <= 1 or scale <= 0 or multiplier < 0):
        raise ValueError("Invalid interval inputs")
    radius = scale*multiplier
    return max(0., estimate-radius), min(1., estimate+radius)
