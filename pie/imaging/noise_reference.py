"""Compare magnitude-image proxies with separately acquired noise measurements."""
import numpy as np
from scipy.optimize import brentq

from .coordinate_observations import background_scale, baseline_fluctuation, rank_association


def rayleigh_mad():
    """Population median absolute deviation for Rayleigh scale one."""
    m = np.sqrt(2.*np.log(2.))

    def difference(d):
        return np.exp(-.5*(m-d)**2)-np.exp(-.5*(m+d)**2)-.5

    return brentq(difference, 0., m)


def central_values(data):
    y = np.asarray(data)
    if y.ndim != 4 or min(y.shape[:3]) < 7 or not y.shape[3]:
        raise ValueError("Expected a 4D series with central support")
    box = tuple(slice(n//2-h, n//2+h+1) for n, h in zip(y.shape[:3], (3, 3, 2), strict=True))
    return y[box].reshape(245, -1)


def magnitude_reference(data):
    """Approximate single-channel noise scale in the center and at corners.

    Noise data must be scaled magnitude images with excitation off. Converting
    a median assumes Rayleigh statistics. This does not estimate coil count.
    """
    y = np.asarray(data)
    center = central_values(y)
    if not np.isfinite(y).all() or (center <= 0).mean() > .5:
        raise ValueError("Invalid central noise data")
    m = np.sqrt(2.*np.log(2.))
    indices = [np.r_[0:n//10, n-n//10:n] for n in y.shape[:3]]
    corners = y[np.ix_(*indices)]
    corner = None
    if min(y.shape[:3]) >= 10 and np.all((corners > 0).mean(axis=(0, 1, 2)) >= .5):
        corner = float(np.median(corners[corners > 0])/m)
    return float(np.median(center)/m), corner


def noise_comparison(data, bvals, noise):
    y, b, ref = np.asarray(data), np.asarray(bvals, float), np.asarray(noise)
    if (y.ndim != 4 or y.shape[:-1] != ref.shape[:-1] or ref.ndim != 4
            or b.shape != (y.shape[-1],) or not np.isfinite(b).all() or np.any(b < 0)
            or np.count_nonzero(b <= 5) < 2 or not np.any(b > 50)
            or np.any((b > 5) & (b <= 50)) or not np.isfinite(y).all()):
        raise ValueError("Incompatible measurements or missing baselines")
    central, corners = magnitude_reference(ref)
    scales = [background_scale(y[..., j]) for j in np.flatnonzero(b > 50)]
    background = None
    if None not in scales:
        background = float(np.median(scales)/(1.4826*rayleigh_mad()))
    baseline = central_values(y)[:, b <= 5]
    level = baseline_fluctuation(baseline)*float(np.median(baseline))
    return dict(center=central, corners=corners, background=background,
                difference=level, missing=scales.count(None), volumes=len(scales))


def quality_comparison(rows, method, reference):
    """Rank and calibration are separate endpoints. Require complete coverage."""
    pairs = [(r[method], r[reference]) for r in rows if r[method] is not None and r[reference] is not None]
    if any(not np.isfinite([a, b]).all() or a < 0 or b <= 0 for a, b in pairs):
        raise ValueError("Invalid proxy or reference")
    a, b = np.asarray(pairs, float).reshape(-1, 2).T
    rho = rank_association(a, b, required=3)
    error = float(np.median(np.abs(a/b-1.))) if pairs else None
    passed = len(pairs) == len(rows) and rho is not None and rho >= .70 and error <= .20
    return dict(n=len(pairs), rho=rho, relative_error=error, passed=passed)


def split_noise_reference(noise):
    """Compare alternating disjoint halves of one magnitude reference series."""
    y = np.asarray(noise)
    if y.ndim != 4 or y.shape[-1] < 4 or y.shape[-1] % 2:
        raise ValueError("Require two equally sized noise subsets")
    odd = magnitude_reference(y[..., ::2])[0]
    even = magnitude_reference(y[..., 1::2])[0]
    return dict(odd=odd, even=even)
