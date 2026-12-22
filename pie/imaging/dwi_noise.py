"""Local noise scales in native diffusion acquisition coordinates."""
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


@lru_cache(maxsize=128)
def _mp_median(ratio):
    # Under white Gaussian noise the nonzero covariance spectrum has MP law.
    # x = 1 + ratio - 2*sqrt(ratio)*cos(t) removes the endpoint singularities.
    def x(t):
        return (1-np.sqrt(ratio))**2 + 4*np.sqrt(ratio)*np.sin(.5*t)**2

    def mass(t):
        return quad(lambda a: 2*np.sin(a)**2/(np.pi*x(a)), 0., t)[0] - .5

    return x(brentq(mass, 0., np.pi))


def spectral_scale(samples):
    """Estimate component SD from a voxels-by-volumes matrix, without denoising.

    The median eigenvalue is calibrated for a white residual and low signal
    rank. Correlated reconstruction noise or complex signal can bias it.
    """
    y = np.asarray(samples, float)
    if y.ndim != 2 or min(y.shape) < 4 or not np.isfinite(y).all():
        raise ValueError("Need a finite patch with multiple voxels and volumes")
    y = y-y.mean(axis=0)
    m, n = sorted((len(y)-1, y.shape[1]))
    gram = y.T @ y if y.shape[1] < len(y) else y @ y.T
    eig = np.linalg.eigvalsh(gram)[-m:]
    scale2 = np.median(eig)/(n*_mp_median(m/n))
    if scale2 <= 0 or not np.isfinite(scale2):
        raise ValueError("Degenerate noise spectrum")
    return float(np.sqrt(scale2))


def central_patches(shape, patch=(8, 8, 6)):
    """Return a centered 3 by 3 by 3 partition of the native spatial grid."""
    if (len(shape) != 3 or len(patch) != 3
            or any(not isinstance(i, (int, np.integer)) or i <= 0 for i in (*shape, *patch))
            or any(n < 3*w for n, w in zip(shape, patch, strict=True))):
        raise ValueError("Invalid patch geometry")
    start = (np.asarray(shape)-3*np.asarray(patch))//2
    for offset in np.ndindex(3, 3, 3):
        yield tuple(slice(i, i+w) for i, w in zip(start+np.multiply(offset, patch), patch, strict=True))


def noise_profiles(data, *, bvals=None, rf_off=False, reference="median", patch=(8, 8, 6)):
    """Measure local scales. An explicit RF-off assertion is required for references."""
    y = np.asarray(data)
    if y.ndim != 4 or not y.shape[3] or (bvals is None) != rf_off or np.iscomplexobj(y):
        raise ValueError("Supply magnitude images and either b-values or RF-off provenance")
    if reference not in ("median", "moment") or (not rf_off and reference != "median"):
        raise ValueError("Reference estimator requires RF-off magnitudes")
    result = []
    if not rf_off:
        b = np.asarray(bvals, float)
        if b.shape != (y.shape[3],) or not np.isfinite(b).all() or np.any(b < 0):
            raise ValueError("Unaligned b-values")
        low = b <= 50
    for box in central_patches(y.shape[:3], patch):
        a = y[box].reshape(-1, y.shape[3]).astype(float)
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("Expected finite nonnegative magnitude data")
        if rf_off:
            # Under Rayleigh noise E[M**2] = 2*sigma**2. Preserve quantized zeros.
            scale = (np.median(a, axis=0)/np.sqrt(2*np.log(2)) if reference == "median"
                     else np.sqrt(np.mean(a**2, axis=0)/2.))
            if not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("Empty noise reference")
            result.append(scale)
        else:
            pair_scale = None
            if low.sum() >= 3:
                diff = np.diff(a[:, low], axis=1)
                resid = diff-np.median(diff, axis=0)
                pair_scale = float(np.median(np.abs(resid))/(.6744897501960817*np.sqrt(2)))
            result.append((spectral_scale(a), pair_scale))
    if rf_off:
        return {"rayleigh": np.asarray(result).T}
    spectral, baseline = zip(*result, strict=True)
    return {"spectral": np.asarray(spectral),
            "baseline": np.asarray(baseline) if baseline[0] is not None else None}
