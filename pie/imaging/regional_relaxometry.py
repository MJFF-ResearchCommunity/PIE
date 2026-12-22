"""Regional, tensor-based diffusion relaxometry with a fixed reference echo."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .robust_water import water_design


@dataclass(frozen=True)
class RegionalFit:
    """Signal fractions and local noise SDs at 90 ms and extrapolated TE zero."""
    f90: float
    f0: float
    sd90: float
    sd0: float
    t2_tissue: float
    t2_water: float
    predicted90: np.ndarray
    boundary: bool


def _model(p, design, water, delay):
    # Rates in units of 90 ms / T2. Keeping the amplitudes referenced at
    # 90 ms separates measured contrast from extrapolation back to TE zero.
    amp, f = p[:2]
    rates = p[8:] if len(p) == 10 else np.array([90./75, 90./700])
    tissue = np.exp(-design @ p[2:8]-delay*rates[0])
    fluid = water*np.exp(-delay*rates[1])
    mix = (1-f)*tissue+f*fluid
    jt = -amp*(1-f)*tissue
    jac = np.column_stack((mix, amp*(fluid-tissue), jt[:, None]*design))
    if len(p) == 10:
        jac = np.column_stack((jac, delay*jt, -amp*f*delay*fluid))
    return amp*mix, jac


def _extrapolate(p):
    t, w = p[8:] if len(p) == 10 else (90./75, 90./700)
    f = p[1]
    ratio = np.exp(w-t)
    den = 1.-f+f*ratio
    f0 = f*ratio/den
    grad = np.zeros_like(p)
    grad[1] = ratio/den**2
    if len(p) == 10:
        grad[8:] = f0*(1.-f0)*np.array([-1., 1.])
    return f0, grad


def fit_regional_water(signal, bvals, bvecs, echoes_ms, *, noise_sd):
    """Fit one or more matched diffusion stacks (echo, encoding).

    A single unique TE must be 90 ms. Its TE-zero estimate assumes T2s of
    75 and 700 ms. Variable echoes fit both rates. Scalar noise_sd describes
    independent regional readings, including spatial weighting. Local linear
    uncertainty ignores geometry error, magnitude bias and active constraints.
    Returns (fit, reason). Invalid designs raise. Failed measurements never
    fall back to a different model.
    """
    return _fit(signal, bvals, bvecs, echoes_ms, noise_sd=noise_sd, native=False)


@dataclass(frozen=True)
class NativeFit:
    """Signal fraction at the acquired echo only. No T2 extrapolation."""
    fraction: float
    echo_ms: float
    sd: float
    predicted: np.ndarray
    boundary: bool


def fit_native_water(signal, bvals, bvecs, *, echo_ms, noise_sd):
    """Fit a single diffusion series at its own measured echo time in ms."""
    if not np.isscalar(echo_ms):
        raise ValueError("Expected one echo time")
    return _fit(np.asarray(signal)[None, :], bvals, bvecs, [echo_ms],
                noise_sd=noise_sd, native=True)


def _fit(signal, bvals, bvecs, echoes_ms, *, noise_sd, native):
    keep, _, design, water = water_design(bvals, bvecs)
    y, te = np.asarray(signal, float), np.asarray(echoes_ms, float)
    if (not keep.all() or te.ndim != 1 or len(te) < 1 or y.shape != (len(te), len(keep))
            or not np.isfinite(te).all() or np.any((te <= 0) | (te > 500))
            or not np.isscalar(noise_sd) or not np.isfinite(noise_sd) or noise_sd < 0):
        raise ValueError("Require matched encodings, echoes in ms and finite noise SD")
    multi = len(np.unique(te)) > 1
    if not native and not multi and te[0] != 90.:
        raise ValueError("Single echo fits require TE 90 ms")
    if not np.isfinite(y).all() or np.any(y <= 0):
        return None, "input"
    m = float(np.median(y[:, np.asarray(bvals) <= 5]))
    target = y.ravel()/m
    args = (np.tile(design, (len(te), 1)), np.tile(water, len(te)),
            np.zeros(len(water)) if native else np.repeat((te-90.)/90., len(water)))
    init = [1., .2, .8, .8, .8, 0., 0., 0.]
    lo = [1.e-5, 0., 0., 0., 0., -3., -3., -3.]
    hi = [10., 1., 3., 3., 3., 3., 3., 3.]
    if multi:
        init += [90./75, 90./700]
        lo += [90./160, 90./3000]
        hi += [90./30, 90./180]
    try:
        fit = least_squares(lambda p: _model(p, *args)[0]-target, init,
                            jac=lambda p: _model(p, *args)[1], bounds=(lo, hi), max_nfev=120)
        if not fit.success:
            return None, "solver"
        p = fit.x
        xx, yy, zz, xy, xz, yz = p[2:8]
        eigen = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        if eigen[0] <= 0 or eigen[-1] > 3.:
            return None, "tensor"
        _, s, v = np.linalg.svd(fit.jac, full_matrices=False)
        if s[-1] <= np.finfo(float).eps*max(fit.jac.shape)*s[0]:
            return None, "rank"
        factors = v.T*(noise_sd/m/s)
        pred = _model(p, design, water, np.zeros_like(water))[0]*m
        t2 = 90./p[8:] if multi else [75., 700.]
        hit = np.any((p-np.asarray(lo) < 1.e-5) | (np.asarray(hi)-p < 1.e-5))
        if native:
            return NativeFit(float(p[1]), float(te[0]), float(np.linalg.norm(factors[1])),
                             pred, bool(hit)), "ok"
        f0, grad = _extrapolate(p)
        return RegionalFit(float(p[1]), float(f0), float(np.linalg.norm(factors[1])),
                           float(np.linalg.norm(grad @ factors)), float(t2[0]), float(t2[1]),
                           pred, bool(hit)), "ok"
    except (FloatingPointError, np.linalg.LinAlgError):
        return None, "solver"
