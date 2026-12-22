"""Experimental calibrated free-water regression in symmetric log-tensor coordinates."""

from collections import Counter

import numpy as np
from scipy.optimize import least_squares

from .robust_water import _jacobian, _prediction, water_design
from .water_signal import magnitude_response

# A conservative distance from the singular tensor boundary, in mm²/s.
MIN_EIGENVALUE = 1.e-6
_I = np.array([0, 1, 2, 0, 0, 1])
_J = np.array([0, 1, 2, 1, 2, 2])
_BASIS = np.zeros((6, 3, 3))
_BASIS[np.arange(6), _I, _J] = 1.
_BASIS[np.arange(6), _J, _I] = 1.
_DEVIATOR = np.diag([1., 1., 1., np.sqrt(2.), np.sqrt(2.), np.sqrt(2.)])
_DEVIATOR[:3, :3] -= 1./3.


def _tensor_map(coords, *, derivative=False):
    """Matrix exponential and its Fréchet derivative, including repeated roots."""
    values, q = np.linalg.eigh(np.tensordot(coords, _BASIS, axes=1))
    d = (q * np.exp(values)) @ q.T
    if not derivative:
        return d[_I, _J]
    # exp divided difference, well conditioned for isotropic initializations.
    half = .5 * (values[:, None] - values)
    ratio = np.divide(np.sinh(half), half, out=np.ones_like(half), where=half != 0)
    weights = np.exp(.5 * (values[:, None] + values)) * ratio
    deriv = q @ (weights * (q.T @ _BASIS @ q)) @ q.T
    return d[_I, _J], deriv[:, _I, _J].T


def _evaluate(x, design, water, gain, scale, weight, *, derivative):
    p = x.copy()
    if derivative:
        p[2:], transform = _tensor_map(x[2:], derivative=True)
    else:
        p[2:] = _tensor_map(x[2:])
    pred, slope = magnitude_response(gain * _prediction(p, design, water), scale)
    if not derivative:
        return np.r_[pred, weight * (_DEVIATOR @ x[2:])]
    data = (gain * slope)[:, None] * _jacobian(p, design, water)
    data[:, 2:] = data[:, 2:] @ transform
    penalty = np.zeros((6, 8))
    penalty[:, 2:] = weight * _DEVIATOR
    return np.vstack((data, penalty))


def fit_log_tensor_water(signal, bvals, bvecs, *, gain, sigma, shape_strength):
    """Fit positive tissue tensors and preserve failures in the original voxel order.

    Use measured, once-rotated gradients, per-frame gains and an independent
    effective magnitude noise SD in the signal's units. As in water_design,
    weights above 2050 are excluded. Supply withheld volumes separately.
    The optional penalty acts on tensor shape in logarithmic coordinates.
    Specify 0 for no penalty, 2 for the registered comparison or 0.5 for the
    weaker sensitivity. The multiplier acts on residuals before squaring.
    It can bias shape and signal fractions. Use for research comparisons only.

    Returned tensors use xx, yy, zz, xy, xz, yz in mm²/s. Rejected tensors
    and fractions are NaN. The minimum eigenvalue diagnostic precedes the
    physical boundary check. No control estimate replaces a failed fit.
    """
    keep, baseline, design, water = water_design(bvals, bvecs)
    gains, signals = np.asarray(gain, float), np.asarray(signal, float)
    if (signals.ndim != 2 or not len(signals) or signals.shape[1] != len(keep)
            or gains.shape != keep.shape or not np.isfinite(gains).all()
            or np.any((gains < .75) | (gains > 1.25))
            or not np.isscalar(sigma) or not np.isfinite(sigma) or sigma < 0
            or isinstance(shape_strength, (bool, np.bool_))
            or not isinstance(shape_strength, (int, float, np.integer, np.floating))
            or shape_strength not in (0., .5, 2.)):
        raise ValueError("Expected voxel signals, calibrated gains, noise SD and shape strength (0, 0.5 or 2)")
    g = gains[keep]
    n = len(signals)
    status = np.zeros(n, int)
    reason = np.full(n, "input", dtype="U16")
    s0, f, eigen = np.full((3, n), np.nan)
    tensors = np.full((n, 6), np.nan)
    start = np.r_[1., .2, np.repeat(np.log(.8), 3), 0., 0., 0.]
    bounds = ([1.e-6, 0.] + [-12.]*3 + [-4.]*3, [10., 1.] + [3.]*3 + [4.]*3)

    def residual(x, target, scale, weight):
        return _evaluate(x, design, water, g, scale, weight, derivative=False) - target

    def jac(x, target, scale, weight):
        return _evaluate(x, design, water, g, scale, weight, derivative=True)

    for i, row in enumerate(signals[:, keep]):
        if not np.isfinite(row).all() or np.any(row <= 0):
            continue
        ref = np.median(row[baseline])
        with np.errstate(over="ignore", invalid="ignore"):
            target = np.r_[row / ref, np.zeros(6)]
            scale = sigma / ref
        if not np.isfinite(target).all() or not np.isfinite(scale):
            continue
        reason[i] = "solver"
        try:
            fit = least_squares(residual, start, args=(target, scale, shape_strength * scale),
                                jac=jac, bounds=bounds, method="trf", loss="linear", max_nfev=200,
                                ftol=1.e-10, xtol=1.e-10, gtol=1.e-10)
            status[i] = fit.status
            if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun).all():
                continue
            p = fit.x.copy()
            p[2:] = _tensor_map(fit.x[2:])
            eigen[i] = np.linalg.eigvalsh(np.tensordot(p[2:], _BASIS, axes=1))[0] / 1000.
            if not np.isfinite(eigen[i]) or eigen[i] <= MIN_EIGENVALUE:
                reason[i] = "singular"
                continue
            if (fit.active_mask[0] or np.any(fit.active_mask[2:]) or np.max(np.abs(p[2:])) >= 10.
                    or not 0 <= p[1] <= 1):
                reason[i] = "boundary"
                continue
            # Test rank before adding any penalty information, in both coordinate systems.
            slope = magnitude_response(g * _prediction(p, design, water), scale)[1]
            physical_jac = (g * slope)[:, None] * _jacobian(p, design, water)
            if (np.linalg.matrix_rank(fit.jac[:len(water)]) < 8
                    or np.linalg.matrix_rank(physical_jac) < 8):
                reason[i] = "jacobian"
                continue
            if not np.isfinite(p[0] * ref):
                continue
            f[i], s0[i], tensors[i] = p[1], p[0] * ref, p[2:] / 1000.
            reason[i] = "physical"
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            continue
    return dict(tissue_elements=tensors, f=f, physical=reason == "physical",
                raw_min_eigenvalue=eigen, solver_status=status, s0=s0, reason=reason,
                counts=dict(Counter(reason.tolist())))


def local_fraction_sd(fit, bvals, bvecs, *, gain, sigma):
    """First-order fraction noise sensitivity with all nuisance terms removed.

    Use the derivative of the native calibrated magnitude signal without
    penalty terms. This local linearization assumes independent errors of
    common effective SD. It cannot quantify nonlinear or prior-induced bias.
    Return infinity for practically zero information and NaN for rejected
    estimates. Interpret fraction-boundary values with particular caution.
    """
    keep, _, design, water = water_design(bvals, bvecs)
    gains = np.asarray(gain, float)
    if (gains.shape != keep.shape or not np.isfinite(gains).all()
            or np.any((gains < .75) | (gains > 1.25))
            or not np.isscalar(sigma) or not np.isfinite(sigma) or sigma < 0):
        raise ValueError("Expected matching calibrated gains and a nonnegative scale")
    ok = np.asarray(fit["physical"])
    params = np.column_stack([fit["s0"], fit["f"], 1000.*np.asarray(fit["tissue_elements"])])
    if (ok.dtype != bool or ok.ndim != 1 or params.shape != (len(ok), 8)
            or not np.isfinite(params[ok]).all() or np.any(params[ok, 0] <= 0)):
        raise ValueError("Invalid physical-fit records")
    g = gains[keep]
    result = np.full(len(ok), np.nan)
    for i in np.flatnonzero(ok):
        p = params[i].copy()
        scale = sigma / p[0]
        p[0] = 1.
        slope = magnitude_response(g * _prediction(p, design, water), scale)[1]
        jac = (g * slope)[:, None] * _jacobian(p, design, water)
        nuisance = jac[:, [0, 2, 3, 4, 5, 6, 7]]
        coef, _, rank, _ = np.linalg.lstsq(nuisance, jac[:, 1], rcond=None)
        norm = np.linalg.norm(jac[:, 1] - nuisance @ coef)
        result[i] = scale / norm if rank == 7 and norm > 1.e-12 else np.inf
    return result
