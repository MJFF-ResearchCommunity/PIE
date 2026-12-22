"""Opt-in two-compartment fitting for repeated multi-shell experiments.

Fit each voxel independently using the recorded weighting, even for low-b
references. Parameters are normalized amplitude, free water signal fraction
and xx, yy, zz, xy, xz, yz in units of 0.001 square mm per second. Physical
validity is checked on the original solution, without projecting the tensor.
"""
from collections import Counter

import numpy as np
from scipy.optimize import least_squares

from .dwi_acquisition import TENSOR_EIGENVALUE_TOLERANCE
from .dwi_tensor_qc import check_tensor_design
from .water_signal import magnitude_response


def water_design(bvals, bvecs):
    """Return a unit-consistent geometry after testing identifiability per shell."""
    return _water_design(bvals, bvecs, single_reference=False)


def _water_design(bvals, bvecs, *, single_reference):
    b, g = np.asarray(bvals, float), np.asarray(bvecs, float)
    if (b.ndim != 1 or g.shape != (3, len(b)) or not np.isfinite(b).all()
            or not np.isfinite(g).all() or np.any(b < 0)):
        raise ValueError("Invalid diffusion sampling")
    keep = b <= 2050
    b, g = b[keep], g[:, keep].copy()
    base = b <= 5
    if single_reference:
        if (not keep.all() or (b == 0).sum() != 1 or (b <= 50).sum() != 1
                or np.linalg.norm(g[:, b == 0]) > 1.e-6):
            raise ValueError("Require one true b0 with zero gradient, no other low-b volumes or discarded shells")
    elif base.sum() < 3 or ((b > 5) & (b <= 50)).any():
        raise ValueError("Need three baseline volumes and unambiguous diffusion weighting")
    norms = np.linalg.norm(g, axis=0)
    if np.any(np.abs(norms[b > 0] - 1) > .01):
        raise ValueError("Expected unit directions with positive weighting")
    g[:, b == 0] = 0
    g[:, b > 0] /= norms[b > 0]
    shells = np.rint(b / 100) * 100
    if np.unique(shells[~base]).size < 2:
        raise ValueError("Need two separate nonzero shells")
    for label in np.unique(shells[~base]):
        use = shells == label
        if use.sum() < 12:
            raise ValueError("Each shell needs at least twelve directions")
        check_tensor_design(b[use], g[:, use])
    x, y, z = g
    design = np.column_stack([x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z]) * (b[:, None] / 1000)
    return keep, base, design, np.exp(-.003 * b)


def _prediction(params, design, water):
    amp, f = params[:2]
    tissue = np.exp(-(design @ params[2:]))
    mixture = tissue + f * (water - tissue)
    return amp * mixture


def _jacobian(params, design, water):
    amp, f = params[:2]
    tissue = np.exp(-(design @ params[2:]))
    delta = water - tissue
    return np.column_stack((tissue + f * delta, amp * delta,
                            -amp * (1 - f) * tissue[:, None] * design))


def anisotropy_penalty(observations, baseline_cv):
    """Matrix P such that ||P p||² = lambda ||D - trace(D) I/3||²_F.

    D uses 0.001 mm²/s units. Off-diagonal entries occur twice in the
    symmetric tensor. Neither amplitude nor fraction enters the penalty.
    The scan-level CV controls shrinkage and is not a pure noise estimate.
    """
    if (not isinstance(observations, (int, np.integer)) or isinstance(observations, bool)
            or observations < 1 or not np.isscalar(baseline_cv)
            or not np.isfinite(baseline_cv) or baseline_cv < 0):
        raise ValueError("Invalid sample count or baseline CV")
    matrix = np.zeros((6, 8))
    matrix[:3, 2:5] = np.eye(3) - 1./3
    matrix[3:, 5:] = np.sqrt(2.) * np.eye(3)
    return matrix * (np.sqrt(.5 * observations) * min(.10, baseline_cv))


def fit_robust_water(signal, bvals, bvecs, *, loss="soft_l1"):
    """Fit a voxel-by-volume array. Invalid fits have NaN estimates and a reason.

    Only the registered robust objective and its linear-loss control are
    available. No outlier is deleted. The scale is fixed at 2.5% of the
    median low-b signal. Use only on comparable, aligned acquisitions.
    """
    return _fit_water(signal, bvals, bvecs, loss=loss)


def fit_regularized_water(signal, bvals, bvecs, *, baseline_cv):
    """Experimental anisotropy shrinkage on independent voxel signal fits.

    Supply the median baseline CV across the entire fixed anatomical region
    before any subsetting. The returned tensor elements are in mm²/s.
    Physical and data-only Jacobian checks also apply to regularized fits.
    """
    if baseline_cv is None:
        raise ValueError("Supply a measured baseline CV")
    return _fit_water(signal, bvals, bvecs, loss="linear", baseline_cv=baseline_cv)


def fit_acquisition_water(signal, bvals, bvecs, *, gain, sigma):
    """Fit magnitude data with known per-frame gains and effective noise SD.

    Use calibrate_baselines once per acquisition, before direction holdout.
    Subset its gain vector in step with the acquired signal and gradients.
    A unit gain with zero noise reduces to the ordinary linear-loss model.
    """
    gain = np.asarray(gain, float)
    if (gain.ndim != 1 or gain.shape != np.shape(bvals) or not np.isfinite(gain).all()
            or (gain < .75).any() or (gain > 1.25).any() or not np.isscalar(sigma)
            or not np.isfinite(sigma) or sigma < 0):
        raise ValueError("Invalid gain or native noise scale")
    return _fit_water(signal, bvals, bvecs, loss="linear", gain=gain, sigma=sigma)


def fit_single_reference_water(signal, bvals, bvecs, *, sigma):
    """Experimental multi-shell fit with exactly one measured b0.

    Sigma is an independent effective noise SD in the native signal units,
    or zero for the linear-loss comparator. No drift can be estimated here.
    This mode does not promote a low-b direction to a reference or duplicate
    the b0. Use only explicitly selected shells. No correction is implicit.
    """
    if not np.isscalar(sigma) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected a nonnegative regional noise SD")
    return _fit_water(signal, bvals, bvecs, loss="linear", single_reference=True,
                      gain=np.ones_like(bvals, dtype=float) if sigma else None, sigma=sigma)


def fit_profile_water(signal, bvals, bvecs):
    """Experimental weighted fraction-search initialization for one true b0.

    Both the refinement objective and all validity checks match the zero-noise
    single-reference fit. Candidate fractions are initial values, never bounds
    on the final fraction. A failed search cannot select the fixed-start result.
    """
    return _fit_water(signal, bvals, bvecs, loss="linear", single_reference=True, profile=True)


def _profile_start(y, design, water):
    """Two resolutions of a weighted log-linear tissue fit at fixed amplitude."""
    best, sse = None, np.inf

    def search(indices):
        nonlocal best, sse
        for idx in indices:
            f = idx / 100.
            tissue = y - f * water
            if (tissue <= 0).any():
                continue
            rhs = -np.log(tissue / (1 - f)) * tissue
            d, _, rank, _ = np.linalg.lstsq(design * tissue[:, None], rhs, rcond=None)
            if rank != 6 or np.any(np.abs(d) >= 10.):
                continue
            trial = np.r_[1., f, d]
            err = _prediction(trial, design, water) - y
            score = err @ err
            if score < sse:
                best, sse = trial, score

    search([*range(0, 91, 10), 95])
    if best is None:
        raise ValueError("No admissible weighted tensor initializer")
    center = round(100 * best[1])
    search(range(max(0, center - 9), min(100, center + 10)))
    return best


def _fit_water(signal, bvals, bvecs, *, loss, baseline_cv=None, gain=None, sigma=0.,
               single_reference=False, profile=False):
    if loss not in ("soft_l1", "linear"):
        raise ValueError("Unknown objective")
    keep, base, design, water = _water_design(bvals, bvecs, single_reference=single_reference)
    signal = np.asarray(signal, float)
    if signal.ndim != 2 or not len(signal) or signal.shape[1] != len(keep):
        raise ValueError("Expected voxels by acquired volumes")
    fraction = np.full(len(signal), np.nan)
    eigen = np.full(len(signal), np.nan)
    amplitude = np.full(len(signal), np.nan)
    status = np.zeros(len(signal), int)
    reasons = np.full(len(signal), "input", dtype="U16")
    tensors = np.full((len(signal), 6), np.nan)
    penalty = None if baseline_cv is None else anisotropy_penalty(len(water), baseline_cv)
    if penalty is not None and not penalty.any():
        penalty = None

    gain = None if gain is None else gain[keep]

    def objective(p, target, scale):
        prediction = _prediction(p, design, water)
        if gain is not None:
            prediction = magnitude_response(gain * prediction, scale)[0]
        residual = prediction - target
        return residual if penalty is None else np.concatenate((residual, penalty @ p))

    def derivative(p, target, scale):
        jac = _jacobian(p, design, water)
        if gain is not None:
            slope = magnitude_response(gain * _prediction(p, design, water), scale)[1]
            jac *= (gain * slope)[:, None]
        return jac if penalty is None else np.vstack((jac, penalty))

    start = np.array([1., .2, .8, .8, .8, 0., 0., 0.])
    # Wide box prevents overflow. Do not constrain the eigenvalues to be
    # physical while fitting or accept a tensor clipped to this safety box.
    bounds = ([1e-6, 0.] + [-10.] * 6, [10., 1.] + [10.] * 6)
    for i, s in enumerate(signal[:, keep]):
        if not np.isfinite(s).all() or np.any(s <= 0):
            continue
        ref = np.median(s[base])
        with np.errstate(over="ignore"):
            y = s / ref
        if not np.isfinite(y).all():
            continue
        reasons[i] = "solver"
        try:
            if profile:
                reasons[i] = "initialization"
                initial = _profile_start(y, design, water)
                reasons[i] = "solver"
            else:
                initial = start
            fit = least_squares(objective, initial, args=(y, sigma / ref), jac=derivative, bounds=bounds,
                                method="trf", loss=loss, f_scale=.025, max_nfev=200,
                                ftol=1e-10, xtol=1e-10, gtol=1e-10)
            status[i] = fit.status
            p = fit.x
            if not fit.success or not np.isfinite(p).all() or not np.isfinite(fit.fun).all():
                continue
            if fit.active_mask[0] or np.any(fit.active_mask[2:]) or not 0 <= p[1] <= 1:
                reasons[i] = "boundary"
                continue
            xx, yy, zz, xy, xz, yz = p[2:]
            eig = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            eigen[i] = eig[0] / 1000.
            if eigen[i] < -TENSOR_EIGENVALUE_TOLERANCE:
                reasons[i] = "tensor"
                continue
            # Penalty rows cannot supply data rank.
            if np.linalg.matrix_rank(fit.jac[:len(water)] if gain is not None
                                     else _jacobian(p, design, water)) < len(p):
                reasons[i] = "jacobian"
                continue
            amplitude[i] = p[0] * ref
            fraction[i] = p[1]
            tensors[i] = p[2:] / 1000.
            reasons[i] = "physical"
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    return dict(tissue_elements=tensors, f=fraction, physical=reasons == "physical", raw_min_eigenvalue=eigen,
                solver_status=status, s0=amplitude, reason=reasons, counts=dict(Counter(reasons.tolist())))
