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


def water_design(bvals, bvecs):
    """Return a unit-consistent geometry after testing identifiability per shell."""
    b, g = np.asarray(bvals, float), np.asarray(bvecs, float)
    if (b.ndim != 1 or g.shape != (3, len(b)) or not np.isfinite(b).all()
            or not np.isfinite(g).all() or np.any(b < 0)):
        raise ValueError("Invalid diffusion sampling")
    keep = b <= 2050
    b, g = b[keep], g[:, keep].copy()
    base = b <= 5
    if base.sum() < 3 or ((b > 5) & (b <= 50)).any():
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


def fit_robust_water(signal, bvals, bvecs, *, loss="soft_l1"):
    """Fit a voxel-by-volume array. Invalid fits have NaN estimates and a reason.

    Only the registered robust objective and its linear-loss control are
    available. No outlier is deleted. The scale is fixed at 2.5% of the
    median low-b signal. Use only on comparable, aligned acquisitions.
    """
    if loss not in ("soft_l1", "linear"):
        raise ValueError("Unknown objective")
    keep, base, design, water = water_design(bvals, bvecs)
    signal = np.asarray(signal, float)
    if signal.ndim != 2 or not len(signal) or signal.shape[1] != len(keep):
        raise ValueError("Expected voxels by acquired volumes")
    fraction = np.full(len(signal), np.nan)
    eigen = np.full(len(signal), np.nan)
    amplitude = np.full(len(signal), np.nan)
    status = np.zeros(len(signal), int)
    reasons = np.full(len(signal), "input", dtype="U16")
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
            fit = least_squares(lambda p: _prediction(p, design, water) - y, start,
                                jac=lambda p: _jacobian(p, design, water), bounds=bounds,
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
            if np.linalg.matrix_rank(_jacobian(p, design, water)) < len(p):
                reasons[i] = "jacobian"
                continue
            amplitude[i] = p[0] * ref
            fraction[i] = p[1]
            reasons[i] = "physical"
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    return dict(f=fraction, physical=reasons == "physical", raw_min_eigenvalue=eigen,
                solver_status=status, s0=amplitude, reason=reasons, counts=dict(Counter(reasons.tolist())))
