"""Joint estimation of two angular responses across independently measured poses.

The model operates in scanner RAS. Each coefficient is a symmetric trace-free
matrix of normalized signal. It is not a diffusion tensor or a volume fraction.
"""
from dataclasses import dataclass
from math import ceil

import numpy as np

from .dwi_pose import _rotations
from .regional_signal import UnresolvedRegion


def _basis():
    b = np.zeros((5, 3, 3))
    b[0] = np.diag([1., -1., 0.])/np.sqrt(2.)
    b[1] = np.diag([1., 1., -2.])/np.sqrt(6.)
    for j, (r, c) in enumerate(((0, 1), (0, 2), (1, 2)), start=2):
        b[j, r, c] = b[j, c, r] = 1./np.sqrt(2.)
    return b


BASIS = _basis()
BASIS.flags.writeable = False


def _design(poses):
    rotations = _rotations(poses)
    moved = rotations[:, None] @ BASIS @ rotations[:, None].transpose(0, 1, 3, 2)
    anatomy = np.einsum("aij,pbij->pab", BASIS, moved)
    return np.concatenate([anatomy, np.broadcast_to(np.eye(5), anatomy.shape)], axis=2).reshape(-1, 10)


def frame_design(poses):
    """Diagnose invariant modes before using the angular data."""
    x = _design(poses)
    d = np.linalg.svd(x, compute_uv=False)
    rank = int((d > d[0]*1.e-10).sum())
    cond = float(d[0]/d[-1]) if rank == 10 else None
    return dict(rank=rank, condition=cond, identified=cond is not None and cond <= 20.)


def _inverse(x):
    u, d, v = np.linalg.svd(x, full_matrices=False)
    if len(d) < 10 or d[0] > 20.*d[-1]:
        raise UnresolvedRegion("unidentified_frames")
    return (v.T/d) @ u.T


@dataclass(frozen=True)
class JointResponse:
    anatomy: np.ndarray
    scanner: np.ndarray
    prediction_error: np.ndarray | None


def separate_frames(coefficients, poses, *, cross_validate=False):
    """Fit one or more responses of shape (..., poses, 3, 3) to R A Rᵀ + S.

    With cross-validation each leave-one-pose-out design must also be usable.
    """
    x = _design(poses)
    y = np.asarray(coefficients, float)
    n = len(x)//5
    if (y.shape[-3:] != (n, 3, 3) or not y.size or not np.isfinite(y).all()
            or not np.allclose(y, y.swapaxes(-1, -2), atol=1.e-8, rtol=0.)
            or np.max(abs(np.trace(y, axis1=-2, axis2=-1))) > 1.e-8):
        raise ValueError("Need finite symmetric trace-free observations per pose")
    flat = y.reshape(-1, n, 9)
    obs = (flat @ BASIS.reshape(5, 9).T).reshape(len(flat), -1)
    components = obs @ _inverse(x).T
    matrices = (components.reshape(-1, 2, 5) @ BASIS.reshape(5, 9)).reshape(*y.shape[:-3], 2, 3, 3)
    error = None
    if cross_validate:
        residual = np.empty_like(obs)
        for i in range(n):
            held = np.arange(len(x))//5 == i
            fitted = obs[:, ~held] @ _inverse(x[~held]).T
            residual[:, held] = obs[:, held]-fitted @ x[held].T
        error = (np.linalg.norm(residual, axis=1)/np.sqrt(n)).reshape(y.shape[:-3])
    return JointResponse(matrices[..., 0, :, :], matrices[..., 1, :, :], error)


def amplitudes(response):
    """RMS over the two hemispheres, retaining separate sources."""
    a = np.stack((response.anatomy, response.scanner), axis=-3)
    if a.ndim < 4 or a.shape[-4:] != (2, 2, 3, 3) or not np.isfinite(a).all():
        raise ValueError("Expected bilateral response matrices")
    return np.sqrt(np.sum(a*a, axis=(-2, -1)).mean(axis=-2))


def _pairs(rows, dims):
    a = np.asarray(rows, float)
    if a.ndim != dims or not a.size or a.shape[-1] != 2 or not np.isfinite(a).all() or np.min(a) < 0:
        raise ValueError("Expected finite nonnegative amplitude pairs")
    return a


def threshold_sources(pair, threshold=.03):
    a, s = _pairs(pair, 1)
    if not np.isscalar(threshold) or not np.isfinite(threshold) or threshold <= 0.:
        raise ValueError("Need a positive amplitude threshold")
    if a >= threshold:
        return "mixed" if s >= threshold else "anatomy"
    return "scanner" if s >= threshold else "silent"


def calibrate_sources(samples, nominal, coverage=.9):
    """Class-conditional split calibration for fixed, prespecified amplitudes."""
    if not 0. < coverage < 1. or not nominal or set(samples) != set(nominal):
        raise ValueError("Expected all classes for calibration")
    radii = {}
    for name, center in nominal.items():
        observed = _pairs(samples[name], 2)
        scores = abs(observed-_pairs(center, 1)).max(axis=1)
        rank = ceil((len(scores)+1)*coverage)
        if rank > len(scores):
            raise UnresolvedRegion("insufficient_calibration")
        radii[name] = float(np.sort(scores)[rank-1])
    return radii


def source_set(pair, nominal, radii):
    """Include all compatible classes. A non-singleton requires abstention."""
    if not nominal or set(radii) != set(nominal):
        raise ValueError("Missing or extra source calibration")
    a = _pairs(pair, 1)
    labels = []
    for label, center in nominal.items():
        r = radii[label]
        if not np.isscalar(r) or not np.isfinite(r) or r < 0:
            raise ValueError("Invalid radius")
        if np.max(abs(a-_pairs(center, 1))) <= r:
            labels.append(label)
    return tuple(sorted(labels))
