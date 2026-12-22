"""Local diffusion quality checks using prediction at unseen gradient directions.

The scale measures angular residuals after preprocessing. It includes model
mismatch, biological variation and acquisition effects as well as thermal noise.
"""
from dataclasses import dataclass

import numpy as np

from .regional_signal import UnresolvedRegion


@dataclass(frozen=True)
class AngularTest:
    skill: float
    pvalue: float

    @property
    def supported(self):
        return self.skill >= .05 and self.pvalue <= .01


def centered_products(vectors):
    """Symmetric quadratic design centered over directions in a shell."""
    g = np.asarray(vectors, float)
    if (g.ndim != 2 or g.shape[0] != 3 or g.shape[1] < 7 or not np.isfinite(g).all()
            or np.any(np.abs(np.linalg.norm(g, axis=0)-1) > .01)):
        raise ValueError("Need at least seven finite unit directions")
    u = (g/np.linalg.norm(g, axis=0)).T
    x = (u[:, :, None]*u[:, None, :]).reshape(len(u), 9)
    x -= x.mean(0)
    if np.linalg.matrix_rank(x, tol=1.e-8) < 5:
        raise ValueError("Insufficient independent directions")
    return x


def leave_one_out(vectors):
    """Map voxel rows to held-out errors for a symmetric quadratic ridge model.

    The mean is unpenalized. Products use the Frobenius metric, preserving
    rotations and antipodal symmetry. No voxel intensities enter the design.
    """
    x = centered_products(vectors)
    hat = x @ np.linalg.solve(x.T @ x+.25*np.eye(9), x.T)+1./len(x)
    e = np.eye(len(x))-hat
    return e/e.diagonal()[:, None]


def angular_test(values, vectors, *, seed):
    """Compare predictive skill with 99 spatially intact relabelings.

    A permutation moves an entire column across all voxels. Squared errors
    are evaluated from the Gram matrix so each shuffle costs O(directions²).
    """
    y = np.asarray(values, float)
    error = leave_one_out(vectors)
    n = len(error)
    if y.ndim != 2 or not len(y) or y.shape[1] != n or not np.isfinite(y).all():
        raise ValueError("Need finite observations matching one gradient shell")
    z = y-y.mean(1, keepdims=True)
    gram = z.T @ z
    reference = np.trace(gram)*(n/(n-1))**2
    if reference <= np.finfo(float).eps*np.sum(y*y):
        return AngularTest(0., 1.)
    loss = error.T @ error
    observed = np.sum(loss*gram)
    rng = np.random.default_rng(seed)
    ids = rng.permuted(np.tile(np.arange(n), (99, 1)), axis=1)
    null = np.einsum("kij,ij->k", gram[ids[:, :, None], ids[:, None, :]], loss)
    # Count ties conservatively, including floating point summation differences.
    count = np.count_nonzero(null <= observed+1.e-12*reference)
    return AngularTest(float(1.-observed/reference), (1+int(count))/100.)


def _planes(planes, size):
    z = np.asarray(planes)
    if z.shape != (size,) or z.dtype.kind not in "iu":
        raise ValueError("Need an integer plane index per voxel")
    levels, inverse = np.unique(z, return_inverse=True)
    if len(levels) < 2:
        raise ValueError("Need multiple acquisition planes")
    return levels, inverse


@dataclass(frozen=True)
class DirectionQuality:
    dispersion: np.ndarray
    planes: np.ndarray
    residual: np.ndarray
    flagged: np.ndarray

    def weights(self):
        """Amplitudes for spatial training only. Never replace test signals."""
        scale = np.median(self.dispersion)
        out = np.ones_like(self.dispersion)
        if scale > 0:
            out = scale/np.maximum(self.dispersion, scale)
        out[self.flagged.any(0)] = .25
        return out.clip(.25, 1.)


def shell_quality(values, vectors, planes, *, baseline):
    """Estimate a residual scale per direction and local signal-loss flags.

    Use a scalar b0 reference. Median subtraction within each spatial plane
    isolates spatial dispersion from common residual shifts. Each row of the
    prediction-error operator has unit noise gain after normalization.
    """
    y = np.asarray(values, float)
    error = leave_one_out(vectors)
    if (y.ndim != 2 or y.shape[1] != len(error) or not np.isfinite(y).all()
            or not np.isscalar(baseline) or not np.isfinite(baseline) or baseline <= 0):
        raise ValueError("Invalid signal, direction count or baseline scale")
    levels, group = _planes(planes, len(y))
    delta = (y/baseline) @ (error/np.linalg.norm(error, axis=1, keepdims=True)).T
    shift = np.stack([np.median(delta[group == k], axis=0) for k in range(len(levels))])
    spread = 1.4826*np.median(np.abs(delta-shift[group]), axis=0)
    middle = np.median(shift)
    scale = 1.4826*np.median(np.abs(shift-middle))
    flagged = (shift < -.08) & (shift < middle-3.5*scale)
    return DirectionQuality(spread, levels, shift, flagged)


def tissue_test(values, vectors, planes, outside, reference, *, seed):
    """Test spatially varying angular structure beyond shared plane responses."""
    y, r, b0 = (np.asarray(x, float) for x in (values, outside, reference))
    if (y.ndim != 2 or r.shape != (len(y),) or b0.shape != r.shape
            or not np.isfinite(y).all() or not np.isfinite(r).all()
            or not np.isfinite(b0).all() or np.any((r < 0) | (r > 1))):
        raise ValueError("Invalid training signal, outside mass or per-voxel baseline")
    levels, group = _planes(planes, len(y))
    mask = r >= .95
    if mask.sum() < 24 or np.any(b0[mask] <= 0):
        raise UnresolvedRegion("outside_support")
    residual = y[mask]/b0[mask, None]
    selected = group[mask]
    for k in range(len(levels)):
        use = selected == k
        if use.any():
            residual[use] -= residual[use].mean(0)
    return angular_test(residual, vectors, seed=seed)
