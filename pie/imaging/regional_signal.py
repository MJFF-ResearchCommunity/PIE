"""Research tools for regional signal estimation from mixed spatial samples.

Rows refer to independent source readings. Columns of a sampling operator
refer to high-resolution sites. No diffusion values enter the weight design.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import solve

from .nigral_reference import sample_count
from .nigral_sampling import _affine


class UnresolvedRegion(ValueError):
    """Available measurements cannot support the requested regional estimate."""


def _proportions(a):
    x = np.asarray(a, float)
    if (x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all()
            or (x < 0).any() or not np.allclose(x.sum(1), 1., rtol=0, atol=1.e-8)):
        raise ValueError("Expected finite, nonnegative rows summing to one")
    return x


def tissue_weights(fractions, *, target=0, max_condition=50., max_gain=1.):
    """OLS estimate of a single tissue response. Refuse unstable separation."""
    x = _proportions(fractions)
    if (not isinstance(target, (int, np.integer)) or not 0 <= target < x.shape[1]
            or not np.isfinite([max_condition, max_gain]).all()
            or max_condition < 1 or max_gain <= 0):
        raise ValueError("Invalid region index or conditioning limits")
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if len(s) != x.shape[1] or s[-1] <= 0 or s[0] > max_condition*s[-1]:
        raise UnresolvedRegion("condition")
    weights = u @ (vt[:, target]/s)
    if np.linalg.norm(weights) > max_gain:
        raise UnresolvedRegion("noise_gain")
    return weights


def fractional_weights(target):
    x = np.asarray(target, float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected fractional occupancies")
    if x.sum() <= 0:
        raise UnresolvedRegion("empty")
    return x/x.sum()


def fixed_region_weights(centers, occupancy, grid, *, volume_mm3=96.):
    """Single-region version of fixed_volume with equal whole and posterior votes."""
    p, x = np.asarray(centers, float), np.asarray(occupancy, float)
    if p.shape != (x.size, 3) or not np.isfinite(p).all():
        raise ValueError("Invalid physical centers")
    fractional_weights(x)
    keep = np.flatnonzero(x >= .5)
    n = sample_count(grid, volume_mm3)
    if len(keep) < n:
        raise UnresolvedRegion("undersized")
    distances = np.linalg.norm(p[keep]-p[keep].mean(0), axis=1)
    order = np.lexsort((keep, distances.round(10), -x[keep]))
    weights = np.zeros_like(x)
    weights[keep[order[:n]]] = 1./n
    return weights


def _system(operator, target, penalty):
    h = sparse.csr_matrix(operator, dtype=float)
    t = np.asarray(target, float)
    if (not np.isfinite(penalty) or penalty <= 0 or min(h.shape) < 1
            or not np.isfinite(h.data).all() or (h.data < 0).any()
            or not np.allclose(h.sum(axis=1), 1., rtol=0, atol=1.e-8)
            or t.shape != (h.shape[1],)):
        raise ValueError("Invalid sampling operator, footprint or penalty")
    _proportions(t[None, :])
    gram = (h @ h.T).toarray()
    gram.flat[::len(gram)+1] += penalty
    return gram, h @ t


def _simplex(x):
    # Euclidean projection onto nonnegative weights summing to one.
    ordered = np.sort(x)[::-1]
    levels = (np.cumsum(ordered)-1.)/np.arange(1, len(x)+1)
    return np.maximum(x-levels[np.flatnonzero(ordered > levels)[-1]], 0.)


def backus_gilbert(operator, targets, *, penalty=.012):
    """Match one or more equiprobable target footprints with unit-sum weights.

    For translations of the desired target on a fixed lattice, averaging the
    target first changes the quadratic objective only by a constant. Assumes
    independent equal-variance readings and an identity noise penalty.
    """
    t = _proportions(np.atleast_2d(targets)).mean(0)
    gram, rhs = _system(operator, t, penalty)
    step = 1./gram.sum(axis=1).max()
    weights = np.full(len(rhs), 1./len(rhs))
    # The ridge is a lower curvature bound. Accelerate the projected
    # iteration, but check convergence on the unaccelerated fixed point.
    ratio = np.sqrt(penalty*step)
    momentum = (1.-ratio)/(1.+ratio)
    prev = weights
    for _ in range(2000):
        z = weights+momentum*(weights-prev)
        nxt = _simplex(z-step*(gram @ z-rhs))
        if np.max(np.abs(nxt-weights)) < 1.e-12:
            check = _simplex(nxt-step*(gram @ nxt-rhs))
            if np.max(np.abs(check-nxt)) < 1.e-12:
                return nxt
        prev, weights = weights, nxt
    raise UnresolvedRegion("footprint_convergence")


def reconstruction_weights(operator, target, *, penalty=.012):
    """Regional mean of a ridge super-resolution reconstruction in dual form.

    For observations y, solve min ||H x + c - y||² + penalty ||x||² with a
    free scalar intercept c. Return w such that w @ y equals target @ x + c.
    Retaining the linear functional avoids storing a volume per encoding.
    """
    gram, rhs = _system(operator, target, penalty)
    b, v = solve(gram, np.column_stack([rhs, np.ones(len(rhs))]),
                 assume_a="pos").T
    return b + v*((1.-b.sum())/v.sum())


def trilinear_rows(points, shape):
    """Interpolation rows for voxel coordinates on a finite regular lattice."""
    p, size = np.asarray(points, float), np.asarray(shape)
    if (size.shape != (3,) or size.dtype.kind not in "iu" or np.any(size < 2)
            or p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > size-1)):
        raise ValueError("Outside interpolation support")
    base = np.minimum(np.floor(p).astype(int), size-2)
    d = p-base
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    idx = (base[:, None, :]+corners) @ [int(size[1])*int(size[2]), int(size[2]), 1]
    w = np.where(corners, d[:, None, :], 1.-d[:, None, :]).prod(2)
    return sparse.csr_matrix((w.ravel(), idx.ravel(), np.arange(0, 8*len(p)+1, 8)),
                             shape=(len(p), int(np.prod(size))))


def footprint_operator(centers, axes, lattice_shape, lattice_affine, *, blur_mm=.35, samples=4):
    """Model voxel averages by subpoint quadrature and isotropic Gaussian blur.

    centers are world mm, axes are the three voxel edge vectors as columns.
    Apply a separable discrete diffusion step matching the blur variance on
    orthogonal lattice axes. Reject clipping at the boundary.
    """
    p, e = np.asarray(centers, float), np.asarray(axes, float)
    if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
            or e.shape != (3, 3) or not np.isfinite(e).all() or abs(np.linalg.det(e)) < 1.e-8
            or type(samples) is not int or not 1 <= samples <= 12
            or not np.isfinite(blur_mm) or blur_mm < 0):
        raise ValueError("Invalid sampling geometry")
    a = _affine(lattice_affine)
    m = a[:3, :3]
    variance = np.diag(m.T @ m)
    if not np.allclose(m.T @ m, np.diag(variance)) or blur_mm**2 > variance.min():
        raise ValueError("Require orthogonal axes and blur SD no larger than lattice spacing")
    offsets = (np.indices((samples,)*3).reshape(3, -1).T+.5)/samples-.5
    points = (p[:, None, :]+offsets @ e.T-a[:3, 3]) @ np.linalg.inv(m).T
    interp = trilinear_rows(points.reshape(-1, 3), lattice_shape)
    reducer = sparse.kron(sparse.eye(len(p)), np.full((1, len(offsets)), 1./len(offsets)),
                          format="csr")
    h = (reducer @ interp).tocsr()
    h.eliminate_zeros()
    if blur_mm:
        for axis, stride in enumerate((lattice_shape[1]*lattice_shape[2], lattice_shape[2], 1)):
            idx = h.indices//stride % lattice_shape[axis]
            if np.any((idx == 0) | (idx == lattice_shape[axis]-1)):
                raise ValueError("Insufficient halo for blur")
            k = blur_mm**2/(2.*variance[axis])
            shift = sparse.csr_matrix((h.data, h.indices+stride, h.indptr), shape=h.shape)
            back = sparse.csr_matrix((h.data, h.indices-stride, h.indptr), shape=h.shape)
            h = ((1.-2*k)*h+k*(shift+back)).tocsr()
    return h
