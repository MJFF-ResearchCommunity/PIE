"""Anatomical nuisance models for local diffusion response estimation.

All positions use physical anatomical RAS in millimeters. The target and the
two named neighbors have different spatial profiles. The optional covariance
models residual outside variation that is correlated across nearby voxels.
"""
from dataclasses import dataclass

import numpy as np
from nibabel.affines import apply_affine
from scipy.linalg import cholesky, solve_triangular
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist

from .nigral_origin import Geometry
from .nigral_sampling import MANUAL, _affine
from .regional_signal import UnresolvedRegion


NEIGHBORS = ((10, 14), (9, 13))  # STN, red nucleus on anatomical left then right
METHODS = ("prior", "atlas", "smooth")
EXTENT = 12
SIZE = 2*EXTENT+1


def _relative(points, center, side):
    if type(side) is not int or side not in (0, 1):
        raise ValueError("Require anatomical left (0) or right (1)")
    p, c = np.asarray(points, float), np.asarray(center, float)
    if (p.ndim != 2 or p.shape[1] != 3 or c.shape != (3,)
            or not np.isfinite(p).all() or not np.isfinite(c).all()):
        raise ValueError("Invalid anatomical coordinates")
    return (p-c)*[1 if side else -1, 1, 1]


@dataclass(frozen=True)
class NeighborAtlas:
    """Posterior-centered STN and red nucleus templates in a common lateral frame."""
    probability: np.ndarray

    def __post_init__(self):
        p = np.array(self.probability, dtype=float, copy=True)
        if (p.shape != (2, SIZE, SIZE, SIZE) or not np.isfinite(p).all()
                or p.min() < 0 or p.sum(axis=0).max() > 1.+1.e-12 or not p.any(axis=(1, 2, 3)).all()):
            raise ValueError("Invalid paired probability atlas")
        p.flags.writeable = False
        object.__setattr__(self, "probability", p)

    @classmethod
    def fit(cls, masks):
        """Average two hemispheres per training mask, anchored on its manual target."""
        offsets = np.indices((SIZE,)*3).reshape(3, -1).T-EXTENT
        counts = np.zeros((2, len(offsets)), dtype=np.int64)
        sides = 0
        for labels, affine in masks:
            a = np.asarray(labels)
            grid = _affine(affine)
            if a.ndim != 3 or a.dtype.kind not in "iu":
                raise ValueError("Expected discrete labels")
            for side, code in enumerate(MANUAL):
                region = apply_affine(grid, np.argwhere(a == code))
                if not len(region):
                    raise ValueError("Missing training label")
                post = region[region[:, 1] < np.median(region[:, 1])]
                if not len(post):
                    raise ValueError("Empty training posterior")
                xyz = post.mean(axis=0)+_relative(offsets, np.zeros(3), side)
                ijk = np.floor(apply_affine(np.linalg.inv(grid), xyz)+.5).astype(int)
                if (ijk < 0).any() or (ijk >= a.shape).any():
                    raise ValueError("Insufficient training field")
                observed = a[tuple(ijk.T)]
                for j, label in enumerate(NEIGHBORS[side]):
                    counts[j] += observed == label
                sides += 1
        if not sides:
            raise ValueError("Empty training set")
        return cls(counts.reshape(2, SIZE, SIZE, SIZE)/sides)

    def sample(self, geometry, center, side):
        """STN and red-nucleus fractions, excluding predicted nigral tissue."""
        if not isinstance(geometry, Geometry):
            raise ValueError("Need integrated physical geometry")
        index = _relative(geometry.xyz, center, side)+EXTENT
        projected = [map_coordinates(p, index.T, order=1, prefilter=False, mode="constant", cval=0.)
                     for p in self.probability]
        return np.column_stack(projected)*geometry.fractions[:, 2:]


def separation_weights(geometry, neighbors, method="smooth", *, allow_empty=False, tracts=None):
    """Constrained linear estimate with unit posterior gain and zero nuisance gains.

    A column per adjacent tissue is required. Each optional exterior tract profile adds a rank-one covariance term.
    Rank failure and excessive gain are unresolved outcomes.
    """
    if type(allow_empty) is not bool:
        raise ValueError("Require an explicit support policy")
    if method not in METHODS or not isinstance(geometry, Geometry):
        raise ValueError("Unknown method or geometry")
    if tracts is not None and method != "smooth":
        raise ValueError("Tract covariance requires smooth spatial weighting")
    if method == "prior":
        return geometry.posterior_weights()
    p, f = geometry.xyz, geometry.fractions
    a = np.asarray(neighbors, float)
    if (a.shape != (len(p), 2) or not np.isfinite(a).all() or np.min(a) < 0
            or np.any(a.sum(axis=1) > f[:, 2]+1.e-8)):
        raise ValueError("Invalid adjacent tissue fractions")
    exterior = f[:, 2:]
    x = np.column_stack((f, (p-p.mean(0))*exterior, a))
    original = x
    if allow_empty:
        # Preserve all original constraints, including the anterior column.
        present = np.any(a != 0., axis=0)
        if not present.all():
            x = x[:, np.r_[np.ones(6, dtype=bool), present]]
    target = np.eye(x.shape[1])[0]
    if method == "smooth":
        k = np.exp(-cdist(p, p, "sqeuclidean")/(2.*2.5**2))
        covariance = np.eye(len(p))+25.*k*(exterior @ exterior.T)
        if tracts is not None:
            profiles = np.asarray(tracts, float)
            if (profiles.shape != (len(p), 2) or not np.isfinite(profiles).all()
                    or profiles.min() < 0 or np.any(profiles.sum(1) > exterior[:, 0]+1.e-6)):
                raise ValueError("Invalid peduncle or lemniscus profiles")
            covariance += 100.*(profiles @ profiles.T)
        scale = cholesky(covariance, lower=True)
        design = solve_triangular(scale, x, lower=True)
    else:
        design = x
    w, _, rank, _ = np.linalg.lstsq(design.T, target, rcond=1.e-10)
    if rank != x.shape[1]:
        raise UnresolvedRegion("spatial_rank")
    if method == "smooth":
        w = solve_triangular(scale.T, w, lower=False)
    if (np.linalg.norm(w) > 1. or not np.allclose(
            w @ original, np.eye(original.shape[1])[0], atol=1.e-7, rtol=0.)):
        raise UnresolvedRegion("spatial_gain")
    return w
