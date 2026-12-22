"""Research tools for testing the spatial origin of directional DWI contrast.

Rows are native voxels. Angular coefficients use a common anatomical RAS
basis, with off-diagonal entries repeated for the Frobenius inner product.
No angular fit or spatial decomposition establishes tissue identity.
"""
from dataclasses import dataclass

import numpy as np

from .directional_quality import centered_products
from .regional_signal import UnresolvedRegion, _proportions


def angular_coefficients(values, vectors):
    """Fit a trace-free symmetric response to one b0-normalized shell.

    This is an angular expansion of signal, not a diffusion tensor fit.
    The fitted isotropic mean is discarded.
    """
    x = centered_products(vectors)
    y = np.asarray(values, float)
    if y.ndim != 2 or not len(y) or y.shape[1] != len(x) or not np.isfinite(y).all():
        raise ValueError("Expected finite voxel rows and a column per direction")
    solution, _, rank, _ = np.linalg.lstsq(x, (y-y.mean(1, keepdims=True)).T, rcond=1.e-10)
    if rank != 5:
        raise ValueError("Expected rank five on the centered shell")
    return solution.T


def normalize_shell(signal, baseline):
    y, ref = np.asarray(signal, float), np.asarray(baseline, float)
    if (y.ndim != 2 or ref.ndim != 2 or not min(ref.shape) or y.shape[0] != len(ref)
            or not y.shape[1] or not np.isfinite(ref).all() or not np.isfinite(y).all()):
        raise ValueError("Expected paired finite signal and baseline rows")
    level = np.median(ref, axis=1)
    if np.any(level <= 0):
        raise UnresolvedRegion("nonpositive_baseline")
    return y/level[:, None]


@dataclass(frozen=True)
class Geometry:
    """Integrated posterior, remaining nigra and outside fractions, in that order."""
    fractions: np.ndarray
    xyz: np.ndarray
    planes: np.ndarray

    def __post_init__(self):
        f = _proportions(self.fractions)
        p, g = np.asarray(self.xyz, float), np.asarray(self.planes)
        if (f.shape != (len(f), 3) or p.shape != (len(f), 3) or not np.isfinite(p).all()
                or g.shape != (len(f),) or g.dtype.kind not in "iu"):
            raise ValueError("Invalid mixture, voxel coordinates or acquisition planes")
        for name, value in (("fractions", f), ("xyz", p), ("planes", g)):
            object.__setattr__(self, name, value)

    @property
    def zones(self):
        inside = self.fractions[:, 0]+self.fractions[:, 1]
        return dict(exterior=self.fractions[:, 2] >= .95,
                    interface=(inside >= .2) & (inside <= .6), core=inside >= .8)

    def posterior_weights(self):
        """Separate a posterior term from remainder and an affine exterior field."""
        x = self.xyz-self.xyz.mean(0)
        design = np.column_stack((self.fractions, self.fractions[:, 2:]*x))
        if np.linalg.matrix_rank(design) != 6:
            raise UnresolvedRegion("rank")
        w = np.linalg.pinv(design, rcond=1.e-14)[0]
        if np.linalg.norm(w) > 1. or not np.allclose(w @ design, np.eye(6)[0], atol=1.e-8):
            raise UnresolvedRegion("noise_gain")
        return w


def exterior_modes(coefficients, geometry, *, centered):
    """Estimate angular modes only on predicted exterior rows.

    Plane centering matches the spatial contrast in the angular screen.
    Use uncentered rows for removing the mean and heterogeneous surroundings.
    """
    c = np.asarray(coefficients, float)
    mask = geometry.zones["exterior"]
    if c.shape != (len(mask), 9) or not np.isfinite(c).all():
        raise ValueError("Mismatched angular rows")
    if mask.sum() < 24:
        raise UnresolvedRegion("outside_support")
    a = c[mask]
    if centered:
        levels = geometry.planes[mask]
        for k in np.unique(levels):
            use = levels == k
            a[use] -= a[use].mean(0)
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    needed = 1 if centered else 2
    if s[needed-1] <= 1.e-12 or s[needed-1]-s[needed] <= 1.e-12*max(1., s[0]):
        raise UnresolvedRegion("ambiguous_modes")
    return vt[:needed], float(s[0]**2/(s @ s))


@dataclass(frozen=True)
class AngularShell:
    full: np.ndarray
    odd: np.ndarray
    even: np.ndarray

    @classmethod
    def fit(cls, values, vectors):
        y, g = np.asarray(values, float), np.asarray(vectors, float)
        full = angular_coefficients(y, g)
        return cls(full, *(angular_coefficients(y[:, i::2], g[:, i::2]) for i in range(2)))

    def __post_init__(self):
        rows = np.asarray([self.full, self.odd, self.even], float)
        if rows.ndim != 3 or rows.shape[2] != 9 or not len(rows[0]) or not np.isfinite(rows).all():
            raise ValueError("Expected three finite arrays of nine coefficients per voxel")
        for name, v in zip(("full", "odd", "even"), rows, strict=True):
            object.__setattr__(self, name, v)


def transferred_power(training, train_geometry, test, test_geometry):
    """Learn a plane-centered exterior pattern on one scan, score the other."""
    if len(test.full) != len(test_geometry.fractions):
        raise ValueError("Wrong test geometry")
    axes, share = exterior_modes(training.full, train_geometry, centered=True)
    u = axes[0]
    power = (test.odd @ u)*(test.even @ u)
    total = np.einsum("ij,ij->i", test.odd, test.even)
    result = dict(share=share, zones={})
    for name, use in test_geometry.zones.items():
        n = int(use.sum())
        ready = n >= (24 if name == "exterior" else 3)
        result["zones"][name] = dict(n=n, mode=float(power[use].mean()) if ready else None,
                                     total=float(total[use].mean()) if ready else None)
    return result


def posterior_repeat_score(first, first_geometry, second, second_geometry, *, exterior=None):
    """Symmetric cross-scan inner products after zero, one or two exterior modes.

    Apply the training projection to *both* coefficient vectors, then exchange
    roles. Optional exterior geometries fix the filter across spatial controls.
    """
    regions = (first_geometry, second_geometry)
    control = regions if exterior is None else exterior
    vectors, bases = [], []
    for c, geom, source in zip((first, second), regions, control, strict=True):
        if source is not geom and (not np.array_equal(geom.xyz, source.xyz)
                                   or not np.array_equal(geom.planes, source.planes)):
            raise ValueError("Exterior and target must share native samples")
        basis, _ = exterior_modes(c, source, centered=False)
        bases.append(basis)
        vectors.append(geom.posterior_weights() @ c)
    a, b = vectors
    removed = np.mean([(v @ a)*(v @ b) for v in bases], axis=0)
    scores = a @ b-np.r_[0., np.cumsum(removed)]
    return dict(zip(("raw", "one", "two"), scores.tolist(), strict=True))
