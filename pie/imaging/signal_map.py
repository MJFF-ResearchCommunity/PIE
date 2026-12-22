"""Spatially continuous cross-scan directional maps for research.

No tissue labels enter the field estimator, angular filter or peak search.
Locations and gradients must already be in the same physical RAS frame.
"""
from dataclasses import dataclass

import numpy as np
from nibabel.affines import apply_affine
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from .nigral_origin import angular_coefficients
from .nigral_sampling import _affine
from .regional_signal import UnresolvedRegion


def sphere(radius=6):
    """Offsets on a 0.5 mm lattice within a specified physical radius."""
    if type(radius) is not int or not 1 <= radius <= 12:
        raise ValueError("Expected an integer radius between 1 and 12 mm")
    cube = np.indices((4*radius+1,)*3).reshape(3, -1).T*.5-radius
    return cube[np.linalg.norm(cube, axis=1) <= radius]


@dataclass(frozen=True)
class NativeVolume:
    """Uninterpolated angular data on a rectilinear grid in physical space."""
    shape: tuple
    affine: np.ndarray
    normalized: np.ndarray
    vectors: np.ndarray

    def __post_init__(self):
        _affine(self.affine)
        y, g = np.asarray(self.normalized, float), np.asarray(self.vectors, float)
        if (len(self.shape) != 3 or any(not isinstance(n, (int, np.integer)) or n < 2 for n in self.shape)
                or g.ndim != 2 or g.shape[0] != 3 or y.shape != (np.prod(self.shape), g.shape[1])
                or not np.isfinite(y).all() or not np.isfinite(g).all()):
            raise ValueError("Incompatible native volume")
        object.__setattr__(self, "normalized", y)
        object.__setattr__(self, "vectors", g)

    @property
    def xyz(self):
        return apply_affine(self.affine, np.indices(self.shape).reshape(3, -1).T)

    @property
    def center(self):
        return apply_affine(self.affine, (np.array(self.shape)-1)/2.)

    def index(self, points):
        xyz = np.asarray(points, float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Need finite 3D positions")
        indices = apply_affine(np.linalg.inv(self.affine), xyz)
        if np.any(indices < -1.e-8) or np.any(indices > np.array(self.shape)-1+1.e-8):
            raise UnresolvedRegion("incomplete_volume")
        return indices.clip(0, np.array(self.shape)-1)

    def sample(self, values, points):
        v = np.asarray(values, float)
        if v.shape != (np.prod(self.shape),) or not np.isfinite(v).all():
            raise ValueError("Expected one finite scalar per original voxel")
        interp = RegularGridInterpolator(tuple(np.arange(k) for k in self.shape), v.reshape(self.shape))
        return interp(self.index(points))

    def kernel(self, points):
        self.index(points)
        tree = cKDTree(points)
        mat = tree.sparse_distance_matrix(cKDTree(self.xyz), 4., output_type="coo_matrix").tocsr()
        mat.data = np.exp(-.5*(mat.data/1.25)**2)
        norm = np.asarray(mat.sum(axis=1)).ravel()
        if np.any(norm <= 0):
            raise UnresolvedRegion("empty_kernel")
        return mat.multiply((1./norm)[:, None]).tocsr()


def angular_basis(rows):
    """Two leading uncentered modes from independent spatial support."""
    a = np.asarray(rows, float)
    if a.ndim != 2 or a.shape[1] != 9 or not np.isfinite(a).all():
        raise ValueError("Expected nine coefficients per voxel")
    if len(a) < 24:
        raise UnresolvedRegion("annulus")
    _, s, v = np.linalg.svd(a, full_matrices=False)
    if s[1]-s[2] <= 1.e-12*max(1., s[0]):
        raise UnresolvedRegion("indeterminate_modes")
    return v[:2]


def paired_field(a, b, bases=()):
    """Cross-scan inner products, averaging common projections from each scan."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if (x.ndim != 2 or x.shape[1] != 9 or y.shape != x.shape or not np.isfinite([x, y]).all()
            or len(bases) not in (0, 2)):
        raise ValueError("Need corresponding angular observations")
    result = np.einsum("ij,ij->i", x, y)
    for v in bases:
        if np.shape(v) != (2, 9) or not np.allclose(v @ v.T, np.eye(2), atol=1.e-8):
            raise ValueError("Expected two orthonormal modes per acquisition")
        result -= .5*np.sum((x @ v.T)*(y @ v.T), axis=1)
    return result


def locate(fields, points):
    """Find two independent peaks. Evaluate each only on the opposite half."""
    y, p = np.asarray(fields, float), np.asarray(points, float)
    if (y.shape != (2, len(p)) or p.shape != (len(p), 3) or not len(p)
            or not np.isfinite(p).all() or not np.isfinite(y).all()):
        raise ValueError("Need two finite maps on the same physical points")
    if np.any(np.ptp(y, axis=1) < 1.e-14):
        raise UnresolvedRegion("flat_field")
    ids = np.argmax(y, axis=1)
    held = y[(1, 0), ids]
    return p[ids], held


def repeat_fields(volumes, reference, seeds, *, radius=6, trim=0):
    """Compute primary, unfiltered and gradient-shuffled maps on matched support.

    The final sample is the anatomical reference, excluded from peak selection.
    """
    if len(volumes) != 2 or len(seeds) != 2:
        raise ValueError("Two acquisitions required")
    anchor = np.mean([v.center for v in volumes], axis=0)
    offsets = sphere(radius)
    points = np.vstack((anchor+offsets, reference))
    if points.shape != (len(offsets)+1, 3):
        raise ValueError("Expected one reference position")
    kernels = [v.kernel(points) for v in volumes]
    bands = []
    for v in volumes:
        distances = np.linalg.norm(v.xyz-anchor, axis=1)
        band = (distances >= 7.) & (distances <= 9.)
        if type(trim) is not int or trim < 0 or 2*trim >= min(v.shape):
            raise ValueError("Invalid calibration margin")
        if trim:
            keep = np.zeros(v.shape, bool)
            keep[trim:-trim, trim:-trim, trim:-trim] = True
            band &= keep.ravel()
        bands.append(band)
    fields = dict(primary=[], raw=[], shuffled=[])
    for disrupt in (False, True):
        tables = [np.random.default_rng(seed).permutation(v.vectors, axis=1) if disrupt else v.vectors
                  for seed, v in zip(seeds, volumes, strict=True)]
        for h in (0, 1):
            values, bases = [], []
            for v, g, band, w in zip(volumes, tables, bands, kernels, strict=True):
                c = angular_coefficients(v.normalized[:, h::2], g[:, h::2])
                bases.append(angular_basis(c[band]))
                values.append(w @ c)
            fields["shuffled" if disrupt else "primary"].append(paired_field(*values, bases))
            if not disrupt:
                fields["raw"].append(paired_field(*values))
    return anchor, points[:-1], {name: np.stack(x) for name, x in fields.items()}


def peak_metrics(field, anchor, points, reference, side, volumes, fractions):
    """Evaluate anatomy only after both fold maxima have been selected."""
    grid = field[:, :-1]
    peaks, test = locate(grid, points)
    if side not in (0, 1) or len(volumes) != 2 or len(fractions) != 2:
        raise ValueError("Expected one hemisphere and two occupancy maps")
    signed = (peaks-np.asarray(reference))*[1 if side else -1, 1, 1]
    radii = np.linalg.norm(peaks-anchor, axis=1)
    posterior, whole = [], []
    for v, f in zip(volumes, fractions, strict=True):
        if (np.shape(f) != (len(v.normalized), 3) or not np.isfinite(f).all()
                or np.min(f) < 0 or not np.allclose(f.sum(1), 1.)):
            raise ValueError("Expected aligned mixture fractions")
        posterior.append(v.sample(f[:, 0], peaks))
        whole.append(v.sample(f[:, :2].sum(1), peaks))
    post, sn = np.mean(posterior, axis=0), np.mean(whole, axis=0)
    return dict(held=float(test.mean()), sphere=float(grid.mean()), reference=float(field[:, -1].mean()),
                separation=float(np.linalg.norm(peaks[0]-peaks[1])), radius=float(radii.mean()),
                distance=float(np.linalg.norm(signed, axis=1).mean()), lateral=float(signed[:, 0].mean()),
                anterior=float(signed[:, 1].mean()), superior=float(signed[:, 2].mean()),
                boundary=int(sum(radii >= np.linalg.norm(points-anchor, axis=1).max()-.5-1.e-10)), posterior=int(sum(post >= .5)),
                whole=int(sum(sn >= .5)), outside=int(sum(sn <= .05)), peaks=peaks.tolist(),
                held_scores=test.tolist(), posterior_share=post.tolist(), whole_share=sn.tolist())
