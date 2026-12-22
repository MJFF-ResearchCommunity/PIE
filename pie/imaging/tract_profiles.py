"""Tract profiles in physical space and three regional estimators for a labeled tract."""
from dataclasses import dataclass

import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import gaussian_filter, map_coordinates

from .nigral_sampling import _affine, _rigid
from .regional_signal import UnresolvedRegion


@dataclass(frozen=True)
class TractTemplate:
    """Two hemisphere-specific fields per channel relative to anatomical origins."""
    fields: np.ndarray
    index: np.ndarray
    origins: np.ndarray

    def __post_init__(self):
        x, a, o = self.fields, self.index, self.origins
        if (x.ndim != 5 or x.shape[0] != 2 or not x.shape[1] or not np.isfinite(x).all()
                or x.min() < 0 or x.max() > 1 or o.shape != (2, 3) or not np.isfinite(o).all()
                or not o[0, 0] < 0 < o[1, 0]):
            raise ValueError("Invalid anatomical reference or side order")
        _affine(a)

    def sample(self, xyz, center, side):
        points, anchor = np.asarray(xyz, float), np.asarray(center, float)
        if (side not in (0, 1) or points.shape[-1:] != (3,) or anchor.shape != (3,)
                or not np.isfinite(points).all() or not np.isfinite(anchor).all()):
            raise ValueError("Invalid sampling geometry")
        p = points.reshape(-1, 3)-anchor+self.origins[side]
        ijk = apply_affine(self.index, p)
        if (ijk < 0).any() or (ijk > np.array(self.fields.shape[2:])-1).any():
            raise UnresolvedRegion("tract_field")
        return np.stack([map_coordinates(f, ijk.T, order=1, prefilter=False, output=float)
                         for f in self.fields[side]], axis=1).reshape(*points.shape[:-1], -1)

    def outside(self, geom, center, side):
        if self.fields.shape[1] != 2:
            raise ValueError("Expected only the two fitted tracts")
        return self.sample(geom.xyz, center, side)*geom.fractions[:, 2:]


def build_templates(labels, cst, atlas_grid, mapping, centers):
    """Use separate label and stress-test maps. Verify hemisphere in physical RAS."""
    a = _affine(atlas_grid)
    transform = _rigid(mapping)
    if (labels.ndim != 3 or cst.shape != (2, *labels.shape) or not np.isfinite(cst).all()
            or cst.min() < 0 or cst.max() > 100 or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3))):
        raise ValueError("Expected a 1 mm label grid and two percent probability volumes")
    mapped = apply_affine(transform, centers)
    if (np.max(np.linalg.norm(mapped-centers, axis=1)) > 10. or not mapped[0, 0] < 0 < mapped[1, 0]):
        raise UnresolvedRegion("template_registration")
    profiles = []
    for side, codes in enumerate(((16, 10), (15, 9))):
        for mask in [labels == k for k in codes]+[cst[side] > 0]:
            if not mask.any() or (2*side-1)*apply_affine(a, np.argwhere(mask).mean(0))[0] <= 0:
                raise ValueError("Absent or reversed tract")
        profiles.append([gaussian_filter((labels == code).astype(np.float32), 1.) for code in codes])
    index = np.linalg.solve(a, transform)
    return (TractTemplate(np.asarray(profiles), index, centers),
            TractTemplate(cst[:, None].astype(np.float32)/100., index, centers))


def tract_weights(occupancy, nearest):
    """Return weights for a nearest label, soft average and two-compartment estimate."""
    x, hard = np.asarray(occupancy, float), np.asarray(nearest)
    if (x.ndim != 1 or hard.shape != x.shape or hard.dtype != bool or not hard.any()
            or not np.isfinite(x).all() or np.min(x) < 0 or np.max(x) > 1):
        raise ValueError("Need paired hard and fractional memberships")
    design = np.stack([x, 1.-x], axis=1)
    w, _, rank, _ = np.linalg.lstsq(design.T, [1., 0.], rcond=1.e-10)
    if rank != 2 or np.linalg.norm(w) > 1.:
        raise UnresolvedRegion("insufficient_tract_contrast")
    return dict(hard=hard/hard.sum(), soft=x/x.sum(), separate=w)


def integrated_tract(mask, source, shape, grid):
    """Nearest-neighbor label sampling at 64 subvoxel centers per destination."""
    from itertools import product

    data = np.asarray(mask)
    if (data.ndim != 3 or data.dtype != bool or not data.any() or len(shape) != 3
            or min(shape) < 1 or not all(isinstance(n, (int, np.integer)) for n in shape)):
        raise ValueError("Invalid binary source or target extent")
    ijk = np.argwhere(data)
    mapping = np.linalg.solve(_affine(grid), _affine(source))
    box = np.array(list(product(*zip(ijk.min(axis=0)-.5, ijk.max(axis=0)+.5))))
    extent = apply_affine(mapping, box)
    lo = np.maximum(0, np.floor(extent.min(0)).astype(int))
    hi = np.minimum(shape, np.ceil(extent.max(0)).astype(int)+1)
    if (hi <= lo).any():
        raise UnresolvedRegion("missing_tract")
    offsets = (np.indices((4,)*3).reshape(3, -1).T+.5)/4.-.5
    points = np.indices(hi-lo).reshape(3, -1).T+lo
    result = np.zeros(shape, dtype=float)
    inverse = np.linalg.inv(mapping)
    for i in range(0, len(points), 2048):
        p = points[i:i+2048]
        xyz = apply_affine(inverse, p[:, None, :]+offsets)
        inside = map_coordinates(data, np.moveaxis(xyz, -1, 0), order=0,
                                 mode="grid-constant", cval=0, prefilter=False)
        result[tuple(p.T)] = inside.mean(1)
    return result
