"""Research-only posterior mixture priors in physical scanner coordinates."""
from dataclasses import dataclass

from nibabel.affines import apply_affine
import numpy as np
from scipy.ndimage import map_coordinates

from .individual_nigra import PATCH
from .nigral_reference import _ordered
from .nigral_sampling import MANUAL, ORIGIN, _affine, _rigid
from .regional_joint import AnatomicalPrior
from .regional_signal import UnresolvedRegion


@dataclass(frozen=True)
class PosteriorMap:
    """Three tissues on the anatomical raster, with diffusion-world coordinates.

    Translation and dilation act in physical mm about the initial posterior
    centroid. Sampling uses the inverse correction. Outside the raster is
    surrounding tissue. The crop must contain the entire structure.
    """
    labels: np.ndarray
    to_index: np.ndarray
    center: np.ndarray

    def __call__(self, points, correction):
        shift = np.asarray(correction, float)
        p = np.asarray(points, float)
        if (p.ndim < 2 or p.shape[-1] != 3 or not np.isfinite(p).all()
                or shift.shape != (4,) or not np.isfinite(shift).all() or shift[3] <= -1):
            raise ValueError("Invalid sample coordinates or anatomical correction")
        linear = self.to_index[:3, :3]/(1.+shift[3])
        origin = self.to_index[:3, 3] + linear @ (self.center*shift[3]-shift[:3])
        idx = p.reshape(-1, 3) @ linear.T + origin
        return map_coordinates(self.labels, idx.T, order=0, mode="grid-constant",
                               cval=2, prefilter=False).reshape(p.shape[:-1])

    def voxels(self, grid, shape):
        """Choose the same local field for all estimators of a given prior."""
        center = apply_affine(np.linalg.inv(_affine(grid)), self.center)
        dims = np.asarray(shape)
        if dims.shape != (3,) or dims.dtype.kind not in "iu" or np.any(dims <= 0):
            raise ValueError("Invalid image dimensions")
        ijk = np.indices((7, 7, 5)).reshape(3, -1).T - [3, 3, 2]
        ijk += np.floor(center+.5).astype(int)
        if (ijk < 0).any() or (ijk >= dims).any():
            raise UnresolvedRegion("field_of_view")
        return ijk

    def design(self, indices, grid):
        matrix = _affine(grid)
        centers = apply_affine(matrix, indices)
        axes = matrix[:3, :3]
        prior = AnatomicalPrior(centers, axes, self, regions=3)
        offsets = (np.indices((4, 4, 4)).reshape(3, -1).T+.5)/4.-.5
        labels = self(centers[:, None, :]+offsets @ axes.T, np.zeros(4))
        return prior, centers, (labels == 0).mean(1)


def posterior_map(patch, source_grid, side, to_source):
    """Define posterior before registration, following PIE's anatomical split.

    side is 0 for anatomical left and 1 for right. to_source maps diffusion
    RAS to anatomical RAS. Both grids must use mm.
    """
    a = np.asarray(patch)
    if (type(side) is not int or side not in (0, 1) or a.shape != PATCH
            or a.dtype.kind not in "iu"):
        raise ValueError("Expected a discrete nigral patch and valid hemisphere")
    affine = _affine(source_grid).copy()
    affine[:3, 3] = apply_affine(affine, ORIGIN)
    indices = _ordered(a, affine, MANUAL)[side]
    if (indices.min(0) == 0).any() or (indices.max(0) == np.array(PATCH)-1).any():
        raise UnresolvedRegion("truncated")
    world = apply_affine(affine, indices)
    select = world[:, 1] < np.median(world[:, 1])
    if not select.any():
        raise UnresolvedRegion("empty")
    labels = np.full(PATCH, 2, dtype=np.uint8)
    labels[tuple(indices.T)] = 1
    labels[tuple(indices[select].T)] = 0
    mapping = _rigid(to_source)
    center = apply_affine(np.linalg.inv(mapping), world[select].mean(0))
    return PosteriorMap(labels, np.linalg.solve(affine, mapping), center)
