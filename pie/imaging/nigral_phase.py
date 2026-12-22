"""Local cross-contrast position checks along a declared phase-encode axis."""
import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import gaussian_filter, map_coordinates

from .dwi_acquisition import pe_row
from .individual_nigra import PATCH
from .nigral_alignment import _volume
from .nigral_sampling import MANUAL, ORIGIN, _affine, _rigid


def posterior_centers(patch, model_affine, model_to_t1):
    """Continuous posterior center on each side, in native T1 RAS mm."""
    p = np.asarray(patch)
    if p.shape != PATCH or not np.isin(p, (0, *MANUAL)).all():
        raise ValueError("Unexpected predicted label grid")
    centers = []
    for code in MANUAL:
        indices = np.argwhere(p == code)
        if len(indices) == 0:
            raise ValueError("Missing side")
        pts = apply_affine(_affine(model_affine), indices + ORIGIN)
        subset = pts[pts[:, 1] < np.median(pts[:, 1])]
        if len(subset) == 0:
            raise ValueError("Missing posterior tissue")
        centers.append(subset.mean(0))
    if centers[0][0] >= centers[1][0]:
        raise ValueError("Reversed hemisphere order")
    return apply_affine(_rigid(model_to_t1), np.array(centers))


def _directions(volume, spacing, points):
    smooth = gaussian_filter(volume, 1.5 / spacing)
    gradient = np.array(np.gradient(smooth, *spacing))
    power = np.sum(gradient**2, axis=0)
    eps = .04 * power[tuple(points.T)].mean()
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Missing local gradients")
    return gradient / np.sqrt(power + eps)


def align_phase(baseline, aligned_t1, b0_to_t1, centers_t1, metadata):
    """Move a local anatomical prediction along the acquired phase axis.

    Search symmetrically in physical distance. Squared directional agreement
    permits opposite contrast. The returned fixed-to-moving transform is for
    projecting the local labels only. It must not be applied to the raw data.
    """
    affine = _affine(baseline.affine)
    if (baseline.shape != aligned_t1.shape
            or not np.allclose(affine, aligned_t1.affine, rtol=0, atol=1.e-4)):
        raise ValueError("Need the T1 already sampled on the b0 grid")
    tx = _rigid(b0_to_t1)
    c = np.asarray(centers_t1, float)
    if c.shape != (2, 3) or not np.isfinite(c).all():
        raise ValueError("Two physical centers required")
    center = apply_affine(np.linalg.inv(tx @ affine), c.mean(axis=0))
    axis = int(np.argmax(abs(pe_row(metadata)[:3])))
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    radius = np.ceil(20 / spacing).astype(int)
    grid = np.indices(2*radius+1).reshape(3, -1).T + np.rint(center).astype(int) - radius
    points = grid[np.linalg.norm((grid - center) * spacing, axis=1) <= 20.]
    padding = np.zeros(3)
    padding[axis] = 12 / spacing[axis]
    if (len(points) < 100 or (points.min(0) - padding < 0).any()
            or (points.max(0) + padding > np.array(baseline.shape) - 1).any()):
        raise ValueError("Position search outside the acquisition")
    anatomical = _directions(_volume(aligned_t1), spacing, points)[(slice(None), *points.T)]
    dwi = _directions(_volume(baseline), spacing, points)
    offsets = np.arange(-12., 12.25, .5)
    scores = []
    for distance in offsets:
        coords = points.T.astype(float)
        coords[axis] += distance / spacing[axis]
        shifted = np.array([map_coordinates(g, coords, order=1) for g in dwi])
        scores.append(float(np.mean(np.sum(anatomical * shifted, axis=0)**2)))
    best = int(np.argmax(scores))
    if (not np.isfinite(scores).all() or scores[best] <= 0
            or np.count_nonzero(np.isclose(scores, scores[best], atol=1.e-10, rtol=0)) != 1):
        raise ValueError("Ambiguous gradient match")
    step = np.eye(4)
    step[:3, 3] = -affine[:3, axis] * offsets[best] / spacing[axis]
    return tx @ step, dict(offset_mm=float(offsets[best]), at_limit=best in (0, len(offsets)-1),
                           initial=scores[len(scores)//2], peak=scores[best])


def distorted_points(field, points):
    """Map undistorted RAS points through the measured scanner-space EPI pull map."""
    grid = apply_affine(np.linalg.inv(field.affine), np.asarray(points, float))
    bounds = np.array(field.shift.shape)-1
    if (grid.ndim != 2 or grid.shape[1] != 3 or not np.isfinite(grid).all()
            or (grid < 0).any() or (grid > bounds).any()
            or (map_coordinates(field.jacobian, grid.T, order=1) <= 0).any()):
        raise ValueError("Invalid or unsupported field location")
    grid[:, field.axis] += map_coordinates(field.shift, grid.T, order=1)
    if (grid < 0).any() or (grid > bounds).any():
        raise ValueError("Distorted location out of bounds")
    return apply_affine(field.affine, grid)
