"""Project individual nigral labels into native diffusion voxels with subvoxel sampling."""
from itertools import product

from nibabel.affines import apply_affine
import numpy as np

from .individual_nigra import CROP, PATCH, SHAPE, SIDES, require_grid
from .nigral_alignment import centers

ORIGIN = np.array([s.start for s in CROP])
# Left, right order matches PIE's diffusion summaries, opposite to the LAS array order.
MANUAL = (SIDES[1][1], SIDES[0][1])


def verify_mm_grid(original, corrected, baseline, anatomical, bvals, vectors):
    """Allow an unspecified intermediate unit only on the identical source mm grid."""
    from .dwi_correction import validate_corrected_geometry

    if any(img.header.get_xyzt_units()[0] != "mm" for img in (original, anatomical)):
        raise ValueError("Original DWI and T1 must specify millimeters")
    if any(img.header.get_xyzt_units()[0] not in ("mm", "unknown")
           for img in (corrected, baseline)):
        raise ValueError("Conflicting intermediate spatial units")
    validate_corrected_geometry(original, corrected, bvals, vectors)
    if (original.shape[:3] != baseline.shape
            or not np.allclose(original.affine, baseline.affine, atol=1e-4, rtol=0)):
        raise ValueError("Baseline is off the source grid")


def _affine(a):
    a = np.asarray(a, float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], (0, 0, 0, 1), rtol=0, atol=1e-7)
            or abs(np.linalg.det(a[:3, :3])) < 1e-8):
        raise ValueError("Invalid physical transform")
    return a


def _rigid(a):
    a = _affine(a)
    r = a[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-6) or np.linalg.det(r) < 0:
        raise ValueError("Need a proper rigid transform in physical RAS")
    return a


def b0_to_source(source_to_t1, b0_to_t1):
    """Both registration routines return fixed-to-moving transforms in RAS mm."""
    return np.linalg.solve(_rigid(source_to_t1), _rigid(b0_to_t1))


def _subsamples(points, mapping, n):
    """Map centers of equal subvoxels into a source grid, breaking ties upwards."""
    offsets = (np.indices((n, n, n)).reshape(3, -1).T + .5) / n - .5
    pts = points[:, None, :] + offsets
    return np.floor(apply_affine(mapping, pts) + .5).astype(np.int64)


def _candidate_points(indices, source_to_voxel, shape):
    bounds = zip(indices.min(0) - .5, indices.max(0) + .5)
    corners = apply_affine(source_to_voxel, np.asarray(list(product(*bounds))))
    if (corners.min(0) < -.5).any() or (corners.max(0) > np.asarray(shape) - .5).any():
        raise ValueError("Posterior mask outside destination field of view")
    low = np.maximum(0, np.floor(corners.min(0)).astype(int))
    high = np.minimum(shape, np.ceil(corners.max(0)).astype(int) + 1)
    return np.indices(high - low).reshape(3, -1).T + low


def _membership(mask, indices):
    valid = np.all((indices >= 0) & (indices < mask.shape), axis=-1)
    result = np.zeros(valid.shape, bool)
    result[valid] = mask[tuple(indices[valid].T)]
    return result


def project_posterior(patch, source_affine, target_shape, target_affine, target_to_source, *, brain=None, occupancy=False):
    """Pull posterior masks into diffusion space without resampling diffusion signals.

    The patch uses the fixed crop on the original LAS grid. Its physical
    posterior half is defined before applying the registration. Each output
    voxel requires at least half of its 64 subvoxel centers inside that side.
    Optional occupancy counts follow NumPy boolean order for labels > 0.
    Both counts use the same predicted side, never the contralateral mask.
    """
    patch = np.asarray(patch)
    source = _affine(source_affine)
    dest = _affine(target_affine)
    target_to_source = _rigid(target_to_source)
    if (patch.shape != PATCH or not np.isin(patch, (0, *MANUAL)).all()
            or len(target_shape) != 3 or min(target_shape) < 1
            or not np.allclose(source[:3, :3], np.diag([-2/3, 2/3, 2.]), rtol=0, atol=1e-3)):
        raise ValueError("Expected a challenge-grid patch and 3D destination")
    target_to_voxel = np.linalg.inv(source) @ target_to_source @ dest
    labels = np.zeros(target_shape, dtype=np.int16)
    residuals = []
    if occupancy:
        counts = np.zeros((*target_shape, 2), dtype=np.uint8)
    for side, code in enumerate(MANUAL, start=1):
        idx = np.argwhere(patch == code)
        if not len(idx):
            raise ValueError("Missing predicted side")
        world = apply_affine(source, idx + ORIGIN)
        posterior = world[:, 1] < np.median(world[:, 1])
        if not posterior.any():
            raise ValueError("Empty posterior side")
        subset = np.zeros(PATCH, bool)
        subset[tuple(idx[posterior].T)] = True
        candidates = _candidate_points(idx[posterior] + ORIGIN, np.linalg.inv(target_to_voxel),
                                       target_shape)
        samples = _subsamples(candidates, target_to_voxel, 4) - ORIGIN
        hits = _membership(subset, samples).sum(axis=1)
        take = hits >= 32
        selected = candidates[take]
        if not len(selected) or labels[tuple(selected.T)].any():
            raise ValueError("Missing or ambiguous posterior voxels")
        labels[tuple(selected.T)] = 100 + side
        if occupancy:
            whole = _membership(patch == code, samples[take]).sum(axis=1)
            counts[tuple(selected.T)] = np.column_stack((hits[take], whole))
        actual = apply_affine(target_to_source @ dest, selected.mean(0))
        residuals.append(float(np.linalg.norm(actual - world[posterior].mean(0))))
    points = centers(labels, dest)
    quality = dict(centers=points.tolist(), shift_mm=residuals)
    if brain is not None:
        mask = np.asarray(brain)
        if mask.dtype != bool or mask.shape != labels.shape:
            raise ValueError("Invalid brain mask")
        inside = float(mask[labels > 0].mean())
        if inside < .95:
            raise ValueError("Insufficient brain coverage")
        quality["in_brain"] = inside
    if occupancy:
        quality["occupancy"] = counts[labels > 0]
    return labels, quality


def interior_mask(counts):
    """Require at least 75% posterior and 87.5% whole predicted occupancy."""
    a = np.asarray(counts)
    if (a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iu"
            or np.any(a[:, 0] < 32) or np.any(a[:, 0] > a[:, 1]) or np.any(a[:, 1] > 64)):
        raise ValueError("Expected paired posterior and whole counts out of 64")
    return (a[:, 0] >= 48) & (a[:, 1] >= 56)


def sampling_control(patch, manual, *, compare_interior=False):
    """Test 2 mm oblique sampling against full native labels on a distinct finer lattice."""
    require_grid(manual)
    angle = np.deg2rad(10.)
    c, s = np.cos(angle), np.sin(angle)
    shape = (48, 40, 32)
    target = np.eye(4)
    target[:3, :3] = 2 * np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    mid = apply_affine(manual.affine, ORIGIN + (np.array(PATCH) - 1) / 2)
    target[:3, 3] = mid - target[:3, :3] @ ((np.array(shape) - 1) / 2)
    labels, qc = project_posterior(patch, manual.affine, shape, target, np.eye(4),
                                   occupancy=compare_interior)
    if compare_interior:
        inside = np.zeros(shape, bool)
        inside[labels > 0] = interior_mask(qc["occupancy"])
    mapping = np.linalg.inv(manual.affine) @ target
    data = np.asarray(manual.dataobj)
    if data.shape != SHAPE:
        raise ValueError("Wrong reference shape")
    results = {}
    for j, name in enumerate(("left", "right")):
        voxels = np.argwhere(labels == 101 + j)
        samples = _subsamples(voxels, mapping, 5)
        contained = _membership(data == MANUAL[j], samples)
        results[name] = dict(containment=float(contained.mean()), mm=qc["shift_mm"][j])
        if compare_interior:
            core = inside[tuple(voxels.T)]
            results[name].update(total=len(voxels), retained=int(core.sum()),
                                 interior=float(contained[core].mean()) if core.any() else None)
    return results
