"""Independent whole-nigra containment for preselected diffusion voxels in physical space."""
import numpy as np
from nibabel.affines import apply_affine

from .nigral_sampling import _affine, _membership, _rigid, _subsamples, interior_mask, project_posterior


def _ordered(labels, affine, codes):
    if (len(codes) != 2 or codes[0] == codes[1] or min(codes) <= 0
            or labels.ndim != 3 or not np.isin(labels, (0, *codes)).all()):
        raise ValueError("Expected two distinct hemisphere codes and background")
    coords = [np.argwhere(labels == code) for code in codes]
    if not all(len(x) for x in coords):
        raise ValueError("Both hemispheres must be present")
    x = apply_affine(affine, np.stack([p.mean(axis=0) for p in coords]))[:, 0]
    if x[0] >= x[1]:
        raise ValueError("Incorrect physical hemisphere order")
    return coords


def reference_containment(selection, affine, reference, reference_affine, to_reference, *,
                          target_codes=(101, 102), reference_codes=(1, 2)):
    """Measure how much of each selected side lies within a separate reference.

    Use physical RAS in millimeters. The transform takes target space to
    reference space. Keep out-of-field samples in the denominator, and
    report their count separately. No estimate or region is adjusted here.
    """
    target, truth = np.asarray(selection), np.asarray(reference)
    target_affine, source_affine = _affine(affine), _affine(reference_affine)
    coords = _ordered(target, target_affine, target_codes)
    _ordered(truth, source_affine, reference_codes)
    mapping = np.linalg.inv(source_affine) @ _rigid(to_reference) @ target_affine
    result = []
    for points, code in zip(coords, reference_codes):
        idx = _subsamples(points, mapping, 5)
        outside = ~np.all((idx >= 0) & (idx < truth.shape), axis=-1)
        hit = _membership(truth == code, idx)
        result.append(dict(voxels=len(points), samples=int(hit.size), outside=int(outside.sum()),
                           containment=float(hit.mean())))
    return result


def sample_count(affine, volume_mm3):
    """Minimum number of native voxels covering the chosen physical volume."""
    if not np.isscalar(volume_mm3) or not np.isfinite(volume_mm3) or volume_mm3 <= 0:
        raise ValueError("Expected a positive physical volume")
    unit = abs(np.linalg.det(_affine(affine)[:3, :3]))
    return max(1, int(np.ceil(volume_mm3 / unit - 1.e-10)))


def fixed_volume(labels, counts, affine, *, volume_mm3):
    """Rank predicted occupancies without signal intensities or manual masks.

    Break occupancy ties by the distance to the side centroid in physical
    space and finally by array order. An undersized side stays empty and
    causes the bilateral measurement to fail.
    """
    labels, counts = np.asarray(labels), np.asarray(counts)
    groups = _ordered(labels, _affine(affine), (101, 102))
    n = sample_count(affine, volume_mm3)
    interior_mask(counts)  # Validate both counts for every candidate.
    if len(counts) != np.count_nonzero(labels):
        raise ValueError("One pair of occupancy counts per selected voxel required")
    result = np.zeros_like(labels)
    for code, coords in zip((101, 102), groups):
        if len(coords) < n:
            continue
        side = counts[labels[labels > 0] == code].astype(int)
        positions = apply_affine(affine, coords)
        distance = np.linalg.norm(positions - positions.mean(0), axis=1)
        order = np.lexsort((np.arange(len(side)), np.round(distance, 10), -side[:, 1], -side[:, 0]))
        result[tuple(coords[order[:n]].T)] = code
    return result


def posterior_selections(patch, source_affine, target_shape, target_affine, to_source, *,
                         volume_mm3=None):
    """Select full and interior masks using only the automated anatomical prediction."""
    labels, qc = project_posterior(patch, source_affine, target_shape, target_affine, to_source,
                                   occupancy=True)
    inner = labels.copy()
    inner[labels > 0] *= interior_mask(qc["occupancy"])
    output = dict(full=labels, interior=inner)
    if volume_mm3 is not None:
        output["fixed"] = fixed_volume(labels, qc["occupancy"], target_affine, volume_mm3=volume_mm3)
    return output


def paired_geometry(rows, *, seed=20261221, minimum=12, comparator="interior", baseline="full"):
    """Summarize repeat containment with person-level resampling and explicit failures."""
    from .nigral_agreement import _median

    if not rows:
        raise ValueError("Missing reference results")
    if (type(minimum) is not int or minimum < 1
            or (baseline, comparator) not in (("full", "interior"), ("full", "fixed"), ("fixed", "core"))):
        raise ValueError("Unexpected sample size or comparator")
    output, minima, adequate = {}, {}, {}
    for branch in (baseline, comparator):
        counts, min_containment, shifts = [], [], []
        for row in rows:
            if len(row) != 2:
                raise ValueError("Each person needs two grid records")
            pair = [grid[branch] for grid in row]
            if any(m is None for m in pair):
                counts.append(0)
                min_containment.append(np.nan)
                shifts.append(np.nan)
                continue
            if any(len(m) != 2 for m in pair):
                raise ValueError("Both reference sides required")
            c = np.array([[side["containment"] for side in m] for m in pair], float)
            n = np.array([[side["voxels"] for side in m] for m in pair])
            if not np.isfinite(c).all() or (c < 0).any() or (c > 1).any() or (n <= 0).any():
                raise ValueError("Invalid side results")
            counts.append(int(n.min()))
            min_containment.append(float(c.min() * 100))
            shifts.append(float(100 * np.abs(c[0] - c[1]).mean()))
        small = np.array(counts) < minimum
        values = minima[branch] = np.array(min_containment)
        adequate[branch] = (values >= 75) & ~small
        output[branch] = dict(worst_percent=_median(values, seed),
                              mean_absolute_shift_pp=_median(shifts, seed),
                              median_minimum_size=float(np.median(counts)),
                              sufficient_size=int((~small).sum()),
                              adequate=int(((values >= 75) & ~small).sum()))
    diff = minima[comparator] - minima[baseline]
    if comparator in ("fixed", "core"):
        output.update(gained=int((~adequate[baseline] & adequate[comparator]).sum()),
                      lost=int((adequate[baseline] & ~adequate[comparator]).sum()))
    output.update(change_pp=_median(diff, seed), improved=int((diff > 0).sum()))
    return output
