"""Repeat-scan sensitivity to physical sampling and shared baseline noise."""
import nibabel as nib
import numpy as np

from .diffusion_repeats import bilateral_fraction
from .dwi_support import map_brain
from .nigral_alignment import rigid_alignment
from .water_diagnostics import regional_fit
from .water_geometry import mutual_voxels


def _samples(scan):
    return scan["coords"], scan["affine"], scan["side"]


def _fit(scan, ratio=None):
    return regional_fit(scan["y"], scan["schedule"], scan["idx"], scan["v"],
                        scan["side"], scan["refs"], noise_ratio=ratio)


def _means(f, side):
    if bilateral_fraction(f, np.isfinite(f), side)["mean"] is None:
        return [None, None]
    return [float(np.nanmean(f[side == j])) for j in (1, 2)]


def compare_locations(first, second, transform, estimates):
    """Establish correspondence without using either fractions or fit status.

    Each grid gives integer coordinates, a RAS affine, and hemisphere codes.
    Transform maps first to second in mm. All candidate pairs, including
    invalid fits, count toward each side's denominator.
    """
    positions, distances = mutual_voxels(first, second, transform)
    centers = []
    for grid in (first, second):
        coords, affine, side = grid
        if set(side) != {1, 2}:
            raise ValueError("Need two nonempty sides for both scans")
        xyz = nib.affines.apply_affine(affine, coords)
        centers.append(np.stack([xyz[np.asarray(side) == i].mean(0) for i in (1, 2)]))
    move = nib.affines.apply_affine(transform, centers[0]) - centers[1]
    i, j = positions.T
    sides = np.asarray(first[2])[i]
    n, m = len(first[0]), len(second[0])
    measured = {}
    for name, (a, b) in estimates.items():
        f, g = np.asarray(a, float), np.asarray(b, float)
        if (f.shape != (n,) or g.shape != (m,)
                or any(np.any((x < 0) | (x > 1)) for x in (f, g))):
            raise ValueError("One fraction or NaN per anatomical voxel required")
        valid = np.isfinite(f[i]) & np.isfinite(g[j])
        measured[name] = [bilateral_fraction(y, valid, sides)["mean"] for y in (f[i], g[j])]
    return dict(matched=measured, count=len(i), coverage=2.*len(i)/(n+m),
                center_mm=float(np.linalg.norm(move, axis=1).mean()),
                distance_mm=float(np.median(distances)) if len(i) else None)


def paired_probes(first, second):
    """Evaluate two counterfactuals on scans from the same individual.

    A scan maps mean, mask, affine, coords and side to its native support,
    y to the voxel signals and schedule, idx, v and refs to its acquisition
    and calibration inputs. These probes use both scans for one estimate.
    They cannot be used for independent single-scan measurement.
    """
    scans = (first, second)
    images = [nib.Nifti1Image(s["mean"], s["affine"]) for s in scans]
    for s, image in zip(scans, images, strict=True):
        mask, coords = np.asarray(s["mask"]), np.asarray(s["coords"])
        if (mask.dtype != bool or mask.shape != image.shape or mask.ndim != 3
                or not mask.any() or mask.all() or coords.shape != (len(s["y"]), 3)
                or coords.dtype.kind not in "iu" or (coords < 0).any()
                or (coords >= mask.shape).any()):
            raise ValueError("Invalid native grid, coordinates or mask")
    control = [_fit(s) for s in scans]
    ratio = float(np.mean([result[1]["relative_noise"] for result in control]))
    shared = [_fit(s, ratio) for s in scans]
    sides = [_means(t[2], s["side"]) for t, s in zip(control, scans, strict=True)]
    base = dict(estimate=[v[0] for v in control], sides=sides, ratio=ratio,
                noise=[v[0]["mean"] for v in shared])
    failed = dict(matched=dict(location=[None, None], both=[None, None]),
                  count=0, coverage=None, center_mm=None, distance_mm=None)
    try:
        _, tx = rigid_alignment(*images)
        moved = map_brain(second["mask"], images[1], images[0], tx)
    except (ValueError, RuntimeError):
        return dict(base, **failed, dice=None, issue="registration")
    mask = first["mask"]
    dice = float(2*(mask & moved).sum() / (mask.sum()+moved.sum()))
    if dice < .80:
        return dict(base, **failed, dice=dice, issue="overlap")
    matches = compare_locations(_samples(first), _samples(second), tx, {
        "location": [v[2] for v in control], "both": [v[2] for v in shared]})
    return dict(base, **matches, dice=dice, issue="", transform=tx.tolist())
