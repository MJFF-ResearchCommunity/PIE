"""Acquisitions with controlled head rotations on separate manual anatomical rasters."""
from dataclasses import dataclass

import numpy as np
from nibabel.affines import apply_affine

from .anatomical_phantom import VOLUME, acquisition, manual_region, render
from .head_rotation import ANGLES, frame_similarity, head_rotation
from .individual_nigra import CROP, PATCH
from .nigral_origin import Geometry, angular_coefficients
from .nigral_sampling import MANUAL, ORIGIN
from .origin_phantom import STARTS, _axes
from .posterior_map import posterior_map
from .regional_joint import _nodes, _probabilities
from .regional_signal import UnresolvedRegion

SCENES = ("anatomy", "scanner", "mixed", "blank")
SEED = 20261228


@dataclass(frozen=True)
class Background:
    """Amplitude of the exterior angular signal and per-observation noise SD."""
    exterior: float = .22
    noise: float = .025

    def __post_init__(self):
        for x in (self.exterior, self.noise):
            if not np.isscalar(x) or not np.isfinite(x) or x < 0:
                raise ValueError("Require finite nonnegative amplitudes")


def pose_grid(grid, center, degrees):
    """Express fixed scanner voxels in rotated anatomical coordinates."""
    result = grid.copy()
    inverse = head_rotation(degrees).T
    result[:3, :3] = inverse @ grid[:3, :3]
    result[:3, 3] = center+inverse @ (grid[:3, 3]-center)
    return result


def _sample(case, side, visit, angle, labels, affine, masks, background):
    grid, mapping, motion, phase = acquisition(70000+case, visit, affine)
    origin = apply_affine(affine, ORIGIN+(np.array(PATCH)-1)/2.)
    grid = pose_grid(grid, origin, angle)
    truth, cut = manual_region(labels, affine, side)
    coords, regions, results = {}, {}, {}
    for k, patch in masks.items():
        try:
            region = posterior_map(patch, affine, side, np.eye(4) if k == "manual" else mapping)
            coords[k] = region.voxels(grid, VOLUME)
            regions[k] = region
        except UnresolvedRegion as exc:
            results[k] = dict(failure=str(exc))
    if not coords:
        return results
    indices, inverse = np.unique(np.concatenate(list(coords.values())), axis=0, return_inverse=True)
    points = apply_affine(grid, indices)
    mix = render(labels, affine, side, truth, cut, points, grid, motion, phase)
    target, neighbor = mix[:, :2].sum(1), mix[:, 4:6].sum(1)
    rng = np.random.default_rng([SEED, case, side])
    g, axes = _axes(rng, 60), _axes(rng, 3)
    if visit:
        g = rng.permutation(g, axis=1)
    head = head_rotation(angle).T @ g

    def curve(axis, table):
        return np.sqrt(1.5)*((axis @ table)**2-1./3.)

    # A pure scanner effect and pure anatomy coincide in the neutral pose.
    a, s = curve(axes[:, 0], head), curve(axes[:, 0], g)
    mixture = .5*(a+curve(axes[:, 1], g))
    tract = curve(axes[:, 2], head)
    noise = np.random.default_rng([SEED, case, side, 1+visit, angle]).normal(
        0., background.noise, (len(indices), 60))
    base = .36+noise+background.exterior*np.outer(neighbor, tract)
    offsets, normals = _nodes()
    for k, idx in zip(coords, inverse.reshape(len(coords), -1), strict=True):
        p = points[idx]
        raster = p[:, None, :]+offsets @ grid[:3, :3].T+.45*normals
        f = _probabilities(regions[k](raster, np.zeros(4)), 3, raster.shape[:2])
        try:
            weights = Geometry(f, p, indices[idx, 2]).posterior_weights()
            if f[:, 0].sum() <= 0:
                raise UnresolvedRegion("empty")
        except UnresolvedRegion as exc:
            results[k] = dict(failure=str(exc))
            continue
        support = np.average(target[idx], weights=f[:, 0])
        baseline = weights @ base[idx]
        response = baseline+.12*(weights @ target[idx])*np.stack((a, s, mixture, np.zeros(60)))
        coefficients = angular_coefficients(response, g)
        results[k] = dict(overlap=float(support), distance=float(np.linalg.norm(regions[k].center-truth)),
                          coefficients=coefficients)
    return results


def pose_challenge(case, labels, affine, predictions, *, angles=ANGLES, background=Background()):
    """Apply the same neutral observations and starts to every pose comparison."""
    if not angles or len(set(angles)) != len(angles) or any(a not in ANGLES for a in angles):
        raise ValueError("Expected a nonempty subset of the study poses")
    masks = dict(**predictions, manual=np.where(np.isin(labels[CROP], MANUAL), labels[CROP], 0))
    report = {str(angle): {k: [] for k in STARTS} for angle in angles}
    for side in (0, 1):
        first = _sample(case, side, 0, 0, labels, affine, masks, background)
        for angle in angles:
            second = _sample(case, side, 1, angle, labels, affine, masks, background)
            for key in STARTS:
                pair = first[key], second[key]
                failure = next((x["failure"] for x in pair if "failure" in x), None)
                if failure:
                    result = dict(failure=failure)
                else:
                    a, b = pair
                    result = {k: .5*(a[k]+b[k]) for k in ("overlap", "distance")}
                    for i, name in enumerate(SCENES):
                        result[name] = frame_similarity(a["coefficients"][i], b["coefficients"][i],
                                                        head_rotation(angle))
                report[str(angle)][key].append(result)
    return report
