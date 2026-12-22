"""Paired directional-source challenges on irregular manual anatomical masks."""
import numpy as np
from nibabel.affines import apply_affine

from .anatomical_phantom import VOLUME, acquisition, manual_region, render_with_exterior
from .individual_nigra import CROP
from .nigral_origin import Geometry, angular_coefficients, posterior_repeat_score
from .nigral_sampling import MANUAL
from .origin_pairs import fixed_filter, spatial_controls
from .posterior_map import posterior_map
from .regional_signal import UnresolvedRegion

SEED = 20261224
STARTS = ("t1", "qsm", "manual")
CONDITIONS = ("blank", "target", "neighbor", "both", "complex_exterior")


def _axes(rng, n):
    v = rng.normal(size=(3, n))
    return v/np.linalg.norm(v, axis=0)


def inject(target, left, right, outside, vectors, axes, noise):
    """The band is split along x. The remaining exterior is disjoint from it."""
    x = np.column_stack((target, left, right, outside))
    if (not np.isfinite(x).all() or np.min(x) < 0 or np.any(left+right > outside)
            or np.any(target+outside > 1.)):
        raise ValueError("Overlapping target and exterior or invalid mixture")
    patterns = np.sqrt(1.5)*((axes.T @ vectors)**2-1./3.)
    base = .36+noise
    interior = .12*np.outer(target, patterns[0])
    neighbor = .22*np.outer(left+right, patterns[1])
    complex_band = .22*np.column_stack((left, right, outside-left-right)) @ patterns[1:]
    return dict(blank=base, target=base+interior, neighbor=base+neighbor,
                both=base+interior+neighbor, complex_exterior=base+complex_band)


def _observation(case, side, visit, labels, affine, predictions, axes, controls):
    center, cut = manual_region(labels, affine, side)
    grid, mapping, motion, phase = acquisition(case+50000, visit, affine)
    manual = np.where(np.isin(labels[CROP], MANUAL), labels[CROP], 0).astype(np.uint8)
    regions, coords, output = {}, {}, {}
    for key in STARTS:
        try:
            region = (posterior_map(manual, affine, side, np.eye(4)) if key == "manual"
                      else posterior_map(predictions[key], affine, side, mapping))
            coords[key] = region.voxels(grid, VOLUME)
            regions[key] = region
        except UnresolvedRegion as exc:
            output[key] = str(exc)
    if not coords:
        return output
    ijk, inverse = np.unique(np.concatenate(list(coords.values())), axis=0, return_inverse=True)
    xyz = apply_affine(grid, ijk)
    mix, outside = render_with_exterior(labels, affine, side, center, cut, xyz, grid, motion, phase)
    rng = np.random.default_rng([SEED, case, side, visit+1])
    directions = _axes(rng, 60)
    noise = rng.normal(0., .025, (len(ijk), 60))
    values = inject(mix[:, 0]+mix[:, 1], mix[:, 4], mix[:, 5], outside, directions, axes, noise)
    coefficients = {name: angular_coefficients(v, directions) for name, v in values.items()}
    for key, take in zip(coords, inverse.reshape(len(coords), -1), strict=True):
        prior, p, _ = regions[key].design(coords[key], grid)
        rotation = np.eye(3) if key == "manual" else mapping[:3, :3]
        geom = (spatial_controls(prior, p, coords[key], rotation) if controls
                else Geometry(prior.base, p, coords[key][:, 2]))
        output[key] = geom, {k: v[take] for k, v in coefficients.items()}
    return output


def challenge(case, labels, affine, predictions, *, controls=False):
    """Return one pair of bilateral scores per starting anatomy and intervention."""
    results = {name: {} for name in STARTS}
    for side in (0, 1):
        axes = _axes(np.random.default_rng([SEED, case, side, 0]), 4)
        pair = [_observation(case, side, t, labels, affine, predictions, axes, controls) for t in (0, 1)]
        for start in STARTS:
            a, b = (r[start] for r in pair)
            for condition in CONDITIONS:
                scores = results[start].setdefault(condition, [])
                if isinstance(a, str) or isinstance(b, str):
                    scores.append(dict(failure=a if isinstance(a, str) else b))
                    continue
                if controls:
                    scores.append(fixed_filter(a[1][condition], a[0], b[1][condition], b[0]))
                    continue
                try:
                    scores.append(posterior_repeat_score(a[1][condition], a[0], b[1][condition], b[0]))
                except UnresolvedRegion as exc:
                    scores.append(dict(failure=str(exc)))
    return results
