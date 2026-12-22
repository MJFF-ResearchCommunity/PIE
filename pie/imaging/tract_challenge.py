"""Tract transfer challenges with paired, weak anatomical and scanner sources."""
import numpy as np
from nibabel.affines import apply_affine

from .anatomical_phantom import VOLUME, acquisition, manual_region, sample_manual_tissues
from .anatomical_separation import NEIGHBORS, separation_weights
from .individual_nigra import PATCH
from .nigral_origin import Geometry, angular_coefficients
from .nigral_sampling import ORIGIN
from .origin_phantom import _axes
from .posterior_map import posterior_map
from .regional_joint import _nodes, _probabilities
from .regional_signal import UnresolvedRegion
from .separation_phantom import _signals, _tensors
from .weak_sources import weak_scores


FRACTIONS = dict(silent=None, anatomy=1., scanner=0., a10=.1, a25=.25, a50=.5, a75=.75, a90=.9)
METHODS = ("smooth", "tract")


def _observations(case, side, visit, pose, labels, affine, region, grid, motion, phase, truth_center, cut,
                  stress, displacement, g, tensors, strengths, exterior, intervention):
    ijk = region.voxels(grid, VOLUME)
    points = apply_affine(grid, ijk)
    actual, target, x, y, z = sample_manual_tissues(
        labels, affine, side, truth_center, cut, points, grid, motion, phase)
    cst = stress.sample(np.stack((x, y, z), axis=-1), displacement, side)[..., 0]
    tract = cst*(actual == 0)
    stn, red = NEIGHBORS[side]
    truth = np.column_stack([field.mean(1) for field in
                             (target, actual == stn, actual == red, tract*(x < 0), tract*(x >= 0))])
    rng = np.random.default_rng([20261233, case, side, 1+visit])
    directions = rng.permutation(g, axis=1) if visit else g
    noise = rng.normal(0., .025, (len(ijk), directions.shape[1]))
    mixed = truth
    if intervention in ("no_exterior", "neither"):
        mixed = truth.copy()
        mixed[:, 1:] = 0.
    if intervention in ("no_noise", "neither"):
        noise.fill(0.)
    readings = _signals(mixed, directions, pose, tensors, noise, strengths, exterior)
    return ijk, points, truth, directions, readings


def _acquire(case, side, poses, labels, affine, patch, atlas, template, stress, strengths, exterior, intervention):
    center, cut = manual_region(labels, affine, side)
    pivot = apply_affine(affine, ORIGIN+(np.array(PATCH)-1)/2.)
    rng = np.random.default_rng([20261233, case, side])
    tensors = _tensors(_axes(rng, 6))
    displacement = _axes(rng, 1)[:, 0]
    g = _axes(rng, 300//len(poses))
    rows = {k: [] for k in METHODS}
    stats = {k: [] for k in METHODS}
    available = []
    for visit, pose in enumerate(poses):
        grid, mapping, motion, phase = acquisition(130000+case, visit, affine)
        grid[:3, :3] = pose.T @ grid[:3, :3]
        grid[:3, 3] = pivot+pose.T @ (grid[:3, 3]-pivot)
        region = posterior_map(patch, affine, side, mapping)
        ijk, p, truth, directions, y = _observations(
            case, side, visit, pose, labels, affine, region, grid, motion, phase, center, cut,
            stress, displacement, g, tensors, strengths, exterior, intervention)
        offsets, normals = _nodes()
        raster = p[:, None, :]+offsets @ grid[:3, :3].T+.45*normals
        f = _probabilities(region(raster, np.zeros(4)), 3, raster.shape[:2])
        geom = Geometry(f, p, ijk[:, 2])
        nuclei = atlas.sample(geom, region.center, side)
        profiles = template.outside(geom, region.center, side)
        available.append([*np.any(profiles > 0, axis=0).tolist(), bool(truth[:, 3:].any())])
        for name in METHODS:
            w = separation_weights(geom, nuclei, allow_empty=True,
                                   tracts=profiles if name == "tract" else None)
            stats[name].append((w @ truth[:, 0], np.linalg.norm(w), w @ truth[:, 3:].sum(1), *(w @ profiles)))
            signal = w @ y
            curves = [angular_coefficients(signal[:, sl], directions[:, sl]).reshape(-1, 3, 3)
                      for sl in (slice(None), slice(0, None, 2), slice(1, None, 2))]
            rows[name].append(np.stack(curves))
    return rows, stats, tensors[:2], available


def challenge(case, poses, labels, affine, patch, atlas, template, stress, *, intervention="original"):
    """Keep all visits within a case and blind the weights to the stress map."""
    if intervention not in ("original", "no_noise", "no_exterior", "neither"):
        raise ValueError("Unexpected nuisance intervention")
    rng = np.random.default_rng([20261234, case])
    total, exterior = rng.uniform(.08, .16), rng.uniform(.15, .30)
    strengths = {k: (total*f, total*(1.-f)) if f is not None else (0., 0.) for k, f in FRACTIONS.items()}
    try:
        sides = [_acquire(case, j, poses, labels, affine, patch, atlas, template, stress,
                          strengths, exterior, intervention) for j in (0, 1)]
    except UnresolvedRegion as exc:
        return dict(failure=str(exc))
    known = np.stack([s[2] for s in sides])
    report = dict(available=np.sum([s[3] for s in sides], axis=(0, 1)).tolist())
    for name in METHODS:
        # Reorder side, pose, split, scene into split, scene, side, pose.
        coef = np.asarray([s[0][name] for s in sides]).transpose(2, 3, 0, 1, 4, 5)
        full, norms, agreement = weak_scores(coef, poses)
        gain, noise, cst, peduncle, lemniscus = np.vstack([s[1][name] for s in sides]).T

        def rms(values):
            return float(np.sqrt(np.mean(values**2)))

        spatial = dict(target=float(gain.mean()), target_error=rms(gain-1.), noise=rms(noise),
                       cst=rms(cst), peduncle=rms(peduncle), lemniscus=rms(lemniscus))
        scenes = {}
        for i, (key, pair) in enumerate(strengths.items()):
            error = np.stack((full.anatomy[i], full.scanner[i]), axis=1)-known*np.array(pair)[None, :, None, None]
            scenes[key] = dict(error=float(np.linalg.norm(error)/np.sqrt(2.)),
                               norm=norms[i].tolist(), agreement=agreement[i].tolist())
        report[name] = dict(spatial=spatial, scenes=scenes)
    return report
