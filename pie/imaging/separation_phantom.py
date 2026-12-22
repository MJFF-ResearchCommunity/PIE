"""Known simultaneous anatomical and scanner sources on independently labeled anatomy."""
import numpy as np
from nibabel.affines import apply_affine
from scipy.spatial.transform import Rotation

from .anatomical_phantom import VOLUME, acquisition, manual_region, sample_manual_tissues
from .anatomical_separation import METHODS, NEIGHBORS, separation_weights
from .head_rotation import classify_pair, frame_similarity
from .individual_nigra import PATCH
from .mixed_frames import amplitudes, separate_frames, threshold_sources
from .nigral_origin import Geometry, angular_coefficients
from .nigral_sampling import ORIGIN
from .origin_phantom import _axes
from .posterior_map import posterior_map
from .regional_joint import _nodes, _probabilities
from .regional_signal import UnresolvedRegion


NOMINAL = dict(silent=(0., 0.), anatomy=(.12, 0.), scanner=(0., .12), mixed=(.06, .06))
SCENES = dict(**NOMINAL, noise=(0., 0.), split=(0., 0.), unequal=(.09, .03))
POSES = np.stack([Rotation.from_euler(axis, value, degrees=True).as_matrix()
                  for axis, value in zip("zzzxx", [0, 25, -25, 25, -25], strict=True)])
SEED = 20261230


def _tensors(g):
    return np.sqrt(1.5)*(g.T[:, :, None]*g.T[:, None, :]-np.eye(3)/3.)


def _truth(labels, affine, side, center, cut, points, grid, motion, phase):
    actual, target, x, y, z = sample_manual_tissues(
        labels, affine, side, center, cut, points, grid, motion, phase)
    band = (actual == 0) & (z+.32*y < 1.8*np.sin(x*.55)-.5)
    stn, red = NEIGHBORS[side]
    return np.column_stack([v.mean(1) for v in (target, actual == stn, actual == red,
                                                band & (x < 0), band & (x >= 0))])


def _signals(truth, directions, pose, tensors, noise, scenes, exterior):
    """Simulate complete angular readings before applying any tissue estimator."""
    head = pose.T @ directions
    curves = np.einsum("id,kij,jd->kd", head, tensors, head)
    scanner = np.einsum("id,ij,jd->d", directions, tensors[1], directions)
    base = .36+noise
    nuclei = .12*truth[:, 1:3] @ curves[2:4]
    tract = exterior*np.outer(truth[:, 3:].sum(1), curves[4])
    split = exterior*truth[:, 3:] @ curves[4:6]
    signals = []
    for name, (a, b) in scenes.items():
        if name == "noise":
            signals.append(base)
        else:
            signals.append(base+nuclei+(split if name == "split" else tract)
                           +np.outer(truth[:, 0], a*curves[0]+b*scanner))
    return np.stack(signals)


def _spatial_check(estimated, reference):
    scores = {}
    for i, name in enumerate(("stn", "red")):
        v = reference[:, i]
        scores[name] = {}
        for j, key in enumerate(("aligned", "exchanged")):
            p = estimated[:, i if not j else 1-i]
            denom = np.linalg.norm(p)*np.linalg.norm(v)
            scores[name][key] = float(p @ v/denom) if denom > 0 else None
    return scores


def _side(case, side, labels, affine, patch, atlas, allow_empty, *,
          scenes=SCENES, seed=SEED, offset=90000, exterior=.22):
    center, cut = manual_region(labels, affine, side)
    pivot = apply_affine(affine, ORIGIN+(np.array(PATCH)-1)/2.)
    rng = np.random.default_rng([seed, case, side])
    directions = _axes(rng, 60)
    tensors = _tensors(_axes(rng, 6))
    observations = {m: [] for m in METHODS}
    alignments, diagnostics = [], {m: [] for m in METHODS}
    for visit, pose in enumerate(POSES):
        grid, transform, motion, phase = acquisition(offset+case, visit, affine)
        grid[:3, :3] = pose.T @ grid[:3, :3]
        grid[:3, 3] = pivot+pose.T @ (grid[:3, 3]-pivot)
        region = posterior_map(patch, affine, side, transform)
        ijk = region.voxels(grid, VOLUME)
        points = apply_affine(grid, ijk)
        offsets, normals = _nodes()
        samples = points[:, None, :]+offsets @ grid[:3, :3].T+.45*normals
        f = _probabilities(region(samples, np.zeros(4)), 3, samples.shape[:2])
        geom = Geometry(f, points, ijk[:, 2])
        neighbors = atlas.sample(geom, region.center, side)
        truth = _truth(labels, affine, side, center, cut, points, grid, motion, phase)
        alignment = _spatial_check(neighbors, truth[:, 1:3])
        if allow_empty:
            alignment["omitted"] = (~np.any(neighbors != 0., axis=0)).tolist()
        alignments.append(alignment)
        noise_rng = np.random.default_rng([seed, case, side, visit+1])
        g = directions if not visit else noise_rng.permutation(directions, axis=1)
        y = _signals(truth, g, pose, tensors, noise_rng.normal(0., .025, (len(points), 60)),
                     scenes, exterior)
        for method in METHODS:
            try:
                w = separation_weights(geom, neighbors, method, allow_empty=allow_empty)
                target, stn, red, left, right = w @ truth
                diagnostics[method].append(dict(target=float(target), stn=float(stn), red=float(red),
                                                band=float(left+right), gain=float(np.linalg.norm(w))))
                readings = angular_coefficients(w @ y, g).reshape(len(y), 3, 3)
                observations[method].append(readings)
            except UnresolvedRegion as exc:
                diagnostics[method].append(dict(failure=str(exc)))
    return observations, diagnostics, alignments, tensors[:2]


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def _summarize_method(sides, method, conditions=SCENES):
    detail = [d for side in sides for d in side[1][method]]
    if any("failure" in item for item in detail):
        return dict(failure=next(item["failure"] for item in detail if "failure" in item))
    target = np.array([x["target"] for x in detail])
    spatial = {k: _rms([x[k] for x in detail]) for k in ("stn", "red", "band", "gain")}
    spatial.update(nuclei=float(np.hypot(spatial["stn"], spatial["red"])),
                   target=float(target.mean()), error=_rms(target-1.))
    # Preserve both sides through estimation. Summarize only after fitting.
    y = np.stack([s[0][method] for s in sides]).transpose(2, 0, 1, 3, 4)
    response = separate_frames(y, POSES, cross_validate=True)
    scales = amplitudes(response)
    truth = np.stack([s[3] for s in sides])
    scenes = {}
    for i, (name, norms) in enumerate(conditions.items()):
        delta = np.stack([response.anatomy[i], response.scanner[i]], axis=1)
        delta -= truth*np.array(norms)[None, :, None, None]
        v = dict(pair=scales[i].tolist(), call=threshold_sources(scales[i]),
                 error=float(np.sqrt(np.sum(delta*delta)/2.)), prediction=_rms(response.prediction_error[i]))
        if method == "prior":
            v["legacy"] = classify_pair([frame_similarity(*side[:2], POSES[1]) for side in y[i]])
        scenes[name] = v
    return dict(spatial=spatial, scenes=scenes)


def observation(case, labels, affine, predictions, atlas, *, allow_empty=False):
    """One independent unit for calibration or scoring, retaining all failures."""
    try:
        sides = [_side(case, s, labels, affine, predictions["qsm"], atlas, allow_empty) for s in (0, 1)]
    except UnresolvedRegion as exc:
        return {m: dict(failure=str(exc)) for m in METHODS}
    out = {m: _summarize_method(sides, m) for m in METHODS}
    out["alignment"] = [item for side in sides for item in side[2]]
    return out


def variable_observation(case, labels, affine, predictions, atlas):
    """Change response strength, anatomy-to-scanner share and exterior strength."""
    rng = np.random.default_rng([20261232, case])
    total = rng.uniform(.08, .16)
    share = rng.uniform(.25, .75)
    exterior = rng.uniform(.15, .30)
    splits = dict(anatomy=1., scanner=0., mixed=share, a75=.75, a25=.25, a90=.9, a10=.1)
    conditions = {"silent": (0., 0.)}
    conditions.update({k: (total*f, total*(1.-f)) for k, f in splits.items()})
    try:
        sides = [_side(case, s, labels, affine, predictions["qsm"], atlas, True,
                       scenes=conditions, seed=20261231, offset=110000, exterior=exterior)
                 for s in (0, 1)]
        result = _summarize_method(sides, "smooth", conditions)
    except UnresolvedRegion as exc:
        result = dict(failure=str(exc))
    return dict(**result, truth=conditions, exterior=exterior)
