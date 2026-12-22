"""Semi-synthetic diffusion acquisitions on irregular manual anatomical rasters."""
from functools import lru_cache

from nibabel.affines import apply_affine
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtri
from scipy.stats import qmc

from . import regional_phantom as ph
from .individual_nigra import CROP, PATCH
from .nigral_joint import RegionalComparison
from .nigral_sampling import MANUAL, ORIGIN, _affine
from .posterior_map import posterior_map
from .regional_signal import UnresolvedRegion

SEED = 2026122230
VOLUME = (48, 48, 32)
STARTS = ("qsm", "t1", "manual")


def unit(rng):
    x = rng.normal(size=3)
    return x/np.linalg.norm(x)


def acquisition(case, visit, affine):
    """Return one scan grid, one initial registration and residual motion."""
    rng = np.random.default_rng([SEED, case, visit])
    axes = 2.*Rotation.from_euler("xyz", rng.uniform(-10., 10., 3), degrees=True).as_matrix()
    field_center = apply_affine(_affine(affine), ORIGIN+(np.array(PATCH)-1)/2)
    grid = np.eye(4)
    grid[:3, :3] = axes
    grid[:3, 3] = field_center-axes @ ((np.array(VOLUME)-1)/2+rng.uniform(-.5, .5, 3))
    mapping = np.eye(4)
    mapping[:3, 3] = .7*unit(rng)
    return grid, mapping, .2*unit(rng), rng.uniform(-np.pi, np.pi)


@lru_cache(maxsize=1)
def quadrature():
    nodes = qmc.Sobol(6, scramble=True, seed=SEED).random_base2(8)
    return nodes[:, :3]-.5, ndtri(nodes[:, 3:].clip(1.e-8, 1.-1.e-8))


def manual_region(labels, affine, side):
    """Derive the endpoint independently of the estimator's raster sampler."""
    code = MANUAL[side]
    idx = np.argwhere(labels == code)
    if not len(idx) or len(idx) != np.count_nonzero(labels[CROP] == code):
        raise ValueError("Manual target missing or outside anatomical field")
    world = apply_affine(affine, idx)
    cut = np.median(world[:, 1])
    subset = world[world[:, 1] < cut]
    if not len(subset):
        raise ValueError("No manual posterior target")
    return subset.mean(0), cut


def render(labels, affine, side, center, cut, points, grid, motion, phase, *, tract_mask=None):
    """Return the standard seven-column phantom mixture."""
    mix, _ = render_with_exterior(labels, affine, side, center, cut, points, grid, motion, phase,
                                  tract_mask=tract_mask)
    return mix


def sample_manual_tissues(labels, affine, side, center, cut, points, grid, motion, phase):
    """Sample truth once for every source on the same distorted physical grid."""
    cube, normals = quadrature()
    xyz = points[:, None, :]+cube @ grid[:3, :3].T+.45*normals+motion
    xyz[:, :, 1] += .2*np.sin(.35*xyz[:, :, 0]+phase)*np.cos(.25*xyz[:, :, 2])
    idx = np.floor(apply_affine(np.linalg.inv(affine), xyz)+.5).astype(int)
    if (idx < 0).any() or (idx >= labels.shape).any():
        raise ValueError("Renderer exceeded manual image bounds")
    actual = labels[tuple(np.moveaxis(idx, -1, 0))]
    source_y = apply_affine(affine, idx)[..., 1]
    target = (actual == MANUAL[side]) & (source_y < cut)
    x, y, z = np.moveaxis(xyz-center, -1, 0)
    return actual, target, x, y, z


def render_with_exterior(labels, affine, side, center, cut, points, grid, motion, phase, *, tract_mask=None):
    """Integrate manual voxels directly. Unlabelled tract pattern is synthetic."""
    actual, target, x, y, z = sample_manual_tissues(
        labels, affine, side, center, cut, points, grid, motion, phase)
    # The anterior remainder and other annotated nuclei get tissue responses.
    # For unlabelled voxels vary the tract boundary independently of the fit.
    band = (z+.32*y < 1.8*np.sin(x*.55)-.5) if tract_mask is None else tract_mask(x, y, z)
    if band.shape != actual.shape or band.dtype != bool:
        raise ValueError("Expected a Boolean tract mask at every sample")
    tract = (actual == 0) & band
    ids = np.where(target, 0, np.where(tract, 4, 2))+(x >= 0)
    mix = np.column_stack([(ids == j).mean(axis=1) for j in range(7)])
    return mix, (actual != MANUAL[side]).mean(axis=1)


CONDITIONS = ("original", "no_tract", "no_variation", "neither")


def tissue_responses(scene, condition):
    """Controlled ablations. Preserve each tissue's original fraction changes."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown tissue condition")
    vary = condition in ("original", "no_tract")
    curves = ph.curves(scene, int(vary), 90.)
    if condition in ("no_tract", "neither"):
        curves[:, 4:6] = curves[:, 2:4]
    return curves


def simulate_side(case, visit, side, labels, affine, predictions, *, factorial=False,
                  comparison=RegionalComparison, variation=None):
    """Pair methods on identical readings even where their sampling boxes differ."""
    if variation is not None and factorial:
        raise ValueError("Use one experimental design at a time")
    index = case if variation is None else variation.index
    grid, mapping, motion, phase = acquisition(index, visit, affine)
    center, cut = manual_region(labels, affine, side)
    scene = ph.anatomy(10000+index)
    manual = np.where(np.isin(labels[CROP], MANUAL), labels[CROP], 0).astype(np.uint8)
    regions, coords, results = {}, {}, {}
    for name in STARTS:
        try:
            region = (posterior_map(manual, affine, side, np.eye(4)) if name == "manual"
                      else posterior_map(predictions[name], affine, side, mapping))
            coords[name] = region.voxels(grid, VOLUME)
            regions[name] = region
        except UnresolvedRegion as exc:
            results[name] = dict(start=None, states=[comparison.unavailable(str(exc)) for _ in ph.STATES])
    conditions = CONDITIONS if factorial else CONDITIONS[:1]
    if variation is not None:
        conditions = variation.conditions
    outputs = {k: results.copy() for k in conditions}
    if coords:
        all_idx, inverse = np.unique(np.concatenate(list(coords.values())), axis=0, return_inverse=True)
        mix = render(labels, affine, side, center, cut, apply_affine(grid, all_idx), grid, motion, phase,
                     tract_mask=None if variation is None else variation.mask)
        models = {k: comparison(regions[k], coords[k], grid, *ph.encoding(), 90.)
                  for k in coords}
        for key, output in outputs.items():
            if variation is None:
                rng = np.random.default_rng([SEED, case, visit, 1, side])
                curves = tissue_responses(scene, key)
            else:
                rng = variation.noise(visit)
                curves = variation.responses(scene, key)
            observations = ph.observe(curves, mix, .035, rng)
            for name, take in zip(coords, inverse.reshape(len(coords), -1), strict=True):
                if variation is not None and name not in variation.starts[key]:
                    continue
                if factorial and key != "original" and name == "t1":
                    continue
                states = [models[name].measure(data[take], noise_sd=.035) for data in observations]
                output[name] = dict(start=regions[name].center.tolist(), states=states)
    trials = {k: dict(case=case, visit=visit, side=side, truth=scene.fraction,
                      center=center.tolist(), results=v) for k, v in outputs.items()}
    return trials if factorial or variation is not None else trials["original"]
