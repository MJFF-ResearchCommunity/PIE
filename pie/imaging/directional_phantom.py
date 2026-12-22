"""Matched directional noise, signal-loss and tissue challenges for local MRI."""
from dataclasses import replace

import numpy as np
from scipy.stats import spearmanr

from . import regional_phantom as ph
from .directional_quality import angular_test, shell_quality
from .directional_training import SEED, compare_quality
from .multitissue_experiment import MultitissueComparison

CASES = tuple(range(40000, 40100))
SHELL_CASES = tuple(range(40100, 40200))
CONDITIONS = ("uniform", "variable", "dropout", "plane", "tract", "combined", "focal")
SHELL_CONDITIONS = CONDITIONS + ("scaled", "mixed")


def rank_agreement(a, b):
    if len(a) != len(b) or len(a) < 3:
        raise ValueError("Expected matched vectors")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def dispersion_record(info, vectors, *, seed):
    low, high = np.percentile(info.dispersion, [10, 90])
    test = angular_test(info.dispersion[None], vectors, seed=seed)
    return dict(scale=float(np.median(info.dispersion)), ratio=float(high/low) if low > 0 else None,
                skill=test.skill, p=test.pvalue, directional=test.skill > 0 and test.pvalue <= .05,
                flagged=int(info.flagged.sum()), cells=int(info.flagged.size))


def _regions(points, geometry):
    x, y, z = np.moveaxis((points-geometry.center) @ geometry.rotation, -1, 0)
    a, b, c = geometry.radii
    dz = z-geometry.bend*((x/a)**2-.2)
    inside = (x/a)**2+(y/b)**2+(dz/c)**2 <= 1.
    return np.where(inside, (y >= 0).astype(int), 2)


class CurvedTarget:
    """An anatomical prior without access to the simulated band or corruption."""
    def __init__(self, geometry):
        self.geometry = geometry

    def __call__(self, points, delta):
        p = self.geometry
        current = replace(p, center=p.center+delta[:3], radii=p.radii*(1.+delta[3]))
        return _regions(points, current)

    def design(self, indices, grid):
        from nibabel.affines import apply_affine
        from .regional_joint import AnatomicalPrior

        centers = apply_affine(grid, indices)
        prior = AnatomicalPrior(centers, grid[:3, :3], self, regions=3)
        d = (np.indices((4, 4, 4)).reshape(3, -1).T+.5)/4.-.5
        samples = self(centers[:, None, :]+d @ grid[:3, :3].T, np.zeros(4))
        return prior, centers, (samples == 0).mean(1)


def _unit(rng):
    x = rng.normal(size=3)
    return x/np.linalg.norm(x)


def acquisitions(case, *, shell_challenge=False):
    """Yield paired measurements. Only the evaluator receives the truth tables."""
    if case not in (SHELL_CASES if shell_challenge else CASES):
        raise ValueError("Unknown directional scene")
    rng = np.random.default_rng([SEED, case])
    scene = ph.anatomy(case)
    scene = replace(scene, radii=scene.radii*np.array([1., 1.5, 1.25]))
    centers, grid = ph.geometry(scene.phase, 0)
    idx = np.indices(ph.SHAPE).reshape(3, -1).T
    planes = idx[:, 2]
    start = replace(scene, center=scene.center+.5*_unit(rng))
    b, g = ph.encoding()
    model = MultitissueComparison(CurvedTarget(start), idx, grid, b, g, 90.)
    cube, normals = ph._integration()
    pts = centers[:, None, :]+cube @ grid[:3, :3].T+.45*normals
    label = _regions(pts, scene)
    x, y, z = np.moveaxis(pts, -1, 0)
    band = (label == 2) & (x+.3*z < 1.6*np.sin(.5*y+rng.uniform(-np.pi, np.pi)))
    response = ph.curves(scene, 0, 90.)[0, [0, 2, 3, 4]]
    fractions = np.column_stack([(label == k).mean(1) for k in range(3)])
    t = band.mean(1)
    original = fractions @ response[:3]
    with_tract = original+np.outer(t, response[3]-response[2])
    cosine = (_unit(rng) @ g)**2
    plane_cosine = (_unit(rng) @ g)**2
    signal_loss = np.zeros((5, len(b)), bool)
    for shell in (500, 1500):
        frames = rng.choice(np.flatnonzero(b == shell), 2, replace=False)
        signal_loss[rng.integers(0, 5, size=2), frames] = True
    real, imag = rng.normal(size=(2, *original.shape))
    for condition in (SHELL_CONDITIONS if shell_challenge else CONDITIONS):
        clean = (with_tract if condition in ("tract", "combined", "mixed") else original).copy()
        sd = .035*(1.+(2.*cosine if condition in ("variable", "combined") else np.zeros(len(b))))
        events = np.zeros_like(signal_loss)
        if condition in ("dropout", "combined"):
            events = signal_loss
            clean[events[planes]] *= .4
        elif condition == "plane":
            clean[planes == 2] *= 1.-.4*plane_cosine
        elif condition == "scaled":
            clean *= np.exp(-.0006*np.outer(t, plane_cosine*b))
        elif condition in ("focal", "mixed"):
            # The same spatial gain can act alone or alongside a tract.
            clean *= 1.-.6*np.outer(t, plane_cosine)
        data = np.hypot(clean+real*sd, imag*sd)
        yield condition, model, data, planes, sd, events, scene.fraction


def run_case(case):
    results = {}
    for condition, model, data, planes, sd, events, truth in acquisitions(case):
        b, v = model.b, model.v
        measured = compare_quality(model, data, planes, (case,), noise_sd=.035)
        hits = flags = cells = 0
        for shell in (500, 1500):
            take = b == shell
            info = shell_quality(data[:, take], v[:, take], planes, baseline=np.median(data[:, b == 0]))
            hits += int((info.flagged & events[:, take]).sum())
            flags += int(info.flagged.sum())
            cells += info.flagged.size
        high = dispersion_record(info, v[:, take], seed=[SEED, 21, case])
        high["agreement"] = rank_agreement(sd[take], info.dispersion)
        results[condition] = dict(**measured, high=high, truth=truth, hits=hits, flags=flags,
                                  losses=int(events.sum()), cells=cells)
    return dict(case=case, results=results)
