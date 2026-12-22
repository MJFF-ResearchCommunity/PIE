"""Exploratory controls for coherence of a local directional MRI component."""
import numpy as np

from .anatomical_evidence import estimate
from .multitissue import directional_contrast, shell_folds
from .posterior_map import posterior_map


def permuted_blocks(blocks, rng):
    """Shuffle each row independently within its shell, preserving row moments."""
    return np.concatenate([rng.permuted(block, axis=1) for block in blocks], axis=1)


def angular_control(training, bvals, outside, *, noise_sd, seed, draws=99):
    """Compare the angular statistic with disrupted between-voxel correspondence."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Need a positive integer number of permutations")
    _, observed = directional_contrast(training, bvals, outside, noise_sd=noise_sd)
    shell = np.rint(np.asarray(bvals, float)/100.)
    x = np.asarray(training, float)[np.asarray(outside) >= .95]
    blocks = []
    for key in np.unique(shell[shell > 0]):
        block = x[:, shell == key]
        blocks.append(block-block.mean(1, keepdims=True))
    shape = (len(x), sum(a.shape[1] for a in blocks))
    divisor = noise_sd*np.sqrt(shape).sum()
    rng = np.random.default_rng(seed)
    shuffled = np.empty(draws)
    for i in range(draws):
        y = permuted_blocks(blocks, rng)
        y -= y.mean(0)
        shuffled[i] = np.linalg.svd(y, compute_uv=False)[0]/divisor
    return dict(observed=observed, median=float(np.median(shuffled)), draws=draws,
                active=int((shuffled > 1.25).sum()), above=bool(observed > shuffled.max()))


def visit_controls(sample, saved, panel, index):
    """Check every training fold, including sides rejected by the tensor fit."""
    results = []
    for side in (0, 1):
        region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
        indices = region.voxels(sample["grid"], sample["shape"])
        if not np.array_equal(indices, sample[f"indices{side}"]):
            raise ValueError("Changed native coordinates")
        prior = region.design(indices, sample["grid"])[0]
        b, y = sample["b"], sample[f"signal{side}"]
        expected = saved[side]["multitissue"]
        if expected["strengths"] is None:
            raise ValueError("Missing original training-fold diagnostics")
        folds = []
        for fold, train in enumerate(reversed(shell_folds(b))):
            x = np.asarray(y, float)[:, train]
            sd = .035*float(np.median(x[:, b[train] <= 5]))
            r = angular_control(x, b[train], prior.base[:, 2], noise_sd=sd,
                                seed=[2026122241, panel, index, side, fold])
            folds.append(r)
        values = [v["observed"] for v in folds]
        if values != expected["strengths"] or sum(x > 1.25 for x in values) != expected["active"]:
            raise ValueError("Original activation statistic changed")
        results.extend(folds)
    return results


def coherence_summary(visits, people):
    if len(visits) != 2*people or any(len(v) != 4 for v in visits):
        raise ValueError("Incomplete paired visits")
    rows = [row for v in visits for row in v]
    if any(r["draws"] != 99 or not 0 <= r["active"] <= 99 for r in rows):
        raise ValueError("Unexpected control counts")
    activations = np.array([r["active"] for r in rows]).reshape(people, 8)
    return dict(people=people, total=len(rows), above=sum(r["above"] for r in rows),
                observed=float(np.median([r["observed"] for r in rows])),
                shuffled=float(np.median([r["median"] for r in rows])),
                activations=int(activations.sum()), draws=99*len(rows),
                person_percent=estimate(100.*activations.sum(axis=1)/(8*99)))
