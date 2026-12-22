"""Research-only anatomical rankings within an unchanged posterior candidate set."""
from functools import lru_cache
from itertools import product

import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .individual_nigra import PATCH, largest_sides
from .nigral_placement import posterior_core
from .nigral_reference import sample_count
from .nigral_sampling import MANUAL, ORIGIN, _affine, _rigid

SPACING = (2/3, 2/3, 2.)


def _patch(values):
    data = np.asarray(values, np.float32)
    if data.shape != PATCH or not np.isfinite(data).all() or np.ptp(data) <= 0:
        raise ValueError("Expected a finite nonconstant normalized image patch")
    return data


def soft_prediction(model, t1):
    """Return the original hard mask and a separate reflection-averaged field."""
    import torch

    x = torch.from_numpy(_patch(t1).T.copy())[None, None].to(next(model.parameters()).device)
    model.eval()
    with torch.inference_mode():
        direct = model(x).sigmoid()
        alternate = model(x.flip(-1)).sigmoid().flip(-1)
    if (direct.shape != x.shape or alternate.shape != x.shape or
            not torch.isfinite(direct).all() or not torch.isfinite(alternate).all()):
        raise ValueError("Invalid T1 inference")
    prediction = direct[0, 0].cpu().numpy().T
    return largest_sides(prediction), ((direct+alternate)*.5)[0, 0].cpu().numpy().T


@lru_cache(maxsize=1)
def _coordinates():
    xyz = np.indices(PATCH, dtype=np.float32)
    xyz[0] = np.abs(xyz[0] - (PATCH[0]-1)/2)
    xyz.setflags(write=False)
    return xyz


def contrast_features(t1, qsm):
    """Image features for co-registered challenge-grid patches in x,y,z order."""
    columns = list(_coordinates())
    for patch in (t1, qsm):
        x = _patch(patch)
        columns.append(x)
        for scale in (1., 2.):
            mean = gaussian_filter(x, scale/np.array(SPACING))
            gradient = np.sqrt(sum(g*g for g in np.gradient(mean, *SPACING)))
            columns.extend([mean, x-mean, gradient])
    return np.stack(columns, axis=-1)


def training_sample(t1, qsm, foreground, rng):
    """Sample only the supplied development case. No validation images enter training."""
    truth = np.asarray(foreground)
    if truth.shape != PATCH or truth.dtype != bool or not truth.any():
        raise ValueError("Expected a nonempty binary development mask")
    near = ~truth & (distance_transform_edt(~truth, sampling=SPACING) <= 3.)
    if not near.any():
        raise ValueError("Missing adjacent background")

    def sample(mask, n):
        pool = np.flatnonzero(mask)
        return rng.choice(pool, n, replace=len(pool) < n)

    idx = np.concatenate((sample(truth, 256), sample(near, 512), rng.choice(truth.size, 512, replace=False)))
    data = contrast_features(t1, qsm)
    return data.reshape(truth.size, -1)[idx], truth.ravel()[idx]


def fit_contrast_rank(features, labels):
    """Fit an anatomical ranker. Sampling changes prevalence, so scores are not calibrated."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, y = np.asarray(features), np.asarray(labels)
    if (x.ndim != 2 or x.shape[1] != 17 or not np.isfinite(x).all() or y.shape != (len(x),)
            or y.dtype != bool or np.unique(y).size != 2):
        raise ValueError("Invalid contrast training sample")
    return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, learning_rate=.08,
                                          l2_regularization=1., early_stopping=False,
                                          random_state=20261221).fit(x, y)


def susceptibility_rank(model, t1, qsm):
    """Score a matched susceptibility scan without consulting its labels."""
    data = contrast_features(t1, qsm)
    return model.predict_proba(data.reshape(-1, data.shape[-1]))[:, 1].reshape(PATCH)


def _field(value):
    value = np.asarray(value, float)
    if (value.shape != PATCH or not np.isfinite(value).all() or np.ptp(value) <= 0
            or np.any((value < 0) | (value > 1))):
        raise ValueError("Need bounded finite anatomical scores")
    return value


def ranked_posterior(patch, source_affine, shape, affine, to_source, *, soft, qsm_rank=None,
                     volume_mm3=96., brain=None):
    """Rank fixed posterior candidates by subvoxel-averaged anatomical evidence.

    Keep baseline and new selections on the same grid. An undersized side
    remains empty. Neither diffusion signal nor reference labels inform ranking.
    """
    source, grid, transform = _affine(source_affine), _affine(affine), _rigid(to_source)
    fields = {"soft": _field(soft)}
    if qsm_rank is not None:
        fields["assisted"] = .25*fields["soft"] + .75*_field(qsm_rank)
    masks, qc = posterior_core(patch, source, shape, grid, transform,
                               volume_mm3=volume_mm3, brain=brain)
    full = masks["full"]
    masks.update({k: np.zeros_like(full) for k in fields})
    count = sample_count(grid, volume_mm3)
    mapping = np.linalg.inv(source) @ transform @ grid
    offsets = (np.array(list(product(range(4), repeat=3))) + .5)/4 - .5
    sigma = .65/np.linalg.norm(source[:3, :3], axis=0)
    for side, code in enumerate(MANUAL, 101):
        points = np.argwhere(full == side)
        if len(points) < count:
            continue
        where = apply_affine(mapping, points[:, None, :]+offsets) - ORIGIN
        votes = qc["occupancy"][full[full > 0] == side, 0].astype(int)
        half = np.arange(PATCH[0])[:, None, None] >= PATCH[0]//2
        half = half if code == 12 else ~half
        for key, scores in fields.items():
            density = gaussian_filter(scores*half, sigma, mode="constant")
            values = map_coordinates(density, where.transpose(2, 0, 1), order=1, mode="grid-constant")
            rank = np.lexsort((np.arange(len(points)), -votes, -np.round(values.mean(1), 12)))
            masks[key][tuple(points[rank[:count]].T)] = side
    return masks, qc
