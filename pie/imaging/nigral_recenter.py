"""Paired whole-nigra translation guided by a fixed structural susceptibility field."""
from itertools import product

import numpy as np

from .individual_nigra import PATCH
from .nigral_rank import _field
from .nigral_sampling import MANUAL, _affine


def _move(array, step):
    """Shift a crop by integer voxels with zero padding, never circular wrap."""
    output = np.zeros_like(array)
    src = tuple(slice(max(0, -k), min(size, size-k)) for size, k in zip(array.shape, step))
    dst = tuple(slice(max(0, k), min(size, size+k)) for size, k in zip(array.shape, step))
    output[dst] = array[src]
    return output


def recenter_bilateral(patch, soft, contrast, affine):
    """Translate both sides together once, before selecting any diffusion-grid samples.

    Use a common structural score, a displacement penalty and a hard limit
    in millimeters. Preserve the side, shape and size of each predicted mask.
    No reference annotation or diffusion signal is an input.
    """
    labels = np.asarray(patch)
    soft, scores = _field(soft), _field(contrast)
    spacing = _affine(affine)[:3, :3]
    if (labels.shape != PATCH or not np.isin(labels, (0, *MANUAL)).all()
            or not np.allclose(spacing, np.diag([-2/3, 2/3, 2.]), rtol=0, atol=.001)):
        raise ValueError("Require the original challenge patch and orientation")
    sides = [np.argwhere(labels == value) for value in MANUAL]
    if any(len(x) == 0 for x in sides):
        raise ValueError("Both sides required")
    edge = PATCH[0] // 2
    lower = np.stack([x.min(0) for x in sides])
    upper = np.stack([x.max(0) for x in sides])
    if lower[0, 0] < edge or upper[1, 0] >= edge:
        raise ValueError("Incorrect hemisphere membership")
    radius = np.floor(4./np.linalg.norm(spacing, axis=0)+1.e-6).astype(int)
    low = np.maximum(-radius, -lower.min(0))
    high = np.minimum(radius, np.array(PATCH)-1-upper.max(0))
    low[0] = max(low[0], edge-lower[0, 0])
    high[0] = min(high[0], edge-1-upper[1, 0])

    def evidence(step):
        return .5*sum(float(scores[tuple((x+step).T)].mean()) for x in sides)

    baseline = evidence(np.zeros(3, dtype=int))
    best = (-round(baseline, 12), 0., (0, 0, 0))
    for step in product(*(range(x, y+1) for x, y in zip(low, high))):
        square = float(np.sum(np.square(spacing @ step)))
        if square <= 16.+1.e-10:
            score = evidence(step)-.005*square
            best = min(best, (-round(score, 12), round(square, 12), step))
    gain = round(-best[0]-baseline, 12)
    chosen = best[2] if gain >= .01 else (0, 0, 0)
    distance = float(np.linalg.norm(spacing @ chosen))
    return _move(labels, chosen), _move(soft, chosen), dict(
        distance_mm=distance, step=[int(v) for v in chosen], penalized_gain=gain if distance else 0.)
