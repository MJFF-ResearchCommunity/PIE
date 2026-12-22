"""Research-only nigral segmentation on paired QSM and T1 anatomical patches."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .individual_nigra import PATCH, largest_sides
from .nigral_rank import (
    SPACING, _field, contrast_features, fit_contrast_rank, susceptibility_rank,
)


def context_features(t1, qsm, initial):
    """Describe each voxel and its 3D and slice-specific anatomical neighborhood.

    Inputs are co-registered, normalized LAS crops. The first-stage field
    must be out of fold when creating development examples.
    """
    raw = contrast_features(t1, qsm)
    scores = _field(initial).astype(np.float32)
    columns = [scores]
    for width in (.75, 1.5, 3.):
        mean = gaussian_filter(scores, width/np.array(SPACING))
        gradient = np.sqrt(sum(g*g for g in np.gradient(mean, *SPACING)))
        columns.extend([mean, scores-mean, gradient])
    thin, broad = [gaussian_filter(scores, (width/SPACING[0], width/SPACING[1], 0))
                   for width in (1., 2.)]
    adjacent = np.zeros_like(thin)
    adjacent[:, :, 1:] += .5*thin[:, :, :-1]
    adjacent[:, :, :-1] += .5*thin[:, :, 1:]
    columns.extend([thin, broad, adjacent])
    return np.concatenate((raw, np.stack(columns, axis=-1)), axis=-1)


def context_sample(t1, qsm, initial, foreground, rng):
    """Draw disjoint strata and account for inclusion probabilities and positive cost."""
    y = np.asarray(foreground)
    if y.shape != PATCH or y.dtype != bool or not y.any():
        raise ValueError("Need a binary development mask with foreground")
    near = ~y & (distance_transform_edt(~y, sampling=SPACING) <= 3.)
    indices, weights = [], []
    for stratum, limit, cost in ((y, 512, 2.), (near, 1024, 1.), (~(y | near), 512, 1.)):
        pool = np.flatnonzero(stratum)
        if not len(pool):
            raise ValueError("Empty anatomical stratum")
        count = min(len(pool), limit)
        indices.append(rng.choice(pool, count, replace=False))
        weights.append(np.full(count, cost*len(pool)/count))
    selected = np.concatenate(indices)
    values = context_features(t1, qsm, initial)
    return values.reshape(y.size, -1)[selected], y.ravel()[selected], np.concatenate(weights)


def case_folds(count, splits=5):
    """Keep every voxel from a case in the same fold."""
    if type(count) is not int or type(splits) is not int or not 2 <= splits <= count:
        raise ValueError("Need at least one case per fold")
    cases = np.arange(count)
    for k in range(splits):
        held = cases % splits == k
        yield cases[~held], cases[held]


def cross_fitted_samples(x, y, load_case, *, seed=20261222):
    """Build the second-stage training set with group-held-out first-stage predictions.

    x and y must use case × sample × feature and case × sample order.
    load_case(index) returns a normalized T1, QSM and boolean manual crop.
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 3 or x.shape[-1] != 17 or x.shape[:2] != y.shape:
        raise ValueError("Need aligned per-case input samples")
    rng = np.random.default_rng(seed)
    for train, held in case_folds(len(x)):
        first = fit_contrast_rank(x[train].reshape(-1, 17), y[train].ravel())
        for index in held:
            t1, qsm, truth = load_case(int(index))
            initial = susceptibility_rank(first, t1, qsm)
            yield int(index), context_sample(t1, qsm, initial, truth, rng)


def fit_boundary(features, labels, weights):
    """Fit a cost-sensitive decision field. Outputs are not calibrated probabilities."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, y, w = np.asarray(features), np.asarray(labels), np.asarray(weights, float)
    if (x.ndim != 2 or x.shape[1] != 30 or not np.isfinite(x).all()
            or y.shape != (len(x),) or y.dtype != bool or np.unique(y).size != 2
            or w.shape != y.shape or not np.isfinite(w).all() or np.any(w <= 0)):
        raise ValueError("Invalid weighted boundary examples")
    model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=23, learning_rate=.075,
                                           l2_regularization=1., early_stopping=False,
                                           random_state=20261222)
    return model.fit(x, y, sample_weight=w/w.mean())


@dataclass(frozen=True)
class NigralSegmentation:
    """Predicted sides and fields on the same anatomical grid, independent of DWI."""
    labels: np.ndarray
    boundary_score: np.ndarray
    voxel_score: np.ndarray


def segment_qsm(t1, qsm, *, voxel_model, boundary_model):
    """Use only matched structural contrasts. Missing foreground remains absent."""
    initial = susceptibility_rank(voxel_model, t1, qsm)
    features = context_features(t1, qsm, initial)
    scores = boundary_model.predict_proba(features.reshape(-1, 30))[:, 1].reshape(PATCH)
    return NigralSegmentation(largest_sides(_field(scores)), scores, initial)



def project_qsm(segmentation, source_affine, target_shape, target_affine, to_source, *,
                volume_mm3=96., brain=None):
    """Select equal volumes from the new posterior masks on a physical target grid.

    The segmentation score has three times the weight of the voxel model.
    Keep PIE's existing posterior projection and selection safeguards.
    """
    from .nigral_rank import ranked_posterior

    masks, qc = ranked_posterior(segmentation.labels, source_affine, target_shape, target_affine,
                                 to_source, soft=segmentation.voxel_score,
                                 qsm_rank=segmentation.boundary_score, volume_mm3=volume_mm3,
                                 brain=brain)
    return masks["assisted"], masks["full"], qc



def segment_registered_qsm(t1, qsm, *, voxel_model, boundary_model):
    """Segment paired images on the registered PIE training grid.

    Inputs must share the original full LAS grid. For other images estimate
    a single anatomical transform first and resample both contrasts to that
    grid. A matching grid cannot by itself establish anatomical alignment.
    """
    from .individual_nigra import normalized_patch, require_grid

    for image in (t1, qsm):
        require_grid(image, t1.affine)
        if image.header.get_xyzt_units()[0] not in ("unknown", "mm"):
            raise ValueError("Expected millimeter structural images")
    return segment_qsm(normalized_patch(t1, t1.affine), normalized_patch(qsm, t1.affine),
                       voxel_model=voxel_model, boundary_model=boundary_model)
