"""Paired supervision for independent single-scan motion review scores."""
import numpy as np

from .motion_artifacts import ARTIFACT_FEATURES
from .motion_calibration import SliceMotionModel, _feature_matrix, _ids, _protocol


def fit_paired_artifact_review(frame, people, roles, *, protocol):
    """Learn within-person differences, then score single scans independently.

    The logit is a ranking function. Its origin is arbitrary, so an
    independent set of same-protocol references is essential for flags.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    keys = _ids(people)
    x = _feature_matrix(frame, ARTIFACT_FEATURES)
    y = np.asarray(roles)
    if (len(keys) != len(x) or y.shape != (len(x),) or not np.isin(y, (0, 1)).all()
            or len(set(keys)) < 20 or len(keys) != 2 * len(set(keys))
            or len(set(zip(keys, y))) != len(keys)):
        raise ValueError("Expected one affected and one reference acquisition per person")
    by_role = dict(zip(zip(keys, y), x))
    differences = np.stack([by_role[k, 1] - by_role[k, 0] for k in sorted(set(keys))])
    if not np.isfinite(differences).all() or not np.any(differences):
        raise ValueError("No usable differences")
    design = np.vstack((differences, -differences))
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=False))
    model.fit(design, np.repeat([1, 0], len(differences)))
    if model[-1].n_iter_.max() >= 2000:
        raise ValueError("Paired motion model did not converge")
    return SliceMotionModel(_protocol(protocol), ARTIFACT_FEATURES, frozenset(keys), model)
