"""Post-evaluation sensitivity of sequence calibration to participant assignment."""
from itertools import combinations, islice
from math import comb

import numpy as np

from .motion_calibration import _ids, _scores
from .sequence_motion import calibrate_sequence_ranks


def audit_reference_splits(reference, affected, people, *, n_calibration, alpha=.1,
                           sensitivity=.8, specificity=.9, max_splits=1_000_000):
    """Enumerate label-aware *diagnostic* splits, returning aggregate counts only.

    Supply one reference and one affected score in corresponding order per
    independent person. Every score must have been fixed outside this sample.
    The reported joint rate counts sensitivity and specificity only. Reused
    people make these splits dependent. They cannot count as replications.
    No winning cutoff or participant assignment is returned.
    """
    ids = _ids(people)
    n = len(ids)
    if len(set(ids)) != n:
        raise ValueError("One independent pair per person required")
    ref = _scores(reference, ids)
    case = _scores(affected, ids)
    if (not isinstance(n_calibration, int) or not 0 < n_calibration < n
            or not 0 < sensitivity <= 1 or not 0 < specificity <= 1):
        raise ValueError("Invalid partition or rate target")
    total = comb(n, n_calibration)
    if total > max_splits:
        raise ValueError("Too many combinations for an exhaustive audit")
    # The finite-sample rank depends on the calibration size and alpha alone.
    rank = calibrate_sequence_ranks(ref[:n_calibration], ids[:n_calibration],
                                    protocol="audit", alpha=alpha).rank
    n_test = n - n_calibration
    hist = np.zeros((n_test+1, n_test+1), dtype=np.int64)
    indices = combinations(range(n), n_calibration)
    while batch := list(islice(indices, 4096)):
        cal = np.asarray(batch)
        cutoff = np.partition(ref[cal], rank-1, axis=1)[:, rank-1, None]
        test = np.ones((len(batch), n), dtype=bool)
        test[np.arange(len(batch))[:, None], cal] = False
        correct_case = ((case > cutoff) & test).sum(axis=1)
        correct_ref = ((ref <= cutoff) & test).sum(axis=1)
        np.add.at(hist, (correct_case, correct_ref), 1)
    hits = np.arange(n_test+1)/n_test >= sensitivity
    clears = np.arange(n_test+1)/n_test >= specificity
    joint = int(hist[np.ix_(hits, clears)].sum())
    return dict(n_people=n, n_calibration=n_calibration, n_test=n_test, splits=total,
                marginal_alpha=alpha, sensitivity_target=sensitivity, specificity_target=specificity,
                meet_sensitivity=int(hist[hits].sum()), meet_specificity=int(hist[:, clears].sum()),
                meet_both=joint, joint_fraction=joint/total,
                detected_histogram=hist.sum(axis=1).tolist(), cleared_histogram=hist.sum(axis=0).tolist())
