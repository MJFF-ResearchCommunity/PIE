"""Post hoc diagnostics on synthetic patient pairs."""
from itertools import combinations
from math import comb

import numpy as np
import pytest

from pie.imaging.calibration_audit import audit_reference_splits
from pie.imaging.sequence_motion import calibrate_sequence_ranks


def test_exhaustive_splits_match_individual_reference_fits_and_retain_ties():
    ids = np.arange(9)
    ref = ids // 2
    case = ref + 1
    d = audit_reference_splits(ref, case, ids, n_calibration=5, alpha=1/3)
    outcomes = []
    for selected in combinations(ids, 5):
        cal = list(selected)
        test = np.setdiff1d(ids, cal)
        model = calibrate_sequence_ranks(ref[cal], cal, protocol="check", alpha=1/3)
        hits = model.apply(case[test], test, protocol="check")
        clear = ~model.apply(ref[test], test, protocol="check")
        outcomes.append((hits.sum(), clear.sum()))
    a, b = np.array(outcomes).T
    assert d["splits"] == comb(9, 5) == len(outcomes)
    assert d["detected_histogram"] == np.bincount(a, minlength=5).tolist()
    assert d["cleared_histogram"] == np.bincount(b, minlength=5).tolist()
    assert d["meet_both"] == int(((a/4 >= .8) & (b/4 >= .9)).sum())
    assert "cutoff" not in d


def test_audit_rejects_dependent_pairs_and_impossible_partitions():
    for ids, n in (([0]*12, 9), (range(12), 12), (range(12), 8), (range(40), 20)):
        with pytest.raises(ValueError):
            audit_reference_splits(range(len(ids)), range(len(ids)), ids, n_calibration=n)
