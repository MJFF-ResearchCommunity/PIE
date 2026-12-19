"""Check that retrospective score limits do not separate tied observations."""
import numpy as np
import pytest
from pie.imaging.threshold_audit import empirical_review_limits


def test_whole_ties_and_extreme_rules():
    r = empirical_review_limits([1, 1], [1, 1])
    assert not r["jointly_attainable"] and r["most_detected_at_specificity"] == 0
    assert r["most_cleared_at_sensitivity"] == 0
    assert empirical_review_limits([1], [2], sensitivity=1, specificity=1)["jointly_attainable"]
    for bad in ([np.inf], [], [np.nan], [[0]]):
        with pytest.raises(ValueError):
            empirical_review_limits([1], bad)


def test_matches_direct_enumeration():
    rng = np.random.default_rng(10)
    for _ in range(40):
        a = rng.integers(0, 10, size=12)
        b = rng.integers(0, 10, size=21)
        d = empirical_review_limits(a, b)
        points = [(int(sum(a <= t)), int(sum(b > t))) for t in range(-1, 10)]
        assert d["most_detected_at_specificity"] == max(y for x, y in points if x >= 11)
        assert d["most_cleared_at_sensitivity"] == max(x for x, y in points if y >= 17)
        assert d["jointly_attainable"] == any(x >= 11 and y >= 17 for x, y in points)
