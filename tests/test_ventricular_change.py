import numpy as np
import pytest

from pie.imaging.ventricular_change import symmetric_reference, variability_contrast, ventricular_signal


def test_exact_reversal_and_expansion():
    r = np.linalg.norm(np.indices((41, 41, 41)) - 20, axis=0)
    core, grown = r <= 9, r <= 10
    scans = [1. - m * .8 for m in (core, grown)]
    a, b = [ventricular_signal(y, core, [1] * 3) for y in scans]
    assert b > a
    assert b - a == pytest.approx((grown.sum() - core.sum()) / 1000, rel=.10)
    assert ventricular_signal(scans[0] * 11 + 5, core, [1] * 3) == pytest.approx(a)
    series = scans + [scans[0] * 1.125, scans[1] / 1234]
    np.testing.assert_array_equal(symmetric_reference(series), symmetric_reference(series[::-1]))


def test_incomplete_support():
    with pytest.raises(ValueError):
        ventricular_signal(np.ones((10,) * 3), np.ones((10,) * 3, bool), [1] * 3)
    with pytest.raises(ValueError):
        symmetric_reference([np.zeros((2,) * 3)])
    with pytest.raises(ValueError):
        variability_contrast([[1, 2], [2, 3]], [[1, 2], [np.nan, 1]])


def test_paired_variability():
    a = np.arange(1, 9).reshape(4, 2)
    b = np.ones_like(a)
    improvement = variability_contrast(a, b)
    assert improvement["reduced"] and improvement["shared"] == 0
    assert variability_contrast(a[:, ::-1], b) == improvement
    assert not variability_contrast(a, a)["reduced"]
