import numpy as np
import pytest

from pie.imaging import diffusion_repeats as dr
from pie.imaging.repeat_agreement import paired_errors


def test_coverage_is_local_and_cannot_be_hidden_by_larger_side():
    sides = np.repeat([1, 2], [10, 5])
    f = np.where(sides == 1, .2, .6)
    f[-1] = -1
    ok = np.ones(15, bool)
    assert dr.bilateral_fraction(f, ok, sides)["mean"] == pytest.approx(.4)
    ok[-2] = False
    out = dr.bilateral_fraction(f, ok, sides)
    assert out["mean"] is None and out["valid"] == [10, 3]
    assert dr.bilateral_fraction(f, ok, np.ones(15))["median"] is None


def test_true_baseline_is_distinct():
    b = np.array([0., 20., 700., 1200.])
    v = np.zeros((3, 4))
    v[0, 1:] = 1
    dr.check_gradients((4, 4, 4, 4), b, v)
    with pytest.raises(ValueError):
        dr.check_gradients((4, 4, 4, 3), b[1:], v[:, 1:])
    with pytest.raises(ValueError):
        dr.check_gradients((4, 4, 4, 4), b, v / 2)


def test_signal_pooling_never_fills_invalid_hemisphere(monkeypatch):
    y = np.ones((10, 4))
    y[0] = 11
    y[:, -1] = 0  # unretained shell
    g = np.zeros((3, 4))
    g[0, 1:] = 1
    b = [0, 700, 1200, 2800]
    h = np.repeat([1, 2], 5)

    def fit(a, b, v):
        np.testing.assert_allclose(a[:, 0], [3, 1, 1, 1])
        return dict(physical=np.array([True, False, True, True]), f=np.array([.1, .2, .3, .5]))

    monkeypatch.setattr(dr, "fit_multishell_checked", fit)
    out = dr.pooled_fractions(y, b, g, h)
    assert out["signal_mean"] is None and out["signal_median"] == pytest.approx(.4)
    y[2:4, 2] = 0
    assert dr.pooled_fractions(y, b, g, h)["signal_median"] is None


def test_agreement_requires_paired_support():
    x = [1, 2, 3, np.nan]
    y = [2, 3, 4, 8]
    report = paired_errors(x, y, variant_first=x, variant_second=x)
    assert not report["complete"] and report["pairs"] == 3
    assert report["original"]["limits"] == [1., 1.]
    assert report["absolute_change"]["ci95"] == [-1., -1.]
    with pytest.raises(ValueError):
        paired_errors(x, y, variant_first=y, variant_second=y)
    with pytest.raises(ValueError):
        paired_errors([], [], variant_first=[], variant_second=[])
