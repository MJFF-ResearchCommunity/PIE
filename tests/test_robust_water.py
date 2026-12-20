"""Numerical and denominator safeguards for multi-shell free-water studies."""
import numpy as np
import pytest

from pie.imaging.robust_water import _jacobian, _prediction, fit_robust_water, water_design
from pie.imaging.water_agreement import water_agreement


def acquisition():
    b = np.r_[[0., 5., 5., 0.], np.repeat([750., 2000.], 40), 3000.]
    g = np.random.default_rng(7).normal(size=(3, len(b)))
    g /= np.linalg.norm(g, axis=0)
    g[:, b == 0] = 0
    return b, g


def model(b, g, fraction, diagonal=.65):
    t = np.array([[diagonal, .06, .05], [.06, 1., -.07], [.05, -.07, 1.27]])
    tissue = np.exp(-b * np.einsum("ij,ji->i", g.T @ t, g) / 1000)
    return 730 * ((1 - fraction) * tissue + fraction * np.exp(-.003 * b))


@pytest.mark.parametrize("loss", ["soft_l1", "linear"])
def test_joint_amplitude_and_fraction_preserve_low_b(loss):
    b, g = acquisition()
    saved = g.copy()
    y = model(b, g, .34)
    y[-1] = np.nan  # unused high shell
    fit = fit_robust_water(np.stack([y, y * 3]), b, g, loss=loss)
    assert fit["counts"] == {"physical": 2}
    np.testing.assert_allclose(fit["s0"], [730, 2190], rtol=1e-6)
    np.testing.assert_allclose(fit["f"], .34, atol=1e-6)
    np.testing.assert_array_equal(g, saved)
    keep, base, design, water = water_design(b, g)
    assert not keep[-1] and base.sum() == 4
    assert water[1] == pytest.approx(np.exp(-.015)) and design[1].any()


def test_analytic_jacobian_matches_finite_differences():
    _, _, design, water = water_design(*acquisition())
    p = np.array([1.05, .31, .5, .68, 1.1, -.02, .01, .03])
    def f(x):
        return _prediction(x, design, water)
    numeric = np.column_stack([(f(p + d) - f(p - d)) / 2e-6 for d in 1e-6 * np.eye(8)])
    np.testing.assert_allclose(_jacobian(p, design, water), numeric, atol=2e-9)


def test_negative_eigenvalue_and_invalid_voxels_are_retained_as_failures():
    b, g = acquisition()
    y = model(b, g, .2)
    signal = np.stack([model(b, g, .2, diagonal=-.08), y, y, y])
    signal[1, 6] = 0
    signal[2, 3] = np.nan
    result = fit_robust_water(signal, b, g)
    assert result["reason"].tolist() == ["tensor", "input", "input", "physical"]
    assert result["raw_min_eigenvalue"][0] < 0
    assert np.isnan(result["f"][:3]).all()
    assert result["physical"].tolist() == [False] * 3 + [True]


def test_robust_loss_limits_sensitivity_to_dropout():
    b, g = acquisition()
    y = model(b, g, .25)[None, :]
    y[0, 5:10] *= .25
    def error(loss):
        return abs(fit_robust_water(y, b, g, loss=loss)["f"][0] - .25)
    assert error("soft_l1") < error("linear")


def test_bad_sampling_rejected_before_fitting():
    b, g = acquisition()
    with pytest.raises(ValueError, match="two separate"):
        water_design(b[:44], g[:, :44])
    with pytest.raises(ValueError, match="twelve"):
        water_design(b[:50], g[:, :50])
    with pytest.raises(ValueError, match="baseline"):
        water_design(b[2:], g[:, 2:])
    with pytest.raises(ValueError, match="weighting"):
        water_design(np.where(b == 5, 15, b), g)
    g[:, 4:44] = g[:, 4:5]
    with pytest.raises(ValueError, match="rank"):
        water_design(b, g)
    g[:, 1] = 0
    with pytest.raises(ValueError, match="unit"):
        water_design(b, g)


def test_paired_errors_use_equal_person_weight_and_strict_coverage():
    values = np.zeros((4, 2, 2))
    values[:, :, 1] = [[0, .04], [.01, .01], [.02, .02], [.03, .01]]
    data = dict(dipy=values * 2, robust=values, linear=values.copy())
    result = water_agreement(data)
    assert result["robust"]["median"] == pytest.approx(2.)
    assert result["robust"]["ci"] == pytest.approx([1., 2.])
    assert result["robust"]["passed"] and result["comparison"]["superior"]
    assert not result["dipy"]["passed"]
    assert result == water_agreement(data)
    values[0, 0, 0] = np.nan
    result = water_agreement(data)
    assert result["robust"]["pairs"] == 7 and result["robust"]["complete"] == 3
    assert result["comparison"]["common"] == 3 and not result["comparison"]["superior"]
    assert not result["robust"]["passed"] and result["linear"]["passed"]
    values[1:, :, :] = np.nan
    result = water_agreement(data)
    assert result["robust"]["ci"] is None and result["comparison"]["median"] is None
    values[0, 0, 0] = 1.1
    with pytest.raises(ValueError, match="fraction"):
        water_agreement(data)


def test_identical_methods_cannot_pass_superiority():
    data = dict.fromkeys(("dipy", "robust", "linear"), np.full((5, 1, 2), .42))
    summary = water_agreement(data)
    assert summary["comparison"]["ci"] == [0., 0.]
    assert not summary["comparison"]["superior"]


def test_coverage_audit_separates_side_failures_and_checks_totals():
    from pie.imaging.water_agreement import coverage_audit

    ok = dict(total=[10, 10], valid=[8, 8], counts=dict(physical=16, input=4), value=.27)
    one = dict(total=[10, 10], valid=[7, 10], counts=dict(physical=17, tensor=3), value=None)
    both = dict(total=[10, 10], valid=[6, 7], counts=dict(physical=13, tensor=6, input=1), value=None)
    assert coverage_audit(iter([ok, one, both])) == dict(
        placed=3, usable=1, one_side_failed=1, both_sides_failed=1,
        rejected_in_failed_scans=dict(tensor=9, input=1))
    for bad in (dict(one, value=.3), dict(one, valid=[10, 7, 0]),
                dict(one, counts=dict(physical=18, tensor=2)), dict(ok, value=None)):
        with pytest.raises(ValueError):
            coverage_audit([bad])
