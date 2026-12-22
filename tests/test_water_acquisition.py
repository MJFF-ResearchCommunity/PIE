"""Tests independent of cohort files and private model weights."""
import numpy as np
import pytest
from scipy.stats import rice

from pie.imaging.freewater_scanners import relaxation_fraction
from pie.imaging.robust_water import fit_acquisition_water, fit_robust_water
from pie.imaging.water_acquisition import acquisition_water, direction_split
from pie.imaging.water_design_qc import fraction_sensitivity
from pie.imaging.water_signal import (
    InsufficientBaseline, calibrate_baselines, magnitude_response, retime_fraction,
)


def schedule():
    b = np.tile(np.r_[0., np.tile([700., 1200., 2800.], 6)], 6)
    v = np.random.default_rng(412).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0
    return b, v


def example(drift=-.06):
    b, v = schedule()
    g = (1 + drift) ** ((np.arange(len(b)) - np.flatnonzero(b == 0).mean()) / (len(b) - 1))
    tissue = np.exp(-b * (np.array([.55, .8, 1.2]) @ (v**2)) * .001)
    y = 875 * g * (.7 * tissue + .3 * np.exp(-b*.003))
    refs = np.linspace(750., 1050., 1200)[:, None] * g[b == 0]
    return b, v, y, refs, g


def test_drift_recovers_native_volume_positions_and_noise_scale():
    b, _, _, refs, g = example()
    cal = calibrate_baselines(refs, b)
    np.testing.assert_allclose(cal.gain, g, atol=1e-12)
    assert cal.sigma < 1e-10 and cal.after_cv < 1e-12 < cal.before_cv
    noisy = refs + np.random.default_rng(22).normal(scale=16, size=refs.shape)
    noisy[0, 0], noisy[1, 1] = np.nan, 0.
    est = calibrate_baselines(noisy, b)
    assert est.n_reference == 1198 and est.sigma == pytest.approx(16, rel=.05)
    larger = calibrate_baselines(2 * noisy, b)
    assert larger.sigma == pytest.approx(2 * est.sigma)
    np.testing.assert_allclose(larger.gain, est.gain)


@pytest.mark.parametrize("schedule", [[0, 0, 0, 700, 700], [0, 0, 0, 0] + [1200]*6])
def test_missing_or_concentrated_references_rejected(schedule):
    with pytest.raises(InsufficientBaseline):
        calibrate_baselines(np.ones((1100, schedule.count(0))), schedule)


def test_inadequate_and_implausible_reference_sets():
    b, _, _, refs, _ = example(drift=-.65)
    with pytest.raises(InsufficientBaseline, match="drift"):
        calibrate_baselines(refs, b)
    with pytest.raises(InsufficientBaseline, match="Too few"):
        calibrate_baselines(refs[:999], b)
    with pytest.raises(ValueError, match="column"):
        calibrate_baselines(refs[:, :-1], b)


def test_expected_magnitude_and_chain_rule_against_independent_reference():
    x = np.array([0., .1, 1., 4., 10., 50.])
    sigma = 3.
    m, slope = magnitude_response(x, sigma)
    np.testing.assert_allclose(m, rice.mean(x / sigma, scale=sigma), rtol=1.e-10)
    assert slope[0] == 0
    pred = lambda a: rice.mean(a / sigma, scale=sigma)
    numeric = (pred(x[1:] + 1e-5) - pred(x[1:] - 1e-5)) / 2e-5
    np.testing.assert_allclose(slope[1:], numeric, atol=1e-8)
    np.testing.assert_array_equal(magnitude_response(x, 0.)[0], x)
    np.testing.assert_allclose(magnitude_response(x[1:], 1e-15)[0], x[1:])


def test_known_fraction_and_unit_parity_including_ignored_shell():
    b, v, y, _, g = example()
    observed = rice.mean(y/70, scale=70)
    observed[b > 2050] = np.nan
    estimate = fit_acquisition_water(observed[None], b, v, gain=g, sigma=70)
    assert estimate["physical"][0]
    assert estimate["f"][0] == pytest.approx(.30, abs=1e-7)
    assert estimate["s0"][0] == pytest.approx(875., abs=1e-5)
    base = fit_robust_water(y[None], b, v, loss="linear")
    unit = fit_acquisition_water(y[None], b, v, gain=np.ones_like(g), sigma=0.)
    np.testing.assert_allclose(unit["f"], base["f"], rtol=1e-12)


@pytest.mark.parametrize("sigma", [-1., np.nan, np.inf])
def test_invalid_noise_and_gain(sigma):
    b, v, y, _, g = example()
    with pytest.raises(ValueError):
        fit_acquisition_water(y[None], b, v, gain=g, sigma=sigma)
    with pytest.raises(ValueError):
        fit_acquisition_water(y[None], b, v, gain=g[:-1], sigma=0.)


def test_high_shell_is_disjoint_and_never_fitted():
    b, v, y, refs, _ = example()
    held, high = direction_split(b)
    assert held.sum() == 14 and high.sum() == 36 and not (held & high).any()
    assert not held[b == 0].any()
    for shell in (700, 1200):
        np.testing.assert_array_equal(np.flatnonzero(held[b == shell]), np.arange(4, 36, 5))

    def measure(x):
        return acquisition_water(np.tile(x, (6, 1)), b, v, [1]*3 + [2]*3, refs, te=.1, tr=8.)

    original = measure(y)
    altered = measure(y + 90*high)
    assert original["fits"] == altered["fits"]
    assert original["heldout"] == altered["heldout"]
    assert original["extrapolation"]["combined_rmse"] < 1e-7
    assert altered["extrapolation"]["combined_rmse"] > .09
    assert measure(y + 90*held)["heldout"]["combined_rmse"] > .09
    assert original["heldout"]["combined_rmse"] < 1e-7
    assert original["fits"]["combined"]["mean"] == pytest.approx(.30)


def test_unavailable_calibration_preserves_control_without_fallback():
    b, v, y, refs, _ = example()
    result = acquisition_water(np.tile(y, (6, 1)), b, v, [1]*3 + [2]*3, refs[:10], te=.1, tr=8.)
    assert result["issue"] and result["placed"] and not result["timing"]
    assert set(result["fits"]) == {"linear"} and result["heldout"] is None


def test_no_clipping_and_keeps_invalid_voxels():
    b, v, y, _, g = example()
    bad = 1000*g*(.75*np.exp(-b*([-.2, .8, 1.2] @ (v**2))*.001) + .25*np.exp(-.003*b))
    data = np.stack([bad, y, y])
    data[1, 1] = 0
    fit = fit_acquisition_water(data, b, v, gain=g, sigma=1.)
    assert fit["reason"].tolist() == ["tensor", "input", "physical"]
    assert np.isnan(fit["f"][:2]).all()


@pytest.mark.parametrize("f", [0., .1, .9, 1.])
def test_timing_inversion(f):
    a = relaxation_fraction(.1, 6., fraction=f)
    b = relaxation_fraction(.075, 4., fraction=f)
    assert retime_fraction(a, .1, 6., target=(.075, 4.)) == pytest.approx(b)
    with pytest.raises(ValueError):
        retime_fraction(a, 75, 4.)


def test_local_sensitivity_matches_inverse_information():
    b, v = schedule()
    d = np.array([[.6, .1, .06], [.1, .8, -.04], [.06, -.04, 1.2]])
    result = fraction_sensitivity(b, v, d*.001, .3, relative_sd=.05)
    truth = np.r_[1., .3, np.diag(d), d[np.triu_indices(3, 1)]]

    def signal(p):
        tissue = np.diag(p[2:5])
        tissue[np.triu_indices(3, 1)] = p[5:]
        tissue[np.tril_indices(3, -1)] = p[5:]
        return p[0] * ((1-p[1])*np.exp(-b*(v*(tissue@v)).sum(0)/1000) + p[1]*np.exp(-.003*b))

    jac = np.column_stack([(signal(truth + e) - signal(truth - e))/2e-6 for e in np.eye(8)*1e-6])
    expected = .05 * np.sqrt(np.linalg.inv(jac.T @ jac)[1, 1])
    assert result["local_sd"] == pytest.approx(expected, rel=1e-7)
    assert 0 < result["independent_norm_ratio"] < 1
    with pytest.raises(ValueError, match="identifiable"):
        fraction_sensitivity(b, np.tile([[1.], [0.], [0.]], (1, len(b))) * (b > 0),
                             d*.001, .3, relative_sd=.05)
