"""Derivative, physical boundary, leakage and paired evidence checks."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from pie.imaging import water_tensor as wt
from pie.imaging.robust_water import water_design
from pie.imaging.water_tensor_study import tensor_report, tensor_visit


def example():
    b = np.repeat([500., 1000., 1500.], [15, 15, 32])
    b = np.insert(b, np.linspace(0, len(b), 7, dtype=int), 0.)
    v = np.random.default_rng(93).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0.
    d = np.diag([.0014, .0006, .0003])
    y = 1200. * (.65 * np.exp(-b * np.sum(v * (d @ v), axis=0)) + .35 * np.exp(-b*.003))
    return np.tile(y, (6, 1)), b, v


def numerical(func, x):
    h = 1.e-6
    return np.column_stack([(func(x+h*e)-func(x-h*e))/(2*h) for e in np.eye(len(x))])


@pytest.mark.parametrize("x", [np.zeros(6), np.array([-.5, -.5, .3, 0, 0, 0]),
                                np.array([.5, -.1, -.3, .1, .3, -.2])])
def test_exponential_and_derivative_include_repeated_eigenvalues(x):
    d, jac = wt._tensor_map(x, derivative=True)
    a, b, c, xy, xz, yz = x
    expected = expm([[a, xy, xz], [xy, b, yz], [xz, yz, c]])
    np.testing.assert_allclose(d, expected[wt._I, wt._J], atol=1.e-13)
    np.testing.assert_allclose(jac, numerical(wt._tensor_map, x), atol=2.e-8)


def test_calibrated_full_derivative_includes_gain_shape_and_magnitude():
    _, b, v = example()
    _, _, design, water = water_design(b, v)
    x = np.array([.95, .42, .2, -.6, -.2, .09, -.11, -.29])
    args = (design, water, np.linspace(.9, 1.1, len(b)), .052, .104)
    jac = wt._evaluate(x, *args, derivative=True)
    approx = numerical(lambda p: wt._evaluate(p, *args, derivative=False), x)
    np.testing.assert_allclose(jac, approx, atol=2.e-8)


def test_log_shape_penalty_ignores_uniform_scale():
    z = np.array([.6, .4, -.2, .1, .2, -.1])
    w = z + [4, 4, 4, 0, 0, 0]
    np.testing.assert_allclose(wt._DEVIATOR @ z, wt._DEVIATOR @ w, atol=2.e-15)


def test_fraction_recovery_rotation_and_scale_invariance():
    y, b, v = example()
    gain = np.ones(len(b))
    exact = wt.fit_log_tensor_water(y[:1], b, v, gain=gain, sigma=0., shape_strength=2.)
    assert exact["f"][0] == pytest.approx(.35, abs=1.e-7)
    np.testing.assert_allclose(exact["tissue_elements"][0], [.0014, .0006, .0003, 0, 0, 0], atol=1.e-10)
    rot = Rotation.from_rotvec([-.21, .6, .3]).as_matrix()
    a = wt.fit_log_tensor_water(y[:1], b, v, gain=gain, sigma=25., shape_strength=.5)
    c = wt.fit_log_tensor_water(3*y[:1], b, rot @ v, gain=gain, sigma=75., shape_strength=.5)
    assert a["physical"][0] and c["physical"][0]
    np.testing.assert_allclose(a["f"], c["f"], atol=1.e-6)
    np.testing.assert_allclose(rot @ np.tensordot(a["tissue_elements"][0], wt._BASIS, axes=1) @ rot.T,
                               np.tensordot(c["tissue_elements"][0], wt._BASIS, axes=1), atol=2.e-9)
    sd = wt.local_fraction_sd(a, b, v, gain=gain, sigma=25.)
    assert sd[0] > 0
    np.testing.assert_allclose(sd, wt.local_fraction_sd(c, b, rot @ v, gain=gain, sigma=75.), atol=1.e-7)


@pytest.mark.parametrize("strength", [True, -1, .7, None, np.nan])
def test_no_unregistered_tuning(strength):
    y, b, v = example()
    with pytest.raises(ValueError):
        wt.fit_log_tensor_water(y, b, v, sigma=3., gain=np.ones(len(b)), shape_strength=strength)


@pytest.mark.parametrize("fault", ["singular", "jacobian", "solver", "boundary"])
def test_no_clipping_no_penalty_rank_and_no_substitution(monkeypatch, fault):
    y, b, v = example()

    def fake(fun, start, **kw):
        x = start.copy()
        if fault == "singular":
            x[2] = -8.
        active = np.zeros(8)
        if fault == "boundary":
            active[0] = 1
        jac = kw["jac"](x, *kw["args"])
        if fault == "jacobian":
            # Leave enough penalty rows for full combined rank.
            jac[:-6, 5] = 0.
            assert np.linalg.matrix_rank(jac) == 8
        return SimpleNamespace(success=fault != "solver", status=1, active_mask=active,
                               x=x, fun=fun(x, *kw["args"]), jac=jac)

    monkeypatch.setattr(wt, "least_squares", fake)
    out = wt.fit_log_tensor_water(y[:1], b, v, gain=np.ones(len(b)), sigma=15., shape_strength=.5)
    assert out["counts"] == {fault: 1}
    assert not out["physical"].any()
    for key in ["s0", "f", "tissue_elements"]:
        assert np.isnan(out[key]).all()


def test_invalid_signal_stays_in_place_and_sensitivity_flags_degeneracy():
    y, b, v = example()
    y[2, 3] = 0
    opts = dict(gain=np.ones(len(b)), sigma=10.)
    fit = wt.fit_log_tensor_water(y, b, v, shape_strength=.5, **opts)
    assert fit["counts"] == {"input": 1, "physical": 5}
    fit["tissue_elements"][0] = [.003, .003, .003, 0., 0., 0.]
    sd = wt.local_fraction_sd(fit, b, v, **opts)
    assert np.isinf(sd[0]) and np.isnan(sd[2]) and np.isfinite(sd[1])


def test_withheld_shell_changes_only_prediction_and_missing_visits_stay_missing():
    y, b, v = example()
    sides = np.repeat([1, 2], 3)
    refs = np.full((1000, 7), 1200.)
    kwargs = dict(withhold=1000., sensitivity=True, full_schedule=np.insert(b, 2, 250.))
    a = tensor_visit(y, b, v, sides, refs, **kwargs)
    y[:, b == 1000] += 120
    c = tensor_visit(y, b, v, sides, refs, **kwargs)
    assert a["arms"] == c["arms"]
    assert c["predictions"]["weaker"]["rmse"] == pytest.approx(10., abs=.001)
    y[0, 2] = np.nan
    y[0, b == 500] = -1.
    missing = tensor_visit(y, b, v, sides, refs, **kwargs)
    report = tensor_report([a, c, a, missing], repeats=1)
    assert report["weaker"]["complete"] == 1 and report["weaker"]["planned"] == 2
    assert not report["weaker"]["agreement"]["passed"]
    bad = deepcopy(missing)
    bad["arms"]["weaker"]["mean"] = .3
    with pytest.raises(ValueError, match="bilateral"):
        tensor_report([a, c, a, bad], repeats=1)
    with pytest.raises(ValueError, match="panel"):
        tensor_report([a, a, a], repeats=1)
    with pytest.raises(ValueError, match="withhold"):
        tensor_visit(y, b, v, sides, refs, withhold=800.)
