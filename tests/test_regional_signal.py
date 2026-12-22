"""Known-answer checks for regional measurement, separate from the study panel."""
import numpy as np
import pytest

from pie.imaging import regional_phantom as ph
from pie.imaging.nigral_reference import fixed_volume
from pie.imaging.regional_evidence import _interval, _paired_loss, analyze
from pie.imaging.regional_relaxometry import _extrapolate, _model, fit_regional_water
from pie.imaging.regional_signal import (
    UnresolvedRegion, backus_gilbert, fixed_region_weights, footprint_operator,
    fractional_weights, reconstruction_weights, tissue_weights, trilinear_rows,
)
from pie.imaging.robust_water import water_design


def test_recover_distinct_mixtures_and_noise():
    x = np.array([[.8, .2], [.2, .8]]*3)
    w = tissue_weights(x)
    np.testing.assert_allclose(w @ x, [1, 0], atol=1.e-13)
    assert w @ (x @ [40., 80.]) == pytest.approx(40.)
    assert (w < 0).any()


@pytest.mark.parametrize("x", [[[.5, .5]]*3, [[.501, .499], [.499, .501]], [[.7, .3]]])
def test_unidentifiable_mixture(x):
    with pytest.raises(UnresolvedRegion, match="condition"):
        tissue_weights(x)


def test_noise_guard_and_fractional_control():
    with pytest.raises(UnresolvedRegion, match="noise_gain"):
        tissue_weights([[.75, .25], [.25, .75]])
    np.testing.assert_allclose(fractional_weights([.1, .3]), [.25, .75])
    with pytest.raises(UnresolvedRegion):
        fractional_weights([0., 0.])


@pytest.mark.parametrize("bad", [[[np.nan, 0]], [[1., -.1]], [[.1, .2]]])
def test_bad_design(bad):
    with pytest.raises(ValueError):
        tissue_weights(bad)


def test_fixed_region_matches_bilateral_occupancy_ranking():
    grid = np.diag([2., 2., 2., 1.])
    mask = np.zeros((12, 6, 6), int)
    mask[1:4, 1:4, 1:4] = 101
    mask[8:11, 1:4, 1:4] = 102
    coords = np.argwhere(mask == 101)
    votes = np.arange(32, 59)
    votes[::3] = 50
    counts = np.tile(votes[:, None], (2, 2))
    baseline = fixed_volume(mask, counts, grid, volume_mm3=96.)
    w = fixed_region_weights(2.*coords, votes/64., grid)
    assert np.array_equal(coords[w > 0], np.argwhere(baseline == 101))
    assert np.count_nonzero(w) == 12
    with pytest.raises(UnresolvedRegion):
        fixed_region_weights(2.*coords, votes/64., grid, volume_mm3=500.)


def test_bg_simplex_and_stationarity():
    h = np.array([[1., 0, 0], [0, .6, .4], [.6, .4, 0], [0, 0, 1.]])
    targets = [[.9, .1, 0], [.8, .2, 0]]
    w = backus_gilbert(h, targets)
    assert w.sum() == pytest.approx(1.) and w.min() >= 0.
    grad = h @ (h.T @ w-np.mean(targets, axis=0))+.012*w
    assert np.ptp(grad[w > 1.e-8]) < 1.e-8
    assert grad.min() >= grad[w > 1.e-8].mean()-1.e-8
    np.testing.assert_allclose(w, backus_gilbert(h, np.mean(targets, axis=0)))


def test_ridge_functional_matches_full_reconstruction():
    h = np.array([[.8, .2, 0], [0, .8, .2], [.4, .2, .4], [.5, 0, .5]])
    y, t = np.array([.1, .5, .6, .2]), np.array([.2, .7, .1])
    design = np.column_stack([h, np.ones(4)])
    solution = np.linalg.solve(design.T @ design+np.diag([.012]*3+[0.]), design.T @ y)
    w = reconstruction_weights(h, t)
    assert w @ y == pytest.approx(np.r_[t, 1.] @ solution, abs=1.e-11)
    assert w.sum() == pytest.approx(1.)


def test_actual_tilt_versus_digital_rotation():
    from simulate_regional_signal import digital_control

    p = np.zeros(3)
    xyz, grid = ph.geometry(p, 0, thick=True)
    other, rotated = ph.geometry(p, 0, view="tilt_x", thick=True)
    assert not np.allclose(grid[:3, 2], rotated[:3, 2])
    h = ph.estimated_operator(xyz, grid)
    q = ph.estimated_operator(other, rotated)
    assert np.linalg.norm((h-q).data) > 0
    k = np.full(len(xyz), 1./len(xyz))
    y = np.random.default_rng(11).normal(size=(3, len(xyz), 4))
    result = digital_control(xyz, grid, other, k, y, h)
    assert result["independent_added"] == 0 and result["maximum_error"] < 1.e-12


def test_interpolation_preserves_constant_and_linear_fields():
    shape = (12, 13, 14)
    c = np.array([[4.75, 5., 7.25], [3.25, 3.25, 3.25]])
    h = footprint_operator(c, np.eye(3)*2, shape, np.eye(4))
    np.testing.assert_allclose(h @ np.indices(shape).reshape(3, -1).T, c, atol=1.e-12)
    np.testing.assert_allclose(h.sum(1), 1., atol=1.e-12)
    assert h.data.min() >= 0
    with pytest.raises(ValueError):
        trilinear_rows([[12, 0, 0]], shape)
    with pytest.raises(ValueError, match="halo"):
        footprint_operator(np.full((1, 3), 1.), np.eye(3), shape, np.eye(4))


def test_separate_geometry_and_matched_neighborhood_changes():
    scene = ph.anatomy(910)
    estimate = ph.estimated_geometry(scene, 910, 1)
    assert not hasattr(estimate, "fraction")
    source = ph.curves(scene, 1, 90.)
    assert np.array_equal(source[0, :2], source[2, :2])
    assert np.array_equal(source[0, 2:], source[1, 2:])
    assert not np.array_equal(source[0, :2], source[1, :2])
    assert np.array_equal(source[0, :, :6], source[1, :, :6])
    assert np.linalg.norm(scene.center-estimate.center) == pytest.approx(.5)


def test_known_echo_fractions_and_times():
    scene = ph.anatomy(911)
    b, v = ph.encoding()
    te = [65., 115.]
    y = np.array([ph.curves(scene, 0, t)[0, 0] for t in te])
    fit, state = fit_regional_water(y, b, v, te, noise_sd=.01)
    assert state == "ok"
    assert fit.f90 == pytest.approx(scene.fraction, abs=1.e-6)
    assert fit.f0 == pytest.approx(ph.fraction_at_zero(scene), abs=1.e-6)
    assert fit.t2_water == pytest.approx(scene.water_ms, rel=1.e-4)
    assert fit.t2_tissue == pytest.approx(scene.tissue_ms, rel=1.e-5)
    assert 0 < fit.sd0 < 1 and 0 < fit.sd90 < 1
    y[0, 0] = -1.
    assert fit_regional_water(y, b, v, te, noise_sd=0) == (None, "input")
    with pytest.raises(ValueError):
        fit_regional_water(y, b, v, [65., 65.], noise_sd=.1)


def test_known_single_echo_and_noise_scaling():
    b, v = ph.encoding()
    scene = ph.anatomy(912)
    y = ph.curves(scene, 0, 90.)[0, 0]
    fit, _ = fit_regional_water(y[None, :], b, v, [90.], noise_sd=.02)
    two, _ = fit_regional_water(np.stack([y, y]), b, v, [90., 90.], noise_sd=.02)
    assert fit.f90 == pytest.approx(scene.fraction, abs=1.e-6)
    assert two.sd90*np.sqrt(2) == pytest.approx(fit.sd90, rel=1.e-5)
    assert two.t2_tissue == 75. and two.t2_water == 700.


def test_analytic_echo_derivatives():
    _, _, d, water = water_design(*ph.encoding())
    p = np.array([1., .25, .8, 1., .6, .15, .13, .06, 1.2, .2])
    delay = np.linspace(-.25, .25, len(water))
    _, jac = _model(p, d, water, delay)
    _, g = _extrapolate(p)
    for k, h in enumerate(np.eye(10)*1.e-6):
        a, b = [_model(p+step, d, water, delay)[0] for step in (h, -h)]
        np.testing.assert_allclose((a-b)/2.e-6, jac[:, k], atol=1.e-8)
        assert (_extrapolate(p+h)[0]-_extrapolate(p-h)[0])/2.e-6 == pytest.approx(g[k], abs=1.e-8)


def test_pairing_and_failures():
    np.testing.assert_equal(_paired_loss(np.array([[.5, np.nan], [1., 2.]])), [50.25, 1.5])
    assert _interval(np.ones(48))["ci9875"] == [1., 1.]
    with pytest.raises(ValueError):
        analyze([], "echo")


def test_observation_modes_use_common_random_numbers():
    scene = ph.anatomy(990)
    signal = ph.curves(scene, 1, 90.)
    mix = np.eye(7)[:2]
    args = (signal, mix, .035)
    def sample(mode):
        return ph.observe(*args, ph.stream(990, 7), readout=mode)

    expected, noise = ph.stream(990, 7).normal(0., .035, (2, 2, signal.shape[-1]))
    np.testing.assert_allclose(sample("noise_free"), signal[:, :2])
    np.testing.assert_allclose(sample("real"), signal[:, :2]+expected)
    np.testing.assert_allclose(sample("magnitude"), np.hypot(sample("real"), noise))
    with pytest.raises(ValueError):
        sample("unknown")


def test_identical_interpolated_data_is_not_an_independent_observation():
    x = np.array([[.55, .45], [.45, .55]])
    rows = np.array([[.5, .5], [.3, .7]])
    z = np.vstack((x, rows @ x))
    assert np.linalg.matrix_rank(z) == np.linalg.matrix_rank(x)
    with pytest.raises(UnresolvedRegion):
        tissue_weights(z)


def test_failing_interventions_cannot_disappear_from_summary():
    from pie.imaging.regional_evidence import _metrics

    def row(i):
        base = dict(reason="ok", f90=.2, f0=.1, signal=.3, sd90=.01, sd0=.02)
        one = dict(base, f90=.25) if i >= 6 else dict(reason="tensor")
        return dict(truth90=.2, truth0=.1, methods={"estimate": dict(states=[base, one, base])})

    summary, losses, _ = _metrics([row(i) for i in range(96)], "estimate")
    assert summary["complete"] == 45
    assert summary["f90"]["covered"] == 96
    assert summary["status"]["tensor"] == 6
    assert np.all(losses["f90"] == 0.)


def test_reordered_diagnostic_pairs_are_refused():
    from diagnose_regional_signal import summarize, validate_same

    with pytest.raises(ValueError):
        summarize([dict(case=0, position=1)]*96)
    with pytest.raises(AssertionError):
        validate_same(dict(reason="ok", f90=.2), dict(reason="ok", f90=.3))
