"""Independent checks of raster projection, shell balance and person-level claims."""

from nibabel.affines import apply_affine
import numpy as np
import pytest

from pie.imaging import anatomical_phantom as sim, regional_phantom as ph
from pie.imaging.anatomical_evidence import estimate, repeat_summary, simulation_summary
from pie.imaging.individual_nigra import CROP, PATCH, SHAPE
from pie.imaging.nigral_joint import (
    ARMS, RegionalComparison, balanced_joint, failure, measure_visit, unavailable,
)
from pie.imaging.nigral_sampling import ORIGIN
from pie.imaging.posterior_map import posterior_map
from pie.imaging.regional_joint import joint_signal
from pie.imaging.regional_relaxometry import fit_native_water, fit_regional_water
from pie.imaging.regional_signal import UnresolvedRegion
from prepare_joint_repeats import validate_visits


def example():
    patch = np.zeros(PATCH, dtype=np.uint8)
    patch[48:59, 16:30, 6:10] = 12
    patch[19:30, 16:30, 6:10] = 11
    grid = np.diag([-2/3, 2/3, 2., 1.])
    grid[:3, 3] = [98., -137., -50.]
    return patch, grid


def test_raster_split_physical_direction_and_inverse_registration():
    patch, grid = example()
    tx = np.array([[0., -1., 0., .6], [1., 0., 0., 1.], [0., 0., 1., -2.], [0., 0., 0., 1.]])
    region = posterior_map(patch, grid, 0, tx)
    expected = apply_affine(np.linalg.inv(tx) @ grid, ORIGIN+[53, 19, 7.5])
    np.testing.assert_allclose(region.center, expected, atol=1.e-12)
    loc = np.array([[53, 22, 7], [53, 23, 7], [22, 20, 7], [91, 30, 6]])+ORIGIN
    p = apply_affine(np.linalg.inv(tx) @ grid, loc)
    np.testing.assert_array_equal(region(p, np.zeros(4)), [0, 1, 2, 2])
    moved = (p-expected)*1.08+expected+[2., 0., -1.]
    np.testing.assert_array_equal(region(moved, [2., 0., -1., .08]), [0, 1, 2, 2])
    with pytest.raises(ValueError):
        region(p, [0., 0., 0., -1.])


def test_unsafe_geometry_stops_instead_of_relabelling():
    patch, grid = example()
    with pytest.raises(ValueError, match="hemisphere"):
        posterior_map(patch[::-1], grid, 0, np.eye(4))
    with pytest.raises(ValueError, match="rigid"):
        posterior_map(patch, grid, 0, np.diag([-1., 1., 1., 1.]))
    with pytest.raises(UnresolvedRegion, match="field_of_view"):
        posterior_map(patch, grid, 1, np.eye(4)).voxels(np.eye(4), (3, 3, 3))
    patch[0, 0, 0] = 11
    with pytest.raises(UnresolvedRegion, match="truncated"):
        posterior_map(patch, grid, 1, np.eye(4))


def test_native_echo_scales_and_preserves_physical_model():
    b, v = ph.encoding()
    scene = ph.anatomy(34)
    y = ph.curves(scene, 0, 90.)[0, 0]
    fit, reason = fit_native_water(300*y, b, v, echo_ms=83., noise_sd=6.)
    assert reason == "ok" and fit.echo_ms == 83. and not hasattr(fit, "f0")
    assert fit.fraction == pytest.approx(scene.fraction, abs=1.e-6)
    np.testing.assert_allclose(fit.predicted, y*300, rtol=1.e-6)
    old, _ = fit_regional_water(y[None], b, v, [90.], noise_sd=.02)
    new, _ = fit_native_water(y, b, v, echo_ms=90., noise_sd=.02)
    assert (old.f90, old.sd90) == (new.fraction, new.sd)
    with pytest.raises(ValueError):
        fit_regional_water(y[None], b, v, [83.], noise_sd=.02)
    for bad in (0., 600., np.nan, [83.]):
        with pytest.raises(ValueError):
            fit_native_water(y, b, v, echo_ms=bad, noise_sd=.02)
    assert fit_native_water(-y, b, v, echo_ms=83., noise_sd=.02) == (None, "input")


def test_shell_folds_restore_acquisition_order_and_preserve_holdout():
    b, v = ph.encoding()
    patch, grid = example()
    prior = posterior_map(patch, grid, 0, np.eye(4))
    g = sim.acquisition(3, 0, grid)[0]
    idx = prior.voxels(g, sim.VOLUME)
    design, _, _ = prior.design(idx, g)
    rng = np.random.default_rng(8)
    permutation = rng.permutation(len(b))
    y = design.base @ rng.uniform(.2, 1., (3, len(b)))+rng.normal(0, .01, (len(idx), len(b)))
    b, y = b[permutation], y[:, permutation]
    order = np.concatenate([np.flatnonzero(b == value) for value in (0, 500, 1500)])
    direct = joint_signal(design, y[:, order], noise_sd=.035)
    result = balanced_joint(design, y, b, noise_sd=.035)
    np.testing.assert_allclose(result.signal[order], direct.signal)
    y[:, order[::2]] *= 3.
    changed = balanced_joint(design, y, b, noise_sd=.035)
    np.testing.assert_array_equal(changed.adjustments[0], result.adjustments[0])
    np.testing.assert_allclose(changed.signal[order[::2]], 3.*direct.signal[::2])


def test_known_tissue_signals_and_unsupported_inputs():
    patch, grid = example()
    prior = posterior_map(patch, grid, 1, np.eye(4))
    g = sim.acquisition(3, 0, grid)[0]
    indices = prior.voxels(g, sim.VOLUME)
    b, v = ph.encoding()
    model = RegionalComparison(prior, indices, g, b, v, 90.)
    scene = ph.anatomy(900)
    y = model.prior.base @ ph.curves(scene, 0, 90.)[0, [0, 2, 4]]
    estimates = model.measure(y, noise_sd=.02)
    for arm in ("joint", "separate"):
        assert estimates[arm]["fraction"] == pytest.approx(scene.fraction, abs=1.e-6)
    assert estimates["joint"]["offset"] == pytest.approx(np.zeros(3), abs=1.e-7)
    with pytest.raises(ValueError):
        RegionalComparison(prior, indices, g, b[4:], v[:, 4:], 90.)
    y[0, 0] = np.nan
    assert model.measure(y, noise_sd=.02) == unavailable("signal")
    assert measure_visit({"covered": False}) == [unavailable("coverage")]*2


def test_asymmetric_raster_forward_model_and_independent_acquisition():
    patch, grid = example()
    labels = np.zeros(SHAPE, dtype=np.uint8)
    labels[CROP] = patch
    a = sim.acquisition(12, 0, grid)
    b = sim.acquisition(12, 1, grid)
    for x, y in zip(a[:3], b[:3], strict=True):
        assert not np.array_equal(x, y)
    center, cut = sim.manual_region(labels, grid, 0)
    np.testing.assert_allclose(center, posterior_map(patch, grid, 0, np.eye(4)).center)
    pos = np.array([center, center+[0., 5., 0.]])
    mix = sim.render(labels, grid, 0, center, cut, pos, a[0], a[2], a[3])
    np.testing.assert_allclose(mix.sum(1), 1.)
    assert mix[0, :2].sum() > .95 and mix[1, :2].sum() < .05
    trial = sim.simulate_side(12, 0, 0, labels, grid, dict(qsm=patch, t1=patch))
    assert trial["results"]["t1"] == trial["results"]["qsm"]
    assert np.linalg.norm(trial["results"]["qsm"]["start"]-center) == pytest.approx(.7)
    np.testing.assert_allclose(trial["results"]["manual"]["start"], center)


def observation(value):
    return {k: dict(fraction=value, reason="ok", boundary=False, limits=0, offset=[0., 0., 0.])
            for k in ARMS}


def test_person_bootstrap_failure_and_opposite_side_changes():
    rows = [[observation(x), observation(x)] for x in (.2, .2, .3, .3)]
    rows[1] = [observation(.24), observation(.16)]
    report = repeat_summary(rows, 2)
    result = report["methods"]["joint"]
    assert result["passed"] and result["icc"] == pytest.approx(1.)
    assert result["side_average"]["median"] == pytest.approx(2.)
    assert not report["improved"]
    rows[1][0]["joint"] = failure("missing")
    report = repeat_summary(rows, 2)
    result = report["methods"]["joint"]
    assert not result["passed"] and result["absolute"]["n"] == 1
    assert report["reductions"]["fixed"]["n"] == 1
    assert result["qc"]["rejected"] == {"missing": 1}
    with pytest.raises(ValueError):
        repeat_summary(rows, 3)
    assert estimate([None, 2., 2.]) == dict(n=2, median=2., low=2., high=2.)
    with pytest.raises(ValueError):
        simulation_summary([])


def test_no_reuse_of_inputs_or_coordinates():
    rows = [dict(source=i, t1=i//2, digest=i, mapping=np.eye(4)+i) for i in range(14)]
    validate_visits(rows, "later")
    for key in ("source", "mapping", "digest", "t1"):
        bad = [dict(row) for row in rows]
        bad[2][key] = rows[0][key]
        with pytest.raises(ValueError):
            validate_visits(bad, "later")


def test_counterfactuals_vary_only_designated_curves():
    scene = ph.anatomy(51)
    for key in sim.CONDITIONS:
        actual = sim.tissue_responses(scene, key)
        base = ph.curves(scene, int(key in ("original", "no_tract")), 90.)
        np.testing.assert_array_equal(actual[:, :4], base[:, :4])
        start = 2 if key in ("no_tract", "neither") else 4
        np.testing.assert_array_equal(actual[:, 4:6], base[:, start:start+2])
    with pytest.raises(ValueError):
        sim.tissue_responses(scene, "unknown")


def test_real_visit_order_guard_and_diagnostic():
    from pie.imaging.nigral_joint import adjustment_diagnostics

    patch, grid = example()
    g = sim.acquisition(12, 0, grid)[0]
    b, v = ph.encoding()
    sample = dict(covered=True, patch=patch, source_grid=grid, to_source=np.eye(4),
                  grid=g, b=b, v=v, echo=82., shape=sim.VOLUME)
    for side in (0, 1):
        region = posterior_map(patch, grid, side, np.eye(4))
        idx = region.voxels(g, sim.VOLUME)
        design = region.design(idx, g)[0]
        sample[f"indices{side}"] = idx
        sample[f"signal{side}"] = design.base @ ph.curves(ph.anatomy(side), 0, 90.)[0, [0, 2, 4]]
    rows = measure_visit(sample)
    audit = adjustment_diagnostics(sample, rows)
    assert len(audit) == 2
    for side in audit:
        assert side["either"] == side["zero"] == side["one"] == 0
        assert side["separation"] < 1.e-10
    with pytest.raises(ValueError, match="Changed joint"):
        adjustment_diagnostics(sample, rows[::-1])
    sample["indices0"] = sample["indices0"][::-1]
    with pytest.raises(ValueError, match="coordinates"):
        measure_visit(sample)
