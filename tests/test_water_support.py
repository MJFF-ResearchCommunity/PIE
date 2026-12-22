"""Regression checks for calibrated, DIPY and independent-support comparisons."""
from pathlib import Path

import numpy as np
import pytest

from pie.imaging.water_pairs import associations, compare_measurements, scanner_quality
from pie.imaging.water_support import METHODS, _record, fit_common, score_visit


def sample():
    b = np.repeat([500., 1000., 1500.], [15, 15, 22])
    b = np.insert(b, np.linspace(0, len(b), 7, dtype=int), 0.)
    v = np.random.default_rng(777).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0.
    tissue = np.diag([.0014, .0006, .0003])
    y = 950.*(.65*np.exp(-b*np.sum(v*(tissue @ v), axis=0))+.35*np.exp(-b*.003))
    return np.tile(y, (6, 1)), b, v


def test_common_inputs_and_uninstrumented_dipy_agree_on_exact_signal():
    from dipy.core.gradients import gradient_table
    from dipy.reconst.fwdti import FreeWaterTensorModel

    y, b, v = sample()
    fits = fit_common(y, b, v, gain=np.ones(len(b)), sigma=0.)
    assert set(fits) == set(METHODS)
    for fit in fits.values():
        assert fit["valid"].all()
        np.testing.assert_allclose(fit["f"], .35, atol=1.e-5)
    raw = FreeWaterTensorModel(gradient_table(b, bvecs=v.T)).fit(y[0])
    assert fits["dipy"]["f"][0] == pytest.approx(float(raw.f), abs=1.e-10)


def test_returned_is_distinct_from_status_and_strict_physical_acceptance():
    result = _record(dict(f=np.array([.3, .1, .2, np.nan]), physical=np.array([True, False, True, False]),
                          raw_min_eigenvalue=np.array([1.e-6, -.01, 2.e-6, np.nan])), external=True)
    assert result["returned"].sum() == 3 and result["status_ok"].sum() == 2
    assert result["valid"].tolist() == [False, False, True, False]
    assert np.isnan(result["f"][[0, 1, 3]]).all()


def test_calibration_failure_keeps_benchmarks_and_withholding_excludes_middle_shell():
    y, b, v = sample()
    s = np.repeat([1, 2], 3)
    no_cal, values = score_visit(y, b, v, s, np.ones((999, 7)), b)
    assert set(no_cal["arms"]["full"]) == {"dipy", "cholesky", "linear"}
    assert no_cal["issue"] and not values
    args = b, v, s, np.ones((1000, 7)), np.insert(b, 2, 250.)
    a, p = score_visit(y, *args, withhold=True)
    y[:, b == 1000] *= .1
    c, q = score_visit(y, *args, withhold=True)
    assert a == c
    for k in p:
        np.testing.assert_equal(p[k], q[k])
    with pytest.raises(ValueError):
        score_visit(y, b, v, s, args[3], b[::-1])
    with pytest.raises(ValueError):
        fit_common(y, b, v, sigma=1.)


def test_coverage_changes_compare_only_jointly_complete_people():
    a = [[.1, .12], [.2, np.nan], [.3, .35], [.4, .44]]
    b = [[.1, .15], [.3, .3], [.35, np.nan], [.4, .44]]
    report = compare_measurements(a, b)
    assert report["complete"] == 3 and report["planned"] == 4
    assert report["change_pp"]["complete"] == 2
    assert report["change_pp"]["median"] == pytest.approx(-1.5)
    assert report["gained"] == report["lost"] == 1
    assert not report["passed"]


def test_associations_do_not_replace_a_missing_visit():
    visits = [[dict(movement=.01), dict(movement=x)] for x in (.3, None, .5, .6)]
    s = associations(visits, [3, 4, 5, 6], [1]*4, [1., .7, .4, .1])
    assert s["movement"] == dict(complete=3, planned=4, rho=1.)
    assert s["dice"]["rho"] is None and s["cv"]["complete"] == 0
    assert s["overlap"]["rho"] == pytest.approx(-1.)


def test_quality_uses_both_repeats_and_counts_all_planned_opposing_scans():
    rows = [dict(grid=False, cv=v) for v in (.1, .2, .3, .4, .5, None, .3, .4)]
    rows[3].update(grid=True, topup=dict(raw=.65, corrected=.91))
    result = scanner_quality(rows)
    assert result["cv"]["prisma"]["complete"] == 1
    assert result["cv"]["change"]["median"] == pytest.approx(.2)
    assert result["topup"] == dict(planned=8, compatible=1, raw=.65, corrected=.91, improved=1)
    with pytest.raises(ValueError):
        scanner_quality(rows[:-1])


def test_replay_allows_only_identically_missing_entries(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_water_sources import store

    p = tmp_path / "data.npz"
    a = dict(measurement=np.array([np.nan, .3]), available=True)
    first = store(p, a)
    assert store(p, a) == first
    with pytest.raises(ValueError):
        store(p, dict(a, measurement=np.array([.3, np.nan])))
