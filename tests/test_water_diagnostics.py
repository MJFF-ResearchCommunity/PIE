"""Reliability diagnostics use paired people, fixed tissue and blinded prediction."""
import numpy as np
import pytest

from pie.imaging.water_diagnostics import (
    influence, rank_sensitivity, reference_level, regional_fit, signal_profile,
)
from pie.imaging.water_repeat_probes import compare_locations, paired_probes


def example():
    b = np.repeat([500., 1000., 1500.], [15, 15, 22])
    b = np.insert(b, np.linspace(0, len(b), 7, dtype=int), 0.)
    v = np.random.default_rng(777).normal(size=(3, len(b)))
    v /= np.linalg.norm(v, axis=0)
    v[:, b == 0] = 0.
    d = np.diag([.0014, .0006, .0003])
    y = 950*(.65*np.exp(-b*np.sum(v*(d @ v), axis=0))+.35*np.exp(-b*.003))
    timeline = np.insert(b, 5, 250.)
    coords, affine, side = grid()
    mask = np.zeros((12, 12, 12), bool)
    mask[:10, :10, :10] = True
    return dict(y=np.tile(y, (10, 1)), schedule=timeline, idx=np.flatnonzero(timeline != 250),
                v=v, side=side, refs=np.full((1000, 7), 950.), coords=coords,
                affine=affine, mask=mask, mean=mask.astype(np.float32))


def grid():
    coords = np.array([[i, j, 1] for i in (1, 7) for j in range(5)])
    return coords, np.eye(4), np.repeat([1, 2], 5)


def test_profile_preserves_missing_signals_and_normalizes_each_voxel():
    b = np.array([0, 500, 0, 1500])
    y = [[10, 6, 10, 3], [40, 32, 40, 20], [3, 1, 0, 1]]
    r = signal_profile(y, b, 50, low=500, high=1500)
    assert r == pytest.approx(dict(b0=.5, low=.7, high=.4, cv=0., total=3, unusable=1))
    assert reference_level([[60, 50], [0., 150.]]) == 55.
    assert signal_profile([y[2]], b, 50, low=500, high=1500)["cv"] is None
    with pytest.raises(ValueError):
        signal_profile(y, b, 50, low=700, high=1500)
    with pytest.raises(ValueError):
        reference_level([[0, 1]])


def test_held_shell_changes_prediction_score_but_cannot_change_fit_or_calibration():
    d = example()
    args = [d[k] for k in ("y", "schedule", "idx", "v", "side", "refs")]
    region, quality, f = regional_fit(*args, hold=1000)
    assert region["mean"] == pytest.approx(.35, abs=1.e-5)
    assert quality.pop("withheld") < 1.e-5
    d["y"][:, d["schedule"][d["idx"]] == 1000] *= .1
    r, q, g = regional_fit(*args, hold=1000)
    assert q.pop("withheld") > .1 and q == quality and r == region
    np.testing.assert_array_equal(f, g)
    with pytest.raises(ValueError):
        regional_fit(*args, noise_ratio=-.005)
    with pytest.raises(ValueError):
        regional_fit(*args, hold=2000)
    args[2] = args[2][::-1]
    with pytest.raises(ValueError, match="ordered"):
        regional_fit(*args)


def test_matches_do_not_hide_invalid_fits_or_change_anatomical_denominators():
    first = grid()
    transform = np.eye(4)
    transform[0, 3] = 3.
    second = first[0], transform, first[2]
    a = np.full(10, .2)
    b = a.copy()
    a[0], b[1] = np.nan, np.nan
    p = compare_locations(first, second, transform, dict(test=[a, b]))
    assert p["count"] == 10 and p["center_mm"] == 0 and p["coverage"] == 1
    assert p["matched"]["test"] == [None, None]
    b[1] = .2
    assert compare_locations(first, second, transform, dict(x=[a, b]))["matched"]["x"] == pytest.approx([.2, .2])
    with pytest.raises(ValueError):
        compare_locations(first, second, transform, dict(x=[a[:-1], b]))


def test_shared_scale_invariant_to_overall_gain_and_failed_registration_keeps_single_scan(monkeypatch):
    a, b = example(), example()
    b["refs"] *= 2.
    b["y"] *= 2.
    monkeypatch.setattr("pie.imaging.water_repeat_probes.rigid_alignment", lambda *args: (None, np.eye(4)))
    result = paired_probes(a, b)
    assert result["ratio"] == 0. and result["coverage"] == 1.
    np.testing.assert_allclose(result["matched"]["both"], [.35, .35], atol=1.e-5)
    b["mask"] = ~a["mask"]
    result = paired_probes(a, b)
    assert result["issue"] == "overlap" and result["matched"]["both"] == [None, None]
    np.testing.assert_allclose(result["noise"], [.35, .35], atol=1.e-5)


def test_influence_retains_the_worst_pair_and_reports_missingness():
    x = [[.2, .21], [.2, .19], [.3, .32], [.2, .4], [np.nan, .25]]
    report = influence(x)
    assert report["complete"] == 4 and report["planned"] == 5 and not report["passed"]
    assert report["positive"] == 3 and report["negative"] == 1
    assert report["largest"] == pytest.approx(20)
    assert report["largest_share"] == pytest.approx(20/24)
    assert report["median_range"] == pytest.approx([1., 2.])
    assert report["upper_range"] == pytest.approx([2., 20.])
    assert influence([[.1, .1], [.1, None], [.2, .2]])["largest_share"] is None


def test_direction_check_drops_pairs_jointly_and_refuses_undefined_ranks():
    r = rank_sensitivity([1., 3., 4., 2., None], [4., 2., 1., 3., 5.])
    assert r["n"] == r["leave_available"] == r["same_sign"] == 4
    assert r["rho"] == -1 and not r["worst_also_highest"]
    assert rank_sensitivity([1, 1, 1], [2, 3, 4])["rho"] is None
    with pytest.raises(ValueError):
        rank_sensitivity([1., 2.], [3.])

def test_matched_log_contrasts_separate_gain_baseline_and_shell_ratio():
    from pie.imaging.water_diagnostics import matched_signal_change

    coords, affine, side = grid()
    a = dict(coords=coords, side=side, affine=affine, b=[0, 700, 1200], y=np.ones((10, 3)))
    b = dict(a, y=5*a["y"])
    assert matched_signal_change(a, b, affine)["level"] == 0.
    b["y"][:, 0] *= 2.
    result = matched_signal_change(a, b, affine)
    assert result["level"] == pytest.approx(-np.log(2)) and result["ratio"] == 0.
    b["y"][:, 2] *= 1.2
    assert matched_signal_change(a, b, affine)["ratio"] == pytest.approx(np.log(1.2))
    b["y"][:2, 1] = 0.
    result = matched_signal_change(a, b, affine)
    assert result["level"] is None and result["valid"] == [3, 5]
    with pytest.raises(ValueError):
        matched_signal_change(a, b, affine, high=1500)
