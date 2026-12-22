"""Keep acquisition denominators, matched uncertainty and prediction support explicit."""
import numpy as np
import pytest

from pie.imaging.water_acquisition import MODEL_NAMES, TIMES
from pie.imaging.water_repeatability import acquisition_agreement, water_study


def test_primary_averages_keep_only_complete_repeats_and_common_support():
    x = np.array([[[.1, .2], [.13, .19]], [[.2, .2], [.21, .25]],
                  [[.2, .3], [.4, np.nan]], [[.5, .5], [.5, .5]]])
    ctrl = x.copy()
    ctrl[0, 0, 0] = np.nan
    ctrl[2, 1, 1] = .41
    r = acquisition_agreement(x, ctrl)
    primary = r["contrasts"]["averages"]
    assert primary["complete"] == 3 and primary["planned"] == 4
    assert primary["usable"] == [4, 3]
    assert primary["median"] == pytest.approx(1.)
    assert primary["change"]["complete"] == 2
    assert r["contrasts"]["first_scanner"]["complete"] == 4
    assert r["contrasts"]["between_first"]["complete"] == 4
    assert r["within"]["complete"] == r["excess"]["complete"] == 3
    assert not r["passed"] and not r["primary_superiority"]


def test_no_promotion_based_on_averaging_away_opposing_errors():
    x = np.array([[[v-.1, v+.1], [v+.1, v-.1]] for v in (.2, .4, .6, .8)])
    r = acquisition_agreement(x, x)
    assert r["contrasts"]["averages"]["passed"]
    assert not r["passed"] and r["within"]["median"] == pytest.approx(20.)


def test_per_person_difference_between_within_and_across_scanner_error():
    x = np.array([[[.1, .12], [.15, .18]]] * 5)
    r = acquisition_agreement(x, x)
    assert r["within"]["median"] == pytest.approx(2.5)
    assert r["between"]["median"] == pytest.approx(5.5)
    assert r["excess"]["median"] == pytest.approx(3.)


@pytest.mark.parametrize("bad", [np.zeros((3, 2)), np.zeros((3, 2, 3)),
                                 np.full((3, 2, 2), 1.2), np.full((3, 2, 2), np.inf)])
def test_invalid_agreement_inputs(bad):
    with pytest.raises(ValueError):
        acquisition_agreement(bad, bad)


def visit(f):
    fit = dict(mean=f, total=[5, 5], valid=[4, 4], counts=dict(physical=8, tensor=2), at_limit=1)
    prediction = dict(total=10, linear=7, combined=9, common=6, linear_rmse=.05,
                      combined_rmse=.051, linear_bias=0., combined_bias=.001, change=.001)
    return dict(placed=True, fits={m: fit.copy() for m in MODEL_NAMES},
                calibration=dict(global_cv=.2, global_cv_after=.15), issue="",
                timing={str(t): f for t in TIMES}, heldout=prediction, extrapolation=None)


def test_both_repeats_required_for_participant_prediction_and_no_zero_fill():
    rows = [visit(.15 + j//4 * .01) for j in range(40)]
    for i in (0, 4):
        rows[i].update(issue="calibration", fits={"linear": rows[i]["fits"]["linear"]},
                       timing={}, heldout=None)
    r = water_study(rows, repeats=2)
    h = r["scanners"][0]["heldout"]
    assert h["change"]["complete"] == 8 and h["contributing_scans"] == 18
    assert h["change"]["median"] == pytest.approx(.001)
    assert r["prediction_passed"] and not r["agreement_passed"]
    assert r["scanners"][0]["methods"]["combined"]["failures"] == {"calibration": 2}
    assert r["scanners"][1]["calibration"]["global_cv_change"]["median"] == pytest.approx(-.05)
    rows[8].update(issue="calibration", fits={"linear": rows[8]["fits"]["linear"]},
                   timing={}, heldout=None)
    assert not water_study(rows, repeats=2)["prediction_passed"]


def test_no_complete_pairs_never_pass():
    rows = [dict(placed=False, issue="placement", fits={}, timing={}, heldout=None,
                 calibration={}, extrapolation=None) for _ in range(8)]
    r = water_study(rows, repeats=1)
    assert not r["prediction_passed"] and not r["agreement_passed"]
    assert r["agreement"]["combined"]["contrasts"]["between"]["complete"] == 0


def test_fail_closed_for_inconsistent_coverage_or_prediction():
    rows = [visit(.4) for _ in range(8)]
    rows[0]["fits"]["combined"]["valid"] = [5, 4]
    with pytest.raises(ValueError, match="count"):
        water_study(rows, repeats=1)
    rows[0] = visit(.3)
    rows[0]["heldout"]["common"] = 10
    with pytest.raises(ValueError, match="prediction"):
        water_study(rows, repeats=1)
    rows[0] = visit(.3)
    rows[0].update(timing={})
    with pytest.raises(ValueError, match="timing"):
        water_study(rows, repeats=1)
