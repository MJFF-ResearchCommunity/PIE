"""Denominators remain fixed when a fit, side or acquisition is missing."""
from copy import deepcopy

import pytest

from pie.imaging.freewater_evidence import paired_scanner_report


def visit(value):
    fit = dict(counts={"physical": 10}, full=dict(total=[5, 5], valid=[5, 5], mean=value),
               interior=dict(total=[4, 4], valid=[4, 4], mean=value))
    return dict(placed=True, fits={key: deepcopy(fit) for key in ("linear", "dipy", "penalized")},
                metrics=dict(cv=.05), strata={}, wls={}, transitions={},
                predictive=dict(linear=10, penalized=10, common=10, total=10,
                                linear_rmse=.05, penalized_rmse=.051, change=.001))


def test_matched_denominator_uses_intersection_and_preserves_unavailable_visit():
    rows = [visit(v) for v in (.2, .21, .3, .32, .4, .41, .3)]
    rows.append(dict(placed=False, issue="acquisition", metrics={}))
    rows[0]["fits"]["dipy"].update(counts=dict(physical=8, tensor=2),
                                  full=dict(total=[5, 5], valid=[3, 5], mean=None))
    rows[3]["fits"]["penalized"]["interior"].update(valid=[3, 4], mean=None)
    rows[5]["metrics"]["cv"] = .10
    report = paired_scanner_report(rows)
    assert not report["agreement_passed"]
    assert report["signals"]["cv"]["change"]["complete"] == 3
    candidate = report["comparisons"]["penalized_interior"]
    assert candidate["planned"] == 4 and candidate["complete"] == 2
    assert candidate["coverage"][1]["failures"] == {"left": 1, "acquisition": 1}
    assert candidate["usable"] == [4, 2] and candidate["median"] == pytest.approx(1)
    assert candidate["matched_change"]["complete"] == 1
    assert candidate["matched_change"]["ci"] is None and not candidate["superior"]


def test_prediction_is_separate_from_pair_agreement():
    rows = [visit(v) for v in (.2, .21, .3, .32, .4, .41)]
    for r in rows[1::2]:
        r["predictive"].update(penalized_rmse=.056, change=.006)
    report = paired_scanner_report(rows)
    assert report["agreement_passed"] and not report["prediction_passed"]
    assert report["scanners"][1]["prediction"]["support"]["common"] == 30


def test_no_success_when_all_acquisitions_are_missing():
    rows = [dict(placed=False, issue="acquisition", metrics={}) for _ in range(6)]
    report = paired_scanner_report(rows)
    assert not report["agreement_passed"] and not report["prediction_passed"]
    assert report["comparisons"]["penalized_interior"]["median"] is None


def test_rejects_impossible_support_and_unaccounted_visits():
    rows = [visit(.3) for _ in range(4)]
    rows[1]["predictive"]["common"] = 11
    with pytest.raises(ValueError, match="prediction support"):
        paired_scanner_report(rows)
    rows[1] = dict(placed=False, issue="unknown")
    with pytest.raises(ValueError, match="Unaccounted"):
        paired_scanner_report(rows)
    rows[1] = visit(.32)
    rows[2]["fits"]["linear"]["interior"]["valid"] = [2, 4]
    with pytest.raises(ValueError, match="coverage"):
        paired_scanner_report(rows)
