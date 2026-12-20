"""Independent reader endpoints must not inherit paired acquisition assumptions."""
import pandas as pd
import pytest

from pie.imaging.clinical_t1 import independent_review_summary


def panel():
    y = [0, 1] * 10
    return pd.DataFrame(dict(exclude=y, audit_score=y, audit_flag=y), dtype=float)


def test_independent_review():
    d = panel()
    audit = independent_review_summary(d, expected=d.index)
    assert audit["passed"] and audit["auc_ci95"] == [1, 1]
    assert audit["specificity"]["success"] == audit["sensitivity"]["n"] == 10
    d["audit_score"] = 1.
    audit = independent_review_summary(d, expected=d.index)
    assert not audit["passed"] and audit["auc"] == .5 and audit["auc_ci95"] == [.5, .5]


def test_missing_predictions_and_single_class():
    d = panel()
    d.loc[1, ["audit_score", "audit_flag"]] = None
    result = independent_review_summary(d, expected=d.index)
    assert result["auc"] == 1 and result["scored"] == 19 and not result["passed"]
    d.exclude = 0
    result = independent_review_summary(d, expected=d.index)
    assert result["sensitivity"] is result["auc"] is None
    assert result["specificity"]["n"] == 19


def test_fail_closed():
    d = panel()
    for invalid in [d.iloc[:-1], pd.concat([d, d]), d.assign(exclude=2),
                    d.assign(audit_score=None), d.assign(audit_score=float("inf")), d.assign(audit_flag=.1)]:
        with pytest.raises(ValueError):
            independent_review_summary(invalid, expected=d.index)
