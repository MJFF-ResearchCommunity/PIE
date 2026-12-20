import numpy as np
import pytest
from scipy.stats import spearmanr

from pie.imaging.ordinal_review import ordinal_review


def _assess(x, y, **changes):
    n = len(x)
    args = dict(people=list(range(n)), scores=x, grades=y, expected=n,
                higher_grade_is_worse=False, protocols=["t2/off"]*n)
    args.update(changes)
    return ordinal_review(**args)


def test_tied_grades_and_explicit_orientation():
    x = np.arange(20)
    y = np.repeat([5, 4, 3, 2, 1], 4)
    result = _assess(x, y)
    assert result == _assess(x, y)
    assert result["rho"] == pytest.approx(spearmanr(x, -y).statistic)
    assert result["one_sided_p"] < .001
    assert result["ci95"][0] > .8
    reverse = _assess(x, y, higher_grade_is_worse=True)
    assert reverse["rho"] == pytest.approx(-result["rho"])
    assert reverse["one_sided_p"] > .99


def test_missing_and_constant_grade_have_no_invented_result():
    r = _assess([1., np.nan, 3., 4., 1.], [2., 3., np.nan, 2., 2.])
    assert r["complete"] == 3 and r["expected"] == 5
    assert r["missing_scores"] == r["missing_grades"] == 1
    assert r["rho"] is r["ci95"] is r["one_sided_p"] is None


@pytest.mark.parametrize("changes", [dict(people=[1, 1, 2]), dict(protocols=["x", "y", "x"]),
                                     dict(expected=4), dict(grades=[1, 1.5, 2]),
                                     dict(grades=[1, 2, 6]), dict(scores=[1, 2, np.inf]),
                                     dict(higher_grade_is_worse="yes")])
def test_invalid_panel(changes):
    with pytest.raises(ValueError):
        _assess([0., 1., 2.], [1, 2, 3], **changes)
