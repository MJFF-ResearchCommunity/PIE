import numpy as np
import pytest

from pie.imaging.freewater_recovery import recovery_check


def _table():
    v = np.random.default_rng(12).normal(size=(3, 30))
    v /= np.linalg.norm(v, axis=0)
    return (np.repeat([0, 700, 1200, 2800], [3, 30, 30, 30]),
            np.column_stack([np.zeros((3, 3)), v, v, v]))


def _check(**overrides):
    b, v = _table()
    options = dict(bvals=b, bvecs=v, fractions=[.1, .3], tensor=np.diag([.0012, .0005, .0004]),
                   snr=None, repeats=2, seed=1)
    options.update(overrides)
    return recovery_check(**options)


def test_known_mixture_and_fixed_ceiling():
    res = _check()
    assert res["shells"] == [700, 1200]
    for row in res["by_fraction"]:
        assert row["accepted"] == row["total"] == 2
        assert row["mean_absolute_error"] < .001
    with pytest.raises(ValueError, match="Multi-shell"):
        _check(keep=_table()[0] != 1200)


def test_same_noise_draws_before_subsetting():
    first = _check(snr=30)
    assert first == _check(snr=30, keep=_table()[0] < 2800)
    assert first != _check(snr=30, seed=2)


@pytest.mark.parametrize("kwargs", [dict(keep=_table()[0] > 0), dict(fractions=[1.2]),
                                    dict(tensor=np.diag([.001, -.001, .001])),
                                    dict(snr=0), dict(repeats=0), dict(keep=np.arange(93)),
                                    dict(bvecs=np.zeros((3, 93)))])
def test_invalid_design(kwargs):
    with pytest.raises(ValueError):
        _check(**kwargs)
