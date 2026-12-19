"""Test eTIV scanner diagnostics without participant data."""
import numpy as np
import pandas as pd
import pytest

from pie.imaging.etiv_audit import etiv_scanner_audit


def _frame():
    x = np.outer(np.arange(1200,1700,100), [.93, 1., 1.08])
    return pd.DataFrame(dict(sub=np.repeat(np.arange(5),3), scanner=["a","b","c"]*5,
                             eTIV=x.ravel(), qc_pass=1))


def test_known_offsets_and_no_overwrite():
    d = _frame()
    before = d.copy()
    out = etiv_scanner_audit(d, permutations=499)
    pd.testing.assert_frame_equal(d,before)
    assert out["raw"]["above10"]==5 and out["held_out"]["within3"]==5
    assert out["smaller_gap"]==5 and out["log_rms_ratio"] < 1.e-11
    assert out == etiv_scanner_audit(d.sample(frac=1,random_state=1), permutations=499)


def test_matches_explicit_leave_one_person_out():
    d = _frame()
    x = d.eTIV.to_numpy(copy=True).reshape(5,3)
    x[0,1] *= .8
    x[2,2] *= 1.1
    d["eTIV"] = x.ravel()
    def ratio(x):
        z = np.log(x)
        z -= z.mean(axis=1,keepdims=True)
        hold = [row - np.delete(z,i,axis=0).mean(axis=0) for i,row in enumerate(z)]
        return np.linalg.norm(hold) / np.linalg.norm(z)
    index = np.random.default_rng(1).random((100,*x.shape)).argsort(axis=2)
    expected = [ratio(np.take_along_axis(x, ix, axis=1)) for ix in index]
    out = etiv_scanner_audit(d,seed=1,permutations=100)
    assert out["log_rms_ratio"] == pytest.approx(ratio(x))
    assert out["as_favorable"] == sum(v<=ratio(x)+1.e-12 for v in expected)


def test_requires_complete_panel():
    d = _frame()
    bad = d.copy()
    bad.loc[1,"qc_pass"] = 0
    for x in [bad, d.iloc[:-1], d.iloc[:6], d.assign(eTIV=0.), d.assign(eTIV=1.),
              d.assign(scanner=""),d.assign(sub=None), d.assign(eTIV=np.nan),
              pd.concat([d.iloc[:-1], d.iloc[:1]])]:
        with pytest.raises(ValueError):
            etiv_scanner_audit(x,permutations=1)
