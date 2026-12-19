"""Balanced scanner calibration uses training scans only."""
import numpy as np
import pandas as pd
import pytest

from pie.imaging.scanner_offsets import fit_scanner_offsets


def panel():
    return pd.DataFrame([dict(sub=p,scanner=s,volume=p*mult,head=25*p/mult)
                         for p in (1,2,3) for s,mult in (("A",.5),("B",2.))])


def test_fit_and_single_application():
    data = panel()
    model = fit_scanner_offsets(data.iloc[:4],["volume","head"])
    new = data.iloc[[5,4]].assign(note="kept")
    original = new.copy()
    out = model.apply(new)
    np.testing.assert_allclose(out.volume,3)
    np.testing.assert_allclose(out["head"],75)
    pd.testing.assert_frame_equal(new,original)
    pd.testing.assert_frame_equal(out.iloc[[0]],model.apply(new.iloc[[0]]))
    assert out.index.equals(new.index) and out.note.tolist()==["kept","kept"]


def test_panel_integrity():
    data=panel()
    for bad in (data.iloc[1:], pd.concat([data,data.iloc[[1]]]),data.assign(volume=0),data.assign(sub=None),
                data.assign(head=np.inf),data.assign(volume="large"),data.assign(scanner="only")):
        with pytest.raises(ValueError):
            fit_scanner_offsets(bad,["volume","head"])
    with pytest.raises(ValueError):
        fit_scanner_offsets(data,["volume","volume"])
    model=fit_scanner_offsets(data.iloc[:4],["volume"])
    for invalid in (data.iloc[[1]], data.iloc[4:].assign(scanner="X"), data.iloc[4:].assign(volume=np.nan)):
        with pytest.raises(ValueError):
            model.apply(invalid)
