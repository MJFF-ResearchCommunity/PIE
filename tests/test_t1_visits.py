import sys

import numpy as np
import pandas as pd
import pytest

from pie.imaging.t1_visits import main, review_etiv_visits


def test_idp_rows_and_indices_are_preserved():
    d = pd.DataFrame(dict(PATNO=list("abcbdbac"), IMAGEID=range(8),
                          eTIV=[1500, 1300, 1500, 1550, np.nan, 1310, 1760, 0],
                          tiv_mm3=1400, private_note="omit"), index=[1,1,3,0,2,4,3,8])
    orig = d.copy()
    r = review_etiv_visits(d)
    pd.testing.assert_frame_equal(orig,d)
    assert list(r.index) == list(d.index) and "private_note" not in r and "tiv_mm3" not in r
    assert r.etiv_status.tolist() == ["discordant","isolated","single","isolated","unavailable",
                                      "isolated","discordant","unavailable"]
    assert r.etiv_review.tolist() == [True,False,False,True,True,False,True,True]
    assert r.etiv_n_missing.tolist() == [0,0,1,0,1,0,0,1]
    assert r.etiv_n_valid.tolist() == [2,3,1,3,0,3,2,1]
    assert r.etiv_spread.iloc[0] == pytest.approx(1760/1500-1)
    assert np.isnan(r.etiv_spread.iloc[2])


def test_file_mode_and_comparable_measurements(tmp_path,monkeypatch,capsys):
    d = pd.DataFrame(dict(pid=["001","001"],visit=["01","02"],eTIV=[100,102]))
    for bad in [d.assign(visit="01"), d.assign(pid=None), d.assign(pid=["01","01 "]),
                d.assign(eTIV=True), d.rename(columns={"eTIV":"tiv_mm3"})]:
        with pytest.raises(ValueError):
            review_etiv_visits(bad,subject="pid",scan="visit")
    src = tmp_path / "source.csv"
    report = tmp_path / "review.csv"
    d.to_csv(src,index=False)
    before = src.read_bytes()
    monkeypatch.setattr(sys,"argv",["t1_visits",str(src),str(report),"--subject","pid","--scan","visit"])
    main()
    assert "2 scans, 0 for review" in capsys.readouterr().out
    assert pd.read_csv(report,dtype=str).pid.tolist() == ["001","001"]
    with pytest.raises(FileExistsError):
        main()
    assert src.read_bytes() == before
