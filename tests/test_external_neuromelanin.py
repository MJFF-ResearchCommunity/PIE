"""Signed laterality, QC and matching tests with synthetic participants."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import external_neuromelanin as nm


def data(n=100):
    base = {k: 1. for k in nm.CHECKS}
    base.update(n_sn_l=128, n_sn_r=128, nm_ref_l_sd=.1, nm_ref_r_sd=.1, n_repeats=4,
                nm_clipped_fraction=0., diagnosis="PD", manufacturer="Siemens", sequence="2D_GRE_MT",
                complete=1, shape="320x320x16", voxel_mm="0.6x0.6x1.5", mri_day="2024-01-01")
    a = pd.DataFrame([dict(**base, person=str(i)) for i in range(n)])
    a[nm.NM[0]],a[nm.NM[1]] = np.arange(n)/100, .45
    b = pd.DataFrame(dict(person=a.person, spect_day="2024-01-16",valid=1))
    b[nm.DAT[0]],b[nm.DAT[1]] = a[nm.NM[0]]+1, 1.45
    return a,b


def test_signed_and_reversed():
    a,b = data()
    pos = nm.evaluate(a,b)
    assert pos["signed"]["rho"] == pytest.approx(1)
    assert pos["passes_numeric_criteria"] and pos["ties"] == 1
    assert nm.evaluate(a.iloc[1:],b,b=100)["passes_numeric_criteria"] is False
    b[nm.DAT] = b[nm.DAT[::-1]].to_numpy()
    neg = nm.evaluate(a,b,b=200)
    assert neg["signed"]["rho"] == pytest.approx(-1)
    assert neg["means"]["rho"] == pytest.approx(1)
    json.dumps(pos, allow_nan=False)


def test_dates_and_qc():
    a,b = data(10)
    a.loc[0,"diagnosis"] = "HC"
    a.loc[1,"repeat_motion_mm_max"] = 3.
    a.loc[2,"shape"] = "320x320x15"
    a.loc[3,"sequence"] = "TSE"
    a.loc[4,"sn_slab_coverage_l"] = .88
    a.loc[5,"manufacturer"] = "GE"
    b.loc[6,"spect_day"] = "2024-07-01"
    b = pd.concat([b,b.iloc[[7]],b.iloc[[8]].assign(spect_day="2023-12-17")],ignore_index=True)
    d, counts = nm.match(a,b)
    assert counts["ambiguous_nearest_spect"] == 1 and counts["no_valid_spect_within_180d"] == 1
    assert set(d.person) == {"8","9"} and d[d.person == "8"].spect_day.iloc[0] == pd.Timestamp("2023-12-17")
    assert nm.evaluate(a,b,b=100)["signed"]["rho"] is None
    dup, counts = nm.match(pd.concat([a,a.iloc[[9]]]),b)
    assert counts["ambiguous_first_mri"] == 1 and len(dup) == 1


def test_ineligible_release(tmp_path):
    (tmp_path / "release.json").write_text("{}")
    with pytest.raises(ValueError):
        nm.load(tmp_path, "not registered")
