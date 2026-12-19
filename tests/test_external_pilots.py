"""Checks using artificial panels only."""
from itertools import product
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import external_pilots as pilot


def age_data():
    return pd.DataFrame([dict(person=j, site=s, sex=g, age=a, seed=0, candidate=1. if a == "O" else 0.)
                         for j, (s, g, a, _) in enumerate(product("12", "MF", "OY", range(2)))])


def test_exact_full_separation_ties():
    d = age_data()
    r = pilot.aging(d)
    assert r["pilot_pass"] and r["candidate"]["p_exact_one_sided"] == 1 / 1296
    assert r["candidate"]["auc"] == 1 and r["candidate"]["zero_masks"] == 8
    assert r["seed"]["auc"] == .5 and r["seed"]["p_exact_one_sided"] == 1
    assert r["paired_auc_change"] == .5
    assert not pilot.aging(d.assign(candidate=1-d.candidate))["pilot_pass"]


def test_missing_duplicate():
    d = age_data()
    for bad in (d.iloc[:-1], d.assign(person=1), d.assign(candidate=-1)):
        with pytest.raises(ValueError):
            pilot.aging(bad)


def scanner_data():
    return pd.DataFrame([dict(sub=p, year=y, scanner=name, **{k: (p+2)*(i+1)*s for i,k in enumerate(pilot.K)})
                         for p, y, (name, s) in product(range(3), (1,2), zip(["CMH","MRC","ZHH"],[.9,1,1.1]))])


def test_calibration_scanner_effect_and_reversal():
    d = scanner_data()
    r = pilot.scanner(d)
    assert r["pilot_pass"] and r["year_2"]["median"] < 1e-10
    assert r["year_2"]["retained"] == 15
    # A reversal in the second year must not leak into training.
    change = (d.year == 2)
    d.loc[change, pilot.K] /= d.loc[change, "scanner"].map({"CMH": .81, "MRC": 1, "ZHH": 1.21}).to_numpy()[:, None]
    q = pilot.scanner(d)
    assert q["year_1"] == r["year_1"] and not q["pilot_pass"] and q["year_2"]["median"] > 1


def test_scanner_guards():
    d = scanner_data()
    with pytest.raises(ValueError):
        pilot.offsets(d[d.year == 1], d[d.year == 2], pilot.K)
    for bad in (d.iloc[1:], d.assign(scanner="MRC"), d.assign(**{pilot.K[1]: 0}),
                d.assign(**{pilot.K[0]: 42})):
        with pytest.raises(ValueError):
            pilot.scanner(bad)
