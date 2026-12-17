"""The pre-registered change-over-time analysis of per-visit T1 volumes, on fully synthetic data (no real value,
label, date or identifier)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("analyse_t1_change_pervisit",
                                              Path(__file__).resolve().parent.parent / "scripts" / "analyse_t1_change_pervisit.py")
ch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)

B = 300


@pytest.fixture(scope="module")
def planned():
    s, pairs, flow = ch.synthetic(1)
    return s, pairs, flow, ch.analyse(s, pairs, flow, b=B)


def test_planned_shape_recovers_the_known_change_and_validates(planned):
    s, _, _, res = planned
    assert res["reading"]["gates"] == {"noise": True, "step": True, "change": True}
    assert res["reading"]["outcome"] == "validated for group-level change"
    h, v = res["annual_change"]["Hippocampus"], res["annual_change"]["Lateral_Ventricle"]
    assert -1.3 < h["median"] < -0.7 and h["ci95"][1] < 0            # true median about -1.0 %/yr
    assert 1.8 < v["median"] < 3.6 and v["ci95"][0] > 0              # true median about +2.7 %/yr
    assert res["pd_minus_prodromal"]["Hippocampus"]["pd_minus_prodromal_median"] < 0.2      # patients set 1.2 times as fast
    assert abs(res["first_visit_step"]["Hippocampus"]["mean"]) < 0.6
    assert res["flow"]["participants_by_cohort"] == {"Prodromal": 194, "PD": 161}
    assert res["flow"]["participants_with_a_scanner_change"] > 20
    json.dumps(res, default=str)


def test_noise_is_recovered_in_the_units_of_the_published_table(planned):
    _, _, _, res = planned
    n = res["noise"]
    for st in ch.STRUCT:                                             # generated at the same-day noise: the two agree
        expect = ch.ABS * ch.SAME_DAY_SD[st]
        assert n["per_structure"][st]["error_abs_pct"] == pytest.approx(expect, rel=0.25)
        assert n["per_structure"][st]["ratio_to_same_day"] == pytest.approx(1.0, abs=0.45)
    assert n["same_day_pairs"] == 29 and n["median_ratio_to_published"] < 0.6
    assert n["per_measure"]["vol_Brain_Stem"]["mdc95_between_visits_pct"] == pytest.approx(1.96 * np.sqrt(2) * ch.SAME_DAY_SD["Brain_Stem"], rel=0.25)


def test_fourfold_noise_fails_the_noise_gate_only():
    s, pairs, flow = ch.synthetic(2, noise_k=4.0)
    rd = ch.analyse(s, pairs, flow, b=B)["reading"]
    assert not rd["gates"]["noise"] and rd["gates"]["change"]
    assert rd["outcome"] in ("validated for group-level change, noisier than the published benchmark", "not validated")


def test_a_first_visit_offset_fails_the_step_gate():
    s, pairs, flow = ch.synthetic(3, step=3.0)
    res = ch.analyse(s, pairs, flow, b=B)
    assert res["first_visit_step"]["Hippocampus"]["mean"] == pytest.approx(3.0, abs=0.8)
    assert not res["reading"]["gates"]["step"] and res["reading"]["outcome"] == "not validated"


def test_no_change_fails_the_change_gate():
    s, pairs, flow = ch.synthetic(4, rate_scale=0.0)
    res = ch.analyse(s, pairs, flow, b=B)
    assert abs(res["annual_change"]["Hippocampus"]["median"]) < 0.3
    assert not res["reading"]["gates"]["change"] and res["reading"]["outcome"] == "not validated"


def test_scanner_change_visits_are_left_out_of_the_gates(planned):
    s, pairs, flow, res = planned
    shifted = s.copy()
    shifted.loc[~shifted["same_scanner"], ch.KEYS] *= 1.5            # absurd volumes after a scanner change
    again = ch.analyse(shifted, pairs, flow, b=B)
    for key in ("noise", "first_visit_step", "annual_change", "reading"):
        assert json.dumps(again[key], sort_keys=True) == json.dumps(res[key], sort_keys=True)
    assert again["scanner_change"]["per_structure"]["Hippocampus"]["sd"] > res["scanner_change"]["per_structure"]["Hippocampus"]["sd"]


def test_exact_lines_have_no_noise_and_no_step():
    rows = []
    for i in range(60):
        for t in (0.0, 1.0, 2.5):
            rows.append({"pid": f"s{i}", "cohort": "PD" if i % 2 else "Prodromal", "years": t, "same_scanner": True,
                         **{k: (1000.0 + 10 * i) * (1 - 0.01 * t) for k in ch.KEYS}})
    m = ch.measures(pd.DataFrame(rows))
    rss, df = ch.noise(m, ch.BILATERAL)
    d, w = ch.first_visit_step(m, ch.BILATERAL)
    r = ch.rates(m, ch.BILATERAL)
    assert df.sum() == 60 and np.allclose(rss, 0, atol=1e-12) and np.allclose(d, 0, atol=1e-9)
    assert np.allclose(w, 1 / (1 + 1 / 2 + (0 - 1.75) ** 2 / 1.125))
    assert np.allclose(r[ch.BILATERAL], 100 * -0.01 / (1 - 0.01 * 3.5 / 3), rtol=1e-9)     # slope over the mean volume


def test_frame_counts_exclusions_and_keeps_one_row_per_visit_day():
    v = pd.DataFrame({"PATNO": ["a", "a", "a", "b", "b", "c", "d"], "IMAGEID": list("1234567"),
                      "SCAN_DATE": pd.to_datetime(["2001-01-01", "2002-01-01", "2002-01-01", "2001-01-01", None, "2001-01-01", "2001-01-01"]),
                      "t1_qc_pass": [True, True, True, True, True, False, True], "scanner_id": ["x", "y", "y", "x", "x", "x", "x"]})
    for k in ch.KEYS:
        v[k] = 1000.0
    v.loc[6, "vol_Left_Pallidum"] = 0.0                               # an empty label that passes QC
    cov = pd.DataFrame({"PATNO": ["a", "b", "c", "d"], "COHORT": ["Parkinson's Disease", "Healthy Control", "Prodromal", "Prodromal"]})
    s, flow = ch.frame(v, cov)
    assert flow == {"rows": 7, "participants": 4, "usable_dated_rows": 5, "with_all_15_volumes": 5, "with_all_15_volumes_above_0": 4,
                    "one_row_per_visit_day": 3}
    assert s["cohort"].tolist() == ["PD", "PD", "HC"] and s["same_scanner"].tolist() == [True, False, True]
    assert s["years"].tolist() == pytest.approx([0.0, 365 / 365.25, 0.0])


def test_too_few_participants_stops_the_analysis():
    s, pairs, flow = ch.synthetic(5, n=(20, 20))
    with pytest.raises(SystemExit):
        ch.analyse(s, pairs, flow, b=50)


def test_a_second_real_result_is_refused(tmp_path):
    (tmp_path / ch.RESULT).write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        ch.main(["--out", str(tmp_path), "--derived", "x", "--ppmi", "y"])
