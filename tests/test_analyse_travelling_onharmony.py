"""The pre-registered travelling-subject analysis (ON-Harmony), on fully synthetic tables (no real value, label or
identifier)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("analyse_travelling_onharmony",
                                              Path(__file__).resolve().parent.parent / "scripts" / "analyse_travelling_onharmony.py")
tv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tv)

B = 200
tv.SHAMS = 3            # sham fits per participant left out: 10 in the script; fewer here keeps every test under 5 s


@pytest.fixture(scope="module")
def planned():
    d, ref = tv.synthetic(1)
    return d, ref, tv.analyse(d, ref, {}, b=B)


def test_design_is_the_planned_one():
    d, ref = tv.synthetic(1)
    assert len(d) == len(ref) == 165 and d["sub"].nunique() == 20
    assert (d[d["rep"] == 1].groupby("sub")["scanner"].nunique() == 6).all()
    repeats = d[d["rep"] > 1].groupby("sub")
    assert len(repeats) == 9 and (repeats.size() == 5).all() and (repeats["scanner"].nunique() == 1).all()
    assert d.groupby("scanner").size().to_dict() == {"NOT1ACH": 25, "NOT2ING": 25, "NOT3GEM": 10, "NOT4GEP": 15, "OXF1PRI": 30,
                                                     "OXF2PRI": 30, "OXF3TRI": 15, "OXF4GEP": 15}
    assert len(tv.FEATURES) == 91 and set(tv.KEYS) <= set(tv.FEATURES) and len(tv.REF_KEYS) == 13


def test_session_label():
    assert tv.session_label("NOT1ACH003") == ("NOT1ACH", 3)
    assert tv.session_label("9999-01-01_ses-OXF4GEP001") == ("OXF4GEP", 1)
    assert tv.session_label("nothing")[0] is None


def test_pooled_spread_is_the_root_mean_square_cv():
    rows = pd.DataFrame({"sub": ["a"] * 4 + ["b"] * 4, "phase": "A", "x": [98.0, 100, 100, 102, 195, 200, 200, 205]})
    v, df, phase, subs = tv._spread(rows, ["x"])
    want = 100 * np.sqrt((np.var([98, 100, 100, 102], ddof=1) / 100 ** 2 + np.var([195, 200, 200, 205], ddof=1) / 200 ** 2) / 2)
    assert tv._pooled(v, df)[0] == pytest.approx(want) and list(df) == [3, 3] and list(subs) == ["a", "b"]
    assert len(tv._spread(rows.groupby("sub").head(2), ["x"])[1]) == 0 and len(tv._spread(rows.groupby("sub").head(2), ["x"], 2)[1]) == 2
    idx = tv._boot(phase, 50, np.random.default_rng(0))
    assert tv._pooled(v, df, idx).shape == (50, 1)
    few = rows[rows["sub"] == "a"].head(3)                           # under MIN_SESSIONS: left out
    assert len(tv._spread(few, ["x"])[1]) == 0


def test_icc_of_perfect_and_of_offset_scanners():
    rng = np.random.default_rng(0)
    people = rng.normal(100, 10, (12, 1))
    assert tv.icc_a1(people + np.zeros((1, 6)) + rng.normal(0, 1e-6, (12, 6))) == pytest.approx(1.0, abs=1e-6)
    assert tv.icc_a1(people + np.array([[0.0, 5, 10, 15, 20, 25]])) < 0.6          # absolute agreement: offsets count


def test_planned_design_validates(planned):
    d, ref, res = planned
    r = res["reading"]
    assert r["gate1_sessions"] and r["gate2_scanners"] and r["outcome"] == "validated" and "19 to 50" in r["scope"]
    assert all(r[k] for k in tv.PARTS) and r["lateral_ventricles"] == "within the published error"
    w, a, h = res["within_scanner"], res["across_scanners"], res["harmonisation"]
    assert {k: v["participants"] for k, v in w["median_ratio_to_freesurfer_by_phase"].items()} == {"A": 4, "B": 5}
    assert {k: v["participants"] for k, v in a["median_ratio_to_freesurfer_by_phase"].items()} == {"A": 10, "B": 10}
    lo, hi = w["median_ratio_to_freesurfer_leaving_one_participant_out"]
    assert lo <= w["median_ratio_to_freesurfer"] <= hi and hi - lo < 0.4
    loo = w["ratio_to_published_leaving_one_participant_out"]
    assert set(loo) == {"median_of_six_grey", "median_of_seven", "Hippocampus", "Lateral_Ventricle"}
    assert loo["median_of_seven"][0] <= w["median_ratio_to_published"] and loo["median_of_six_grey"][0] <= w["median_ratio_to_published_six_grey"]
    assert w["per_structure"]["Caudate"]["published_young_adults"] == pytest.approx(0.885)
    groups = a["by_vendor_group"]                       # phase A: 3 + 3 scanners per participant; phase B: 4 + 2
    assert (groups["philips_and_ge"]["sessions"], groups["siemens"]["sessions"]) == (70, 50)
    assert sum(g["participants"] for g in a["by_age"].values()) == 20
    assert (w["participants"], w["sessions"], w["degrees_of_freedom"]) == (9, 54, 45)
    assert (a["participants"], a["sessions"], a["degrees_of_freedom"]) == (20, 120, 100)
    assert (h["participants"], h["sessions"], h["fits"], h["sham_fits"], h["features"]) == (20, 120, 20, 20 * tv.SHAMS, 91)
    assert 0.3 < w["median_ratio_to_published"] < 0.7                # the set was made at 0.8 x 0.6 of the published error
    assert 0.6 < w["median_ratio_to_freesurfer"] < 1.05 and 0.6 < a["median_ratio_to_freesurfer"] < 1.05
    assert set(w["per_structure"]) == set(tv.BILATERAL) and "ratio_to_published" in w["per_structure"]["Lateral_Ventricle"]
    assert "ratio_to_freesurfer" not in w["per_structure"]["Lateral_Ventricle"]   # the authors' table has no ventricles
    assert set(res["icc_across_scanners"]) == {"pie", "freesurfer"} and len(res["scanner_offsets"]["pie"]) == 8
    assert res["across_over_within"]["Hippocampus"]["pie"] > 1
    pairs = res["difference_between_two_scanners"]["pie"]
    assert pairs["same_vendor"]["pairs"] + pairs["different_vendor"]["pairs"] == 20 * 15 and pairs["different_vendor"]["Hippocampus"] > 0
    json.dumps(res)                                                   # every number is serialisable


def test_noisy_sessions_fail_gate_1():
    d, ref = tv.synthetic(2, noise_ratio=3.0, scanner_ratio=1.0)
    r = tv.analyse(d, ref, {}, b=B)["reading"]
    assert not r["gate1_sessions"] and r["outcome"] == "not validated"


def test_sessions_noisier_than_freesurfer_fail_gate_1_though_under_the_published_error():
    d, ref = tv.synthetic(2, noise_ratio=1.45, scanner_ratio=1.0, noise_scale=0.4)       # 1.45 x 0.4 = 0.58 of the published error
    r = tv.analyse(d, ref, {}, b=B)["reading"]
    assert r["gate1b_against_published_error"] and not r["gate1a_against_freesurfer"] and not r["gate1_sessions"]


def test_noisy_ventricles_get_their_own_line_and_do_not_decide_the_outcome():
    d, ref = tv.synthetic(2, vent_noise=3.0)                             # the authors' table has no ventricles
    res = tv.analyse(d, ref, {}, b=B)
    r, w = res["reading"], res["within_scanner"]
    assert r["lateral_ventricles"] == "not within the published error"
    assert r["gate1a_against_freesurfer"] and r["gate1b_against_published_error"] and r["outcome"] == "validated"
    assert w["median_ratio_to_published_six_grey_ci95"][1] < 1 < w["per_structure"]["Lateral_Ventricle"]["ratio_to_published_ci95"][0]
    assert w["median_ratio_to_published_six_grey"] == pytest.approx(np.median([w["per_structure"][k]["ratio_to_published"] for k in tv.GREY]))


def test_gate_2_needs_each_phase(planned):
    res = json.loads(json.dumps(planned[2]))
    assert tv.reading(res)["gate2_scanners"]
    res["across_scanners"]["median_ratio_to_freesurfer_by_phase"]["A"]["ratio"] = 1.3      # pooled interval still under the margin
    r = tv.reading(res)
    assert r["gate2a_pooled"] and not r["gate2b_each_phase"] and not r["gate2_scanners"] and r["outcome"] == "not validated"
    d, ref = tv.synthetic(8, noise_ratio=1.4, scanner_ratio=1.4, fs_b=1.6)                 # another FreeSurfer in phase B hides it
    a = tv.analyse(d, ref, {}, b=B)["across_scanners"]["median_ratio_to_freesurfer_by_phase"]
    assert a["A"]["ratio"] > 1.25 > a["B"]["ratio"]


def test_scanner_dependent_volumes_fail_gate_2():
    d, ref = tv.synthetic(3, noise_ratio=0.8, scanner_ratio=2.5, scanner_sd=2.0)
    res = tv.analyse(d, ref, {}, b=B)
    assert res["reading"]["gate1_sessions"] and not res["reading"]["gate2_scanners"]
    assert res["across_scanners"]["median_ratio_to_freesurfer"] > 1.5


def test_harmonisation_reading_follows_the_scanner_offsets():
    d, ref = tv.synthetic(4, scanner_sd=4.0)
    big = tv.analyse(d, ref, {}, b=B)
    assert big["reading"]["gate3_harmonisation"] == "reduces" and big["harmonisation"]["median_ratio"] < 0.7
    d, ref = tv.synthetic(4, scanner_sd=0.0)
    none = tv.analyse(d, ref, {}, b=B)["harmonisation"]
    assert none["median_ratio"] > 0.95 and none["median_ratio_ci95"][1] >= 1       # nothing to remove: no reduction shown
    assert none["median_after_over_before"] < 0.97 and none["median_sham_over_before"] < 0.97   # the squeeze of a small sample, sham or not


def test_unusable_sessions_are_left_out_and_counted(tmp_path):
    d, ref = tv.synthetic(5, lost=8)
    assert int(d["usable"].sum()) == 157
    tv.write_inputs(d, ref, tmp_path / "data", tmp_path / "work")
    loaded, flow = tv.load(tmp_path / "data", tmp_path / "work")
    assert (flow["t1w_images"], flow["indexed"], flow["segmented"], flow["qc_pass"], flow["usable"]) == (165, 165, 165, 157, 157)
    res = tv.analyse(loaded, tv.load_reference(tmp_path / "data"), flow, b=B)
    assert res["across_scanners"]["sessions"] + res["within_scanner"]["sessions"] <= 157 + 9
    assert res["flow"]["with_all_freesurfer_volumes"] == 165


def test_files_round_trip_through_the_loaders(tmp_path):
    d, ref = tv.synthetic(6)
    tv.write_inputs(d, ref, tmp_path / "data", tmp_path / "work")
    loaded, flow = tv.load(tmp_path / "data", tmp_path / "work")
    got = loaded.set_index(["sub", "label"]).loc[list(zip(d["sub"], d["label"]))]
    assert np.allclose(got[tv.KEYS].to_numpy(), d[tv.KEYS].to_numpy()) and np.allclose(got["eTIV"], d["eTIV"])
    assert list(got["scanner"]) == list(d["scanner"]) and list(got["rep"]) == list(d["rep"]) and list(got["phase"]) == list(d["phase"])
    back = tv.load_reference(tmp_path / "data").set_index(["sub", "label"]).loc[list(zip(ref["sub"], ref["label"]))]
    cols = [c for c in ref if c not in ("sub", "label")]
    assert np.allclose(back[cols].to_numpy(), ref[cols].to_numpy())      # both FreeSurfer thalamus names are read
    a, b = tv.analyse(loaded, tv.load_reference(tmp_path / "data"), flow, b=B), tv.analyse(d, ref, {}, b=B)
    assert a["reading"] == b["reading"]
    assert a["across_scanners"]["median_ratio_to_freesurfer"] == pytest.approx(b["across_scanners"]["median_ratio_to_freesurfer"])


def test_too_few_participants_stops_without_a_result():
    d, ref = tv.synthetic(7)
    keep = d["sub"].isin(sorted(d["sub"].unique())[:12])
    with pytest.raises(SystemExit, match="cannot be judged"):
        tv.analyse(d[keep], ref, {}, b=B)


def test_runs_once(tmp_path):
    (tmp_path / tv.RESULT).write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        tv.main(["--data", str(tmp_path), "--work", str(tmp_path), "--out", str(tmp_path)])
    tv.main(["--synthetic", "--out", str(tmp_path / "dry"), "--boot", "100"])
    res = json.loads((tmp_path / "dry" / "travelling_synthetic.json").read_text())
    assert res["reading"]["outcome"] == "validated" and res["flow"]["usable"] == 165
