"""The pre-registered test on open data of adults over 50 (PAN and DLBS), on fully synthetic trees and tables (no real
value, label or identifier)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("analyse_open_older",
                                              Path(__file__).resolve().parent.parent / "scripts" / "analyse_open_older.py")
oo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oo)
oo.B = 300              # bootstrap draws: 2000 in the script; fewer here keeps the tests quick


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    data, work = oo.synthetic(tmp_path_factory.mktemp("planned"))
    return data, work, oo.analyse(data, work)


def test_constants_come_from_the_frozen_change_test():
    assert oo.PUBLISHED_ERROR == {"Hippocampus": 3.26, "Amygdala": 7.03, "Caudate": 2.57, "Putamen": 4.61, "Pallidum": 7.44,
                                  "Thalamus": 4.97, "Lateral_Ventricle": 2.35}
    assert oo.WINDOWS == {"Hippocampus": (-2.0, -0.27), "Lateral_Ventricle": (0.5, 6.0)}
    assert oo.GREY == ["Putamen", "Caudate", "Thalamus", "Pallidum", "Hippocampus", "Amygdala"]
    assert (oo.COMPLETE, oo.MIN_PAIRS, oo.CHECK_Z, oo.FAIL, oo.CONSISTENT, oo.SENSITIVITY, oo.MIN_FAILURES, oo.FALSE_FLAGS) == (
        0.95, 12, 3.0, 0.10, 0.03, 0.80, 8, 0.02)


def test_design_is_the_planned_one(planned):
    _, _, res = planned
    f = res["flow"]
    assert f[oo.PAN]["t1w_images"] == 234 and f[oo.RUN1]["t1w_images"] == 807 and f[oo.RUN2]["t1w_images"] == 10
    assert res["A"]["A1"]["by_session"] == {"ses-01": [114, 114], "ses-02": [14, 14], "ses-follow01": [94, 94], "ses-follow02": [12, 12]}
    assert res["B"]["flow"]["pan_repeat_visits"] == 14 and res["B"]["flow"]["dlbs_second_runs"] == 10


def test_planned_synthetic_passes_every_part(planned):
    _, _, res = planned
    a, b, c = res["A"], res["B"], res["C"]
    assert a["A1"]["pass"] and a["A2"]["pass"] and a["outcome"] == "validated" and a["A3"]["outcome"] == "as expected"
    assert a["A3"]["participants"] == 94 and -2.0 < a["A3"]["Hippocampus"]["median"] < -0.27
    assert b["pairs"] == 14 and b["flow"]["usable_pairs"] == 24 and b["outcome"] == "within the published error"
    m = b["motion_repeats_reported"]
    assert m["pairs"] == 10 and m["first_runs_found"] == 10 and m["first_run_qc_fail"] == 0 and "median_ratio_six_grey" in m
    assert c["C1"]["tested"] and c["C1"]["failure_units"] == 10 and c["C1"]["pass"] and c["C2"]["pass"]
    assert c["outcome"] == "supports the check"


def test_a_wrong_date_fails_a2(tmp_path):
    data, work = oo.synthetic(tmp_path, date_error=True)
    res = oo.analyse(data, work)
    assert not res["A"]["A2"]["pass"] and res["A"]["outcome"] == "not validated" and res["A"]["A3"]["outcome"] == "as expected"
    assert res["A"]["A2"]["scan_date_equals_scans_tsv"] == res["A"]["A2"]["rows"] - 1


def test_a_missing_session_counts_against_a1(tmp_path):
    data, work = oo.synthetic(tmp_path)
    p = work / oo.PAN / "fastsurfer_idps.csv"
    t = pd.read_csv(p)
    t.iloc[:20].to_csv(p, index=False)                       # PIE wrote rows for 20 sessions only
    res = oo.analyse(data, work)
    assert res["A"]["usable"] == 20 and not res["A"]["A1"]["pass"]


def test_too_few_pairs_is_not_tested(tmp_path):
    data, work = oo.synthetic(tmp_path, n_repeat=(6, 6))
    res = oo.analyse(data, work)
    assert res["B"]["outcome"] == "not tested: 6 usable PAN pairs, fewer than 12"


def test_noisy_repeats_are_not_within_the_published_error(tmp_path):
    data, work = oo.synthetic(tmp_path, noise=6.0)
    assert oo.analyse(data, work)["B"]["outcome"] == "not shown within the published error"


def test_no_failures_leaves_sensitivity_untested(tmp_path):
    data, work = oo.synthetic(tmp_path, failures=(0, 0))
    c = oo.analyse(data, work)["C"]
    assert not c["C1"]["tested"] and c["C1"]["failure_units"] == 0 and c["outcome"].startswith("sensitivity not tested")


def test_truth_of_one_person():
    g = lambda *e: pd.DataFrame({"eTIV": list(e)})
    lab, pair = oo.truth_of(g(1.50e6, 1.51e6, 1.80e6))
    assert lab.tolist() == ["unknown", "unknown", "failure"] and not pair      # the others of the first two disagree by > 5 %
    lab, pair = oo.truth_of(g(1.50e6, 1.51e6, 1.52e6))
    assert lab.tolist() == ["consistent"] * 3 and not pair
    lab, pair = oo.truth_of(g(1.50e6, 1.57e6, 1.53e6))
    assert lab.tolist() == ["grey", "grey", "consistent"]
    assert oo.truth_of(g(1.50e6, 1.70e6))[1] is True
    assert oo.truth_of(g(1.50e6, 1.52e6))[0].tolist() == ["consistent"] * 2
    assert oo.truth_of(g(1.50e6, 1.60e6))[0].tolist() == ["grey"] * 2
    assert oo.truth_of(g(1.50e6))[0].tolist() == ["unknown"]


def test_check_is_adjusted_for_age():
    rng = np.random.default_rng(3)
    age = rng.uniform(20, 90, 400)
    y = 0.004 * (age - 55) + rng.normal(0, 0.01, 400)          # a ratio that drifts with age, as atrophy makes it
    z_age, sd_age = oo._z(y, age)
    z_plain, sd_plain = oo._z(y)
    assert sd_age < 0.012 < sd_plain and (np.abs(z_age) > 3).mean() < 0.02


def test_views_link_each_run_once(tmp_path):
    src = tmp_path / "data" / oo.DLBS
    for sub, ses, run in (("sub-X1", "ses-wave1", 1), ("sub-X1", "ses-wave2", 1), ("sub-X1", "ses-wave2", 2)):
        a = src / sub / ses / "anat"
        a.mkdir(parents=True, exist_ok=True)
        (a / f"{sub}_{ses}_acq-MPRAGE_run-{run}_T1w.nii.gz").write_bytes(b"x")
        (a / f"{sub}_{ses}_acq-MPRAGE_run-{run}_T1w.json").write_text("{}")
    (src / "dataset_description.json").write_text("{}")
    (src / "participants.tsv").write_text("participant_id\nsub-X1\n")
    counts = oo.views(tmp_path / "data", tmp_path / "views")
    assert counts == {oo.RUN1: 2, oo.RUN2: 1}
    r2 = sorted(p.name for p in (tmp_path / "views" / oo.RUN2).rglob("*") if p.is_symlink())
    assert r2 == ["dataset_description.json", "participants.tsv", "sub-X1_ses-wave2_acq-MPRAGE_run-2_T1w.json",
                  "sub-X1_ses-wave2_acq-MPRAGE_run-2_T1w.nii.gz"]
    with pytest.raises(SystemExit):
        oo.views(tmp_path / "data", tmp_path / "views")


def test_run_and_session_come_from_the_path():
    m = pd.Series(["sub-X1/ses-wave3/anat/sub-X1_ses-wave3_acq-MPRAGE_run-2_T1w.nii.gz",
                   "sub-Y2/ses-01/anat/sub-Y2_ses-01_rec-defaced_T1w.nii.gz"])
    parts = m.str.extract(oo.PATH_RE)
    assert parts[0].tolist() == ["sub-X1", "sub-Y2"] and parts[1].tolist() == ["ses-wave3", "ses-01"]
    assert m.str.extract(oo.RUN_RE)[0].fillna("1").tolist() == ["2", "1"]


def test_analysis_runs_once(tmp_path):
    data, work = oo.synthetic(tmp_path / "s")
    out = tmp_path / "out"
    assert oo.main(["analyse", "--data", str(data), "--work", str(work), "--out", str(out)]) == 0
    json.loads((out / "open_older_result.json").read_text())
    with pytest.raises(SystemExit):
        oo.main(["analyse", "--data", str(data), "--work", str(work), "--out", str(out)])
