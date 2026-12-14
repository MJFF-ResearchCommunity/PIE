"""CovBat evaluation on PPMI's batches (scripts/analyse_covbat_ppmi.py) on fully synthetic data."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))                   # worker processes import the script by module name
spec = importlib.util.spec_from_file_location("analyse_covbat_ppmi", SCRIPTS / "analyse_covbat_ppmi.py")
cv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cv
spec.loader.exec_module(cv)
pm, hp = cv.pm, cv.hp
LOGISTIC = [(m, "model", "logistic") for m in cv.METHODS]


@pytest.fixture(scope="module")
def data():
    return cv.synthetic("scores", 0.6, seed=3, n_hc=170, n_pd=260)[0]


@pytest.fixture(scope="module")
def fr(data):
    return cv.frames(data)[0]


@pytest.fixture(scope="module")
def prepared(fr):
    return {s: cv.prepare(fr[s]) for s in cv.SAMPLES}


def test_frames_are_the_frozen_controls_and_those_plus_the_pd_of_their_batches(data, fr):
    hc = pm.controls(data)
    assert fr["controls"].equals(hc) and set(fr["all"]["batch"]) == set(hc["batch"])
    assert fr["all"]["dx"].value_counts().to_dict() == {"PD": int((data["dx"].eq("PD") & data["batch"].isin(set(hc["batch"]))).sum()), "HC": len(hc)}
    assert list(fr["all"].index) == list(range(len(fr["all"]))) and fr["all"].iloc[:len(hc)]["PATNO"].tolist() == hc["PATNO"].tolist()


def test_with_combat_the_statistic_is_the_frozen_test_s_own_in_both_samples(fr):
    hc = fr["controls"]
    for clf in cv.CLASSIFIERS:
        assert cv.batch_auroc(hc, "combat", hp.SEED, clf) == hp.batch_auroc(hc, "harmonised", hp.SEED, clf)
    assert cv.batch_auroc(fr["all"], "combat", hp.SEED + 1, "logistic") == hp.batch_auroc(fr["all"], "harmonised", hp.SEED + 1, "logistic")
    assert cv.batch_auroc(hc, "covbat", hp.SEED, "logistic") != cv.batch_auroc(hc, "combat", hp.SEED, "logistic")
    assert cv.PERCENT_VAR == 0.95 and cv.SCORE_EB is False and cv.F == hp.FEATURES and cv.N_PERM == {"all": 500, "controls": 1000}
    assert cv.DETECT_FLOOR == 0.04 and cv.NO_EFFECT_RANGE == {"logistic": (-0.03, 0.03), "forest": (-0.03, 0.03)} and cv.MIN_SHARE == 1 / 3


def test_the_synthetic_sample_has_the_published_batch_sizes():
    d = cv.synthetic("none")[0]
    fr, pd_ = cv.frames(d)
    assert len(fr["controls"]) == 215 and len(pd_) == 908 and len(fr["all"]) == 1123 and fr["all"]["batch"].nunique() == 9
    assert sorted(fr["controls"]["batch"].value_counts()) == sorted(cv.HC_PER_BATCH)
    assert sorted(fr["all"]["batch"].value_counts()) == sorted(h + p for h, p in zip(cv.HC_PER_BATCH, cv.PD_PER_BATCH))


def test_permutations_are_the_baseline_s_for_controls_and_keep_each_batch_s_hc_and_pd_counts(fr):
    hc, both = fr["controls"], fr["all"]
    assert list(cv.permuted(hc, 4)) == list(pm.permuted(hc["batch"].to_numpy(), 4)) and list(cv.permuted(hc, -1)) == list(hc["batch"])
    lab = cv.permuted(both, 4)
    assert list(lab) == list(cv.permuted(both, 4)) and list(lab) != list(both["batch"]) and list(cv.permuted(both, 5)) != list(lab)
    assert pd.crosstab(lab, both["dx"].to_numpy()).to_dict() == pd.crosstab(both["batch"].to_numpy(), both["dx"].to_numpy()).to_dict()
    assert list(cv.permuted(both, -1)) == list(both["batch"])


def test_synthetic_kinds_share_everything_but_the_extra_batch_effect():
    none, scores, shape = (cv.synthetic(k, s, seed=4, n_hc=120, n_pd=60)[0] for k, s in (("none", None), ("scores", 0.5), ("shape", 0.2)))
    same = ["PATNO", "dx", "batch", "age", "sex", "eTIV"]
    assert none[same].equals(scores[same]) and none[same].equals(shape[same]) and none["batch"].nunique() == 9
    assert not np.allclose(none[cv.F], scores[cv.F]) and not np.allclose(none[cv.F], shape[cv.F])
    assert set(none["dx"]) == {"HC", "PD"} and len(none) == 180 and np.isfinite(none[cv.F].to_numpy()).all()
    assert cv.synthetic("scores", seed=4, n_hc=120, n_pd=60)[1]["strength"] == cv.STRENGTH["scores"] == 0.3
    with pytest.raises(ValueError):
        cv.synthetic("other")
    # the volumes vary together: the leading shared component holds far more than 1/91 of the variance
    assert cv.harmonise(pm.controls(none), "covbat")[1]["explained"][0] > 0.08


def test_put_back_inverts_each_method_and_makes_the_effects_follow_the_label(fr, prepared):
    for s in cv.SAMPLES:
        prep, err = prepared[s]
        assert max(err.values()) < 1e-9 and set(err) == set(cv.METHODS)
    hc = fr["controls"]
    harm, model = prepared["controls"][0]["covbat"]
    assert 1 < model["n_pc"] < len(cv.F)
    lab = cv.permuted(hc, 0)
    moved = cv.world(hc, prepared["controls"][0], "covbat", "model", lab)
    assert list(moved["batch"]) == list(lab) and moved["PATNO"].equals(hc["PATNO"])
    got, want = moved.groupby("batch")[cv.F].mean() - moved[cv.F].mean(), hc.groupby("batch")[cv.F].mean() - hc[cv.F].mean()
    assert np.corrcoef(got.to_numpy().ravel(), want.to_numpy().ravel())[0, 1] > 0.5
    # the scores' variances follow the label too: refitting on the moved rows finds the fitted score scales again
    refit = cv.harmonise(moved, "covbat")[1]
    k = min(5, model["n_pc"], refit["n_pc"])
    assert np.corrcoef(np.log(model["score_delta"][:, :k]).ravel(), np.log(refit["score_delta"][:, :k]).ravel())[0, 1] > 0.3
    assert cv.world(hc, prepared["controls"][0], "covbat", "labels", lab)[cv.F].equals(hc[cv.F])


def test_one_permutation_is_deterministic_and_the_identity_gives_the_observed_statistic(fr, prepared):
    hc, prep = fr["controls"], prepared["controls"][0]
    cfg = [("covbat", "labels", "logistic"), *LOGISTIC]
    r1, r2 = (cv.one_permutation(0, hc, prep, cfg, repeats=1) for _ in range(2))
    assert [r1[cv.key(*c)] for c in cfg] == [r2[cv.key(*c)] for c in cfg] and r1["perm"] == 0
    assert all(0 < r1[cv.key(*c)] < 1 for c in cfg)
    assert cv.one_permutation(1, hc, prep, cfg, repeats=1)["covbat_model_logistic"] != r1["covbat_model_logistic"]
    true = cv.one_permutation(-1, hc, prep, cfg, repeats=1)
    assert true["covbat_labels_logistic"] == pytest.approx(true["covbat_model_logistic"], abs=1e-9)
    assert true["covbat_labels_logistic"] == pytest.approx(cv.batch_auroc(hc, "covbat", hp.SEED, "logistic"), abs=1e-12)
    assert true["combat_model_logistic"] == pytest.approx(hp.batch_auroc(hc, "harmonised", hp.SEED, "logistic"), abs=1e-9)


def _null(combat, covbat, p=0.002):
    """Null summaries of the primary sample with the given excess per method: (logistic, forest)."""
    return {"all": {cv.key(m, "model", c): {"excess": e, "p_upper": p} for m, by in (("combat", combat), ("covbat", covbat))
                    for c, e in zip(("logistic", "forest"), by)}}


def _bio(age=0.01, gap=0.02):
    return {"age_effect": {s: {"relative_difference": age} for s in hp.AGE_SET}, "pd_hc_d": {"max_abs_protected_minus_within_batch": gap}}


RANGE = {"logistic": (-0.02, 0.02), "forest": (-0.03, 0.03)}


def test_reading_separates_reduction_no_benefit_nothing_to_remove_and_harm():
    read = lambda null, bio=None: cv.reading(null, bio or _bio(), floor=0.05, no_effect=RANGE)
    ok = read(_null((0.01, 0.12), (0.01, 0.06)))
    assert ok["outcome"] == "reduces the residual batch signal" and all(ok["gates"].values())
    assert ok["reduction"]["forest"] == pytest.approx(0.06) and ok["share_removed_forest"] == pytest.approx(0.5)
    # a reduction inside what is seen when CovBat can remove nothing, or under a third of the excess: no benefit shown
    assert read(_null((0.01, 0.12), (0.01, 0.09)))["outcome"] == "no benefit shown"
    small = read(_null((0.01, 0.12), (0.01, 0.085)))
    assert small["outcome"] == "no benefit shown" and small["reduction"]["forest"] > RANGE["forest"][1] and small["share_removed_forest"] < 1 / 3
    # no signal after ComBat (large p, or an excess under the floor): nothing to remove, whatever the reduction
    assert read(_null((0.01, 0.12), (0.01, 0.06), p=0.2))["outcome"] == "nothing to remove"
    assert read(_null((0.0, 0.05), (0.0, 0.0)))["outcome"] == "nothing to remove"
    # harm: CovBat adds batch signal for either classifier, or loses the age effect or the PD - HC differences
    for harmful in (read(_null((0.01, 0.12), (0.01, 0.16))), read(_null((0.01, 0.12), (0.04, 0.06))),
                    read(_null((0.01, 0.12), (0.01, 0.06)), _bio(age=hp.GATE_AGE_REL + 0.001)),
                    read(_null((0.01, 0.12), (0.01, 0.06)), _bio(gap=hp.GATE_D + 0.001)), read(_null((0.0, 0.0), (0.0, 0.04)))):
        assert harmful["outcome"] == "harm"
    assert read(_null((0.01, 0.12), (0.01, 0.06)), _bio(age=hp.GATE_AGE_REL, gap=hp.GATE_D))["outcome"] == "reduces the residual batch signal"
    assert ok["min_share"] == pytest.approx(1 / 3) and ok["alpha"] == 0.05 and ok["detect_floor"] == 0.05


def test_biology_with_combat_is_the_frozen_test_s_gates_2_and_3():
    d, flow = cv.synthetic("scores", 0.4, seed=2, n_hc=200, n_pd=400)
    frozen = hp.analyse(d, flow, repeats=1)
    fr, pd_ = cv.frames(d)
    mine = cv.biology(fr["controls"], pd_, "combat")
    for s in hp.AGE_SET:
        assert mine["age_effect"][s]["beta_per_decade_harmonised"] == pytest.approx(frozen["age_effect"][s]["beta_per_decade_harmonised"], rel=1e-12)
        assert mine["age_effect"][s]["relative_difference"] == pytest.approx(frozen["age_effect"][s]["relative_difference"], rel=1e-9)
    assert mine["pd_hc_d"]["max_abs_protected_minus_within_batch"] == pytest.approx(frozen["pd_hc_d"]["max_abs_protected_minus_within_batch"], rel=1e-9)
    assert mine["n_pc"] == {"controls": None, "hc_and_pd_protected": None}
    cov = cv.biology(fr["controls"], pd_, "covbat")
    assert cov["n_pc"]["controls"] > 1 and cov["n_pc"]["hc_and_pd_protected"] > 1 and len(cov["explained_first_10"]) == 10
    assert max(v["relative_difference"] for v in cov["age_effect"].values()) < 0.10 and cov["pd_hc_d"]["max_abs_protected_minus_within_batch"] < 0.10
    assert set(cov["pd_hc_d"]["per_feature"]) == set(cv.F)


def test_held_out_summary_describes_what_the_score_step_changes(fr):
    h = cv.held_out(fr["controls"], repeats=1)
    assert 1 < h["n_pc_in_training_folds"]["min"] <= h["n_pc_in_training_folds"]["max"] < len(cv.F)
    assert 0 < h["correlation_with_combat"]["min"] <= h["correlation_with_combat"]["median"] < 1
    assert h["variance_ratio_to_combat"]["min"] <= h["variance_ratio_to_combat"]["median"] <= h["variance_ratio_to_combat"]["max"]
    assert h["correlation_with_combat"]["feature_at_min"] in cv.F


def test_run_permutations_appends_keeps_finished_rows_and_refuses_another_layout(fr, prepared, tmp_path):
    hc, prep = fr["controls"], prepared["controls"][0]
    cfg = [("covbat", "model", "logistic")]
    table = tmp_path / "covbat_permutations_controls.csv"
    a = cv.run_permutations(hc, prep, 2, table, cfg, repeats=1)
    first = table.read_text().splitlines()
    b = cv.run_permutations(hc, prep, 3, table, cfg, repeats=1)
    assert list(a["perm"]) == [0, 1] and list(b["perm"]) == [0, 1, 2] and table.read_text().splitlines()[:3] == first
    whole = table.read_text().splitlines()
    table.write_text("\n".join(whole[:3]) + "\n" + whole[3][:7] + "\n")              # the last row cut short by an interruption
    c = cv.run_permutations(hc, prep, 3, table, cfg, repeats=1)
    assert c.drop(columns="seconds").equals(b.drop(columns="seconds"))
    with pytest.raises(SystemExit):
        cv.run_permutations(hc, prep, 3, table, [("covbat", "labels", "logistic")], repeats=1)


def test_analyse_stops_when_combat_or_the_baseline_is_not_the_reference(tmp_path, monkeypatch):
    d, flow = cv.synthetic("scores", 0.4, seed=2, n_hc=170, n_pd=200)
    monkeypatch.setattr(cv, "CLASSIFIERS", ("logistic",))
    monkeypatch.setattr(cv, "COMBAT_EXCESS", {"logistic": 0.016})
    cfg = {"all": LOGISTIC, "controls": [("covbat", "model", "logistic")]}
    kw = dict(repeats=1, n_perm={"all": 2, "controls": 2}, configs=cfg)
    frozen = hp.analyse(d, flow, repeats=1)
    good_base = {"null": {"model_harmonised_logistic": {"excess": 0.0164}}}
    bad = json.loads(json.dumps(frozen, default=str))
    bad["batch_auroc"]["harmonised_logistic"]["mean"] += 0.01
    with pytest.raises(SystemExit, match="reference"):
        cv.analyse(d, flow, tmp_path, "", bad, good_base, **kw)
    with pytest.raises(SystemExit, match="baseline"):
        cv.analyse(d, flow, tmp_path, "", frozen, {"null": {"model_harmonised_logistic": {"excess": 0.05}}}, **kw)
    assert not list(tmp_path.glob("*.csv"))
    res = cv.analyse(d, flow, tmp_path, "", frozen, good_base, **kw)
    assert res["checks"]["combat_minus_reference_max_abs"] < 1e-9 and "reading" not in res            # the forest was left out
    assert max(max(res["checks"][f"round_trip_max_relative_error_{s}"].values()) for s in cv.SAMPLES) < 1e-9
    assert res["null"]["all"]["covbat_model_logistic"]["n_perm"] == 2 and res["null"]["controls"]["covbat_model_logistic"]["n_perm"] == 2
    assert res["flow"]["controls"] == len(pm.controls(d)) and res["flow"]["percent_var"] == 0.95
    assert {p.name for p in tmp_path.glob("*.csv")} == {"covbat_permutations_all.csv", "covbat_permutations_controls.csv"}


def test_calibration_reports_excess_and_reduction_per_synthetic_set(tmp_path):
    cal = cv.calibrate("none", None, [1001], 1, tmp_path, sample="controls", repeats=1)
    assert list(cal["seed"]) == [1001] and (tmp_path / "calibration_controls_none_0.0.csv").exists() and (tmp_path / "calibration_controls_none_0.0_raw.csv").exists()
    assert {f"excess_{m}_{c}" for m in cv.METHODS for c in cv.CLASSIFIERS} | {f"reduction_{c}" for c in cv.CLASSIFIERS} <= set(cal.columns)
    row = cal.iloc[0]
    assert row["reduction_forest"] == pytest.approx(row["excess_combat_forest"] - row["excess_covbat_forest"])
    assert cal.filter(like="observed_").iloc[0].between(0.2, 0.8).all() and cal.filter(like="p_").iloc[0].isin([0.5, 1.0]).all()


def test_synthetic_dry_run_end_to_end_with_parallel_workers(tmp_path):
    res = cv.main(["--synthetic", "--n-perm", "2", "--repeats", "1", "--workers", "2", "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "synthetic_covbat_result.json").read_text())
    assert saved["reading"]["outcome"] == res["reading"]["outcome"] in ("reduces the residual batch signal", "no benefit shown", "nothing to remove", "harm")
    assert {s: set(saved["null"][s]) for s in cv.SAMPLES} == {s: {cv.key(*c) for c in cv.CONFIGS[s]} for s in cv.SAMPLES}
    assert all(len(pd.read_csv(tmp_path / f"synthetic_covbat_permutations_{s}.csv")) == 2 for s in cv.SAMPLES)
    assert set(saved["batch_auroc"]["all"]) == set(saved["batch_auroc"]["controls"]) == {f"{m}_{c}" for m in cv.METHODS for c in cv.CLASSIFIERS}
    assert saved["flow"]["pd"] > saved["flow"]["controls"] and set(saved["held_out"]) == set(cv.SAMPLES)
    with pytest.raises(SystemExit, match="required"):
        cv.main(["--out", str(tmp_path)])
