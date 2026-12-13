"""Permutation baseline for gate 1 (scripts/analyse_harmonisation_permutation.py) on fully synthetic data."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))                   # worker processes import the script by module name
spec = importlib.util.spec_from_file_location("analyse_harmonisation_permutation", SCRIPTS / "analyse_harmonisation_permutation.py")
pm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pm
spec.loader.exec_module(pm)

LOGISTIC = [(n, m, "logistic") for n in pm.NULLS for m in ("harmonised", "raw")]


@pytest.fixture(scope="module")
def hc():
    d, _ = pm.hp.synthetic(n_hc=170, n_pd=0, seed=3)
    return pm.controls(d)


@pytest.fixture(scope="module")
def prepared(hc):
    return pm.prepare(hc)


def test_controls_drops_small_batches_and_keeps_the_frozen_order():
    d, _ = pm.hp.synthetic(n_hc=170, n_pd=40, seed=3)
    d.loc[d.index[d["dx"].eq("HC") & d["batch"].eq("GE|PPMI1|3.0T")][4:], "dx"] = "PD"        # leave 4 controls in one batch
    hc = pm.controls(d)
    n = d[d["dx"].eq("HC")]["batch"].value_counts()
    assert "GE|PPMI1|3.0T" not in set(hc["batch"]) and hc["batch"].value_counts().min() >= pm.hp.MIN_HC
    assert set(hc["batch"]) == set(n[n >= pm.hp.MIN_HC].index) and hc["dx"].eq("HC").all()
    assert list(hc.index) == list(range(len(hc))) and hc["PATNO"].is_monotonic_increasing


def test_inverse_model_puts_the_fitted_batch_effects_back(hc, prepared):
    harm, inv, err = prepared
    assert err < 1e-9                                                   # true labels: the volumes come back
    f = pm.hp.FEATURES
    raw_means = hc.groupby("batch")[f].mean()
    assert np.abs(harm.groupby("batch")[f].mean() - harm[f].mean()).to_numpy().max() < 0.5 * np.abs(raw_means - hc[f].mean()).to_numpy().max()
    lab = pm.permuted(hc["batch"].to_numpy(), 0)
    moved = pm.combat_apply(inv, harm.assign(batch=lab))
    assert list(moved["batch"]) == list(lab) and moved["PATNO"].equals(hc["PATNO"])
    got, want = moved.groupby("batch")[f].mean() - moved[f].mean(), raw_means - hc[f].mean()
    # each batch's effect follows its label (not 1: both sides carry the sampling noise of batches of about a dozen)
    assert np.corrcoef(got.to_numpy().ravel(), want.to_numpy().ravel())[0, 1] > 0.5
    shuffled = harm.assign(batch=lab).groupby("batch")[f].mean() - harm[f].mean()                 # without the effects: nothing
    assert abs(np.corrcoef(shuffled.to_numpy().ravel(), want.to_numpy().ravel())[0, 1]) < 0.25


def test_permutations_keep_batch_sizes_and_are_fixed_by_their_index(hc):
    lab = hc["batch"].to_numpy()
    a, b = pm.permuted(lab, 5), pm.permuted(lab, 5)
    assert list(a) == list(b) and list(a) != list(lab) and list(pm.permuted(lab, 6)) != list(a)
    assert pd.Series(a).value_counts().to_dict() == pd.Series(lab).value_counts().to_dict()
    assert pm.permuted(lab, -1) is not None and list(pm.permuted(lab, -1)) == list(lab)


def test_one_permutation_is_deterministic_and_the_two_worlds_differ_where_they_should(hc, prepared):
    harm, inv, _ = prepared
    r1 = pm.one_permutation(0, hc, harm, inv, LOGISTIC, repeats=1)
    r2 = pm.one_permutation(0, hc, harm, inv, LOGISTIC, repeats=1)
    keys = [pm.key(*c) for c in LOGISTIC]
    assert [r1[k] for k in keys] == [r2[k] for k in keys] and r1["perm"] == 0
    assert r1["model_raw_logistic"] > 0.9            # batch effects exist in the model world before harmonisation
    assert r1["labels_raw_logistic"] < 0.65          # and nothing follows the label when only the labels are permuted
    assert r1["model_harmonised_logistic"] < 0.65    # ComBat removes effects of its own form
    assert pm.statistic(hc, "raw", "logistic", 1) > 0.9


def test_summarise_counts_the_null_values_at_or_beyond_the_observed():
    null = np.linspace(0.30, 0.50, 99)
    s = pm.summarise(0.45, null)
    assert s["n_perm"] == 99 and s["null_mean"] == pytest.approx(0.40) and s["excess"] == pytest.approx(0.05)
    assert s["p_upper"] == pytest.approx((1 + (null >= 0.45).sum()) / 100) and s["p_lower"] == pytest.approx((1 + (null <= 0.45).sum()) / 100)
    assert pm.summarise(0.99, null)["p_upper"] == pytest.approx(0.01) and pm.summarise(0.1, null)["p_upper"] == 1.0
    assert s["null_p2_5"] < s["null_median"] < s["null_p97_5"] and s["null_min"] == 0.30 and s["null_max"] == 0.50


def _summary(model, labels=None, p=0.5):
    """Null summaries with the given excess per classifier in the model world (and the labels world)."""
    labels = labels or model
    p = p if isinstance(p, dict) else {c: p for c in pm.CLASSIFIERS}
    out = {pm.key("model", "harmonised", c): {"excess": model[c], "p_upper": p[c]} for c in pm.CLASSIFIERS}
    out.update({pm.key("labels", "harmonised", c): {"excess": labels[c], "p_upper": 0.001} for c in pm.CLASSIFIERS})
    return out


def test_reading_uses_the_model_world_and_needs_both_classifiers_within_the_allowance():
    ok = {"logistic": 0.02, "forest": 0.03}
    r = pm.reading(_summary(ok))
    assert r["verdict"] == "holds, no residual signal" and r["within_allowance"] == {"logistic": True, "forest": True}
    assert r["reference"] == "model" and r["signal_detected"] == {"logistic": False, "forest": False}
    assert pm.reading(_summary({**ok, "logistic": 0.10}))["verdict"] == "holds, no residual signal"   # the bar itself passes
    bad = pm.reading(_summary({**ok, "forest": 0.11}, p=0.001))
    assert bad["verdict"] == "does not hold" and bad["within_allowance"] == {"logistic": True, "forest": False}
    assert pm.reading(_summary({"logistic": -0.1, "forest": -0.2}, p=1.0))["verdict"] == "holds, no residual signal"
    assert pm.reading(_summary(ok, labels={"logistic": 0.3, "forest": 0.3}))["verdict"] == "holds, no residual signal"   # labels world: reported only


def test_a_residual_signal_needs_both_a_small_p_and_an_excess_above_the_synthetic_floor():
    lo, fo = pm.DETECT_FLOOR["logistic"], pm.DETECT_FLOOR["forest"]
    above = {"logistic": lo + 0.001, "forest": fo + 0.001}
    d = pm.reading(_summary(above, p={"logistic": 0.05, "forest": 0.051}))
    assert d["signal_detected"] == {"logistic": True, "forest": False} and d["verdict"] == "holds, residual signal detected"
    at = pm.reading(_summary({"logistic": lo, "forest": fo}, p=0.001))                       # at the floor: not above it
    assert at["signal_detected"] == {"logistic": False, "forest": False} and at["verdict"] == "holds, no residual signal"
    assert pm.reading(_summary(above, p=0.2))["verdict"] == "holds, no residual signal"      # above the floor, p too large
    over = pm.reading(_summary({"logistic": 0.2, "forest": 0.06}, p=0.001))
    assert over["verdict"] == "does not hold" and over["signal_detected"] == {"logistic": True, "forest": True}
    assert d["detect_floor"] == {"logistic": 0.0255, "forest": 0.0506} and d["allowance"] == 0.10 and d["alpha"] == 0.05


def test_run_permutations_appends_keeps_finished_rows_and_refuses_another_layout(hc, prepared, tmp_path):
    harm, inv, _ = prepared
    cfg = [("labels", "harmonised", "logistic"), ("model", "harmonised", "logistic")]
    table = tmp_path / "permutations.csv"
    a = pm.run_permutations(hc, harm, inv, 2, table, cfg, repeats=1)
    first = table.read_text().splitlines()
    b = pm.run_permutations(hc, harm, inv, 3, table, cfg, repeats=1)
    assert list(a["perm"]) == [0, 1] and list(b["perm"]) == [0, 1, 2]
    assert table.read_text().splitlines()[:3] == first and b.iloc[:2].drop(columns="seconds").equals(a.drop(columns="seconds"))
    assert b["labels_harmonised_logistic"].between(0, 1).all()
    whole = table.read_text().splitlines()
    table.write_text("\n".join(whole[:3]) + "\n" + whole[3][:9] + "\n")              # the last row cut short by an interruption
    c = pm.run_permutations(hc, harm, inv, 3, table, cfg, repeats=1)
    again = table.read_text().splitlines()
    assert c.drop(columns="seconds").equals(b.drop(columns="seconds")) and again[:3] == whole[:3] and len(again) == 4
    assert again[3].rsplit(",", 1)[0] == whole[3].rsplit(",", 1)[0]                   # the cut row came back with the same values
    assert [repr(v) for v in c["labels_harmonised_logistic"]] == [ln.split(",")[1] for ln in again[1:]]   # read exactly as written
    with pytest.raises(SystemExit):
        pm.run_permutations(hc, harm, inv, 3, table, LOGISTIC, repeats=1)


def test_analyse_stops_before_any_permutation_when_the_reference_is_not_reproduced(hc, tmp_path):
    cfg = [("labels", "raw", "logistic")]
    table = tmp_path / "permutations.csv"
    obs = pm.statistic(hc, "raw", "logistic", 1)
    with pytest.raises(SystemExit):
        pm.analyse(hc, 1, table, {"batch_auroc": {"raw_logistic": {"mean": obs + 0.01}}}, cfg, repeats=1)
    assert not table.exists()
    res = pm.analyse(hc, 2, table, {"batch_auroc": {"raw_logistic": {"mean": obs}}}, cfg, repeats=1)
    assert res["checks"]["observed_minus_reference_max_abs"] == 0 and res["null"]["labels_raw_logistic"]["n_perm"] == 2
    assert "reading" not in res and res["flow"]["controls"] == len(hc)


def test_calibration_reports_observed_minus_each_world_mean_on_synthetic_sets(tmp_path):
    cal = pm.calibrate([1001], 1, tmp_path, repeats=1)
    assert list(cal["seed"]) == [1001] and (tmp_path / "calibration.csv").exists() and (tmp_path / "calibration_seed1001.csv").exists()
    assert {f"excess_{pm.key(n, 'harmonised', c)}" for n in pm.NULLS for c in pm.CLASSIFIERS} <= set(cal.columns)
    assert cal.filter(like="observed_").iloc[0].between(0.3, 0.7).all()            # effects of ComBat's own form are removed


def test_synthetic_dry_run_end_to_end_with_parallel_workers(tmp_path):
    res = pm.main(["--synthetic", "--n-perm", "2", "--repeats", "1", "--workers", "2", "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "synthetic_permutation_result.json").read_text())
    assert saved["reading"]["verdict"] == res["reading"]["verdict"] == "holds, no residual signal"
    assert set(saved["null"]) == {pm.key(*c) for c in pm.CONFIGS}
    assert saved["reading"]["reference"] == "model"
    assert len(pd.read_csv(tmp_path / "synthetic_permutations.csv")) == 2 and saved["checks"]["round_trip_max_relative_error"] < 1e-9
    assert saved["observed"]["raw_logistic"] > 0.9 and saved["null"]["model_raw_forest"]["null_mean"] > 0.9
