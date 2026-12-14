"""Pooling test (scripts/analyse_pooling_open.py) on fully synthetic data: no real value, label or identifier."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
spec = importlib.util.spec_from_file_location("analyse_pooling_open", SCRIPTS / "analyse_pooling_open.py")
po = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = po
spec.loader.exec_module(po)
hp, pm = po.hp, po.pm


@pytest.fixture(scope="module")
def small():
    d, _ = po.synthetic(seed=3, scale=0.35)                   # every batch keeps at least 10 controls
    return d, pm.controls(d)


def test_synthetic_sample_has_the_planned_shape_and_no_identifier():
    d, flow = po.synthetic()
    hc = pm.controls(d)
    assert flow["synthetic"] and list(d.columns) == po.COLUMNS and len(hp.FEATURES) == 91
    assert hc.groupby("cohort").size().to_dict() == {"IXI": 274, "PPMI": 215, "ds000245": 15, "ds005892": 22}
    assert hc["batch"].nunique() == 14 and int(d["dx"].eq("PD").sum()) == 971 and not d[d["cohort"].eq("IXI")]["dx"].eq("PD").any()
    assert d.loc[d["cohort"].ne("PPMI"), "age"].min() >= po.OUTSIDE_AGE_MIN and d.loc[d["cohort"].eq("PPMI"), "age"].min() < 50
    assert po.cohort_of(hc)["IXI|HH"] == "IXI" and po.cohort_of(hc)["GE|PPMI2|3.0T"] == "PPMI"
    assert set(po.Z_FEATURES) <= set(hp.FEATURES) and len(po.Z_FEATURES) == 15


def test_fold_scores_give_the_frozen_batch_statistic_exactly(small):
    _, hc = small
    s = po.fold_scores(hc, hp.SEED, ("harmonised", "raw", "covariates"))
    for mode, clf in (("harmonised", "logistic"), ("harmonised", "forest"), ("raw", "logistic"), ("raw", "forest"), ("covariates", "logistic")):
        assert s[f"{mode}_batch_{clf}"] == hp.batch_auroc(hc, mode, hp.SEED, clf)
    assert "covariates_batch_forest" not in s and all(0 <= v <= 1 for v in s.values())
    assert s["raw_cohort_logistic"] > 0.9 and s["raw_batch_logistic"] > 0.9           # the planted effects are there before ComBat
    assert s["harmonised_cohort_logistic"] < 0.75 and s["harmonised_batch_logistic"] < 0.75
    mean, runs = po.statistic(hc, 2)
    assert len(runs) == 2 and runs[0] == po.fold_scores(hc, hp.SEED) and mean["harmonised_batch_forest"] == np.mean([r["harmonised_batch_forest"] for r in runs])


def test_cohort_classifiers_see_only_the_age_range_every_cohort_has(small):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    _, hc = small
    old, c = po.shared_age(hc), (hc["cohort"].to_numpy() != "PPMI").astype(int)
    assert 3 < (~old).sum() < len(hc) and not c[~old].any()   # the younger controls are all PPMI's
    p = np.zeros(len(hc))
    for tr, te in StratifiedKFold(hp.FOLDS, shuffle=True, random_state=hp.SEED).split(hc, hc["batch"].to_numpy()):
        Xa, Xb = hp._resid(hc.iloc[tr], hc.iloc[te], hp.FEATURES)
        p[te[old[te]]] = po._classifier("logistic", hp.SEED).fit(Xa[old[tr]], c[tr][old[tr]]).predict_proba(Xb[old[te]])[:, 1]
    assert po.fold_scores(hc, hp.SEED, ("raw",))["raw_cohort_logistic"] == roc_auc_score(c[old], p[old])


def test_permutation_within_strata_keeps_every_stratum_s_labels(small):
    _, hc = small
    lab, g = hc["batch"].to_numpy(), po.strata(hc)
    assert set(np.unique(g)) <= set(range(8)) and (g[hc["age"].to_numpy() < 50] < 2).all()
    p = po.permuted(lab, 5, g)
    table = lambda v: pd.crosstab(g, v)
    assert table(p).equals(table(lab)) and (p != lab).mean() > 0.5
    assert (po.permuted(lab, 5, g) == p).all() and (po.permuted(lab, 6, g) != p).any() and po.permuted(lab, -1, g) is lab
    free = po.permuted(lab, 5)
    assert sorted(free) == sorted(lab) and not table(free).equals(table(lab))
    under50 = hc["age"].to_numpy() < 50                       # only PPMI has them, and the reference keeps it so
    cohorts = po.cohort_of(hc)
    assert under50.sum() > 3 and {cohorts[b] for b in p[under50]} == {"PPMI"}


def test_model_world_with_the_true_labels_is_the_data_itself(small):
    _, hc = small
    harm, inv, err = pm.prepare(hc)
    assert err < 1e-9
    row = po.one_permutation(-1, "strata", hc, harm, inv, po.cohort_of(hc), repeats=1)
    obs = po.fold_scores(hc, hp.SEED)
    assert all(abs(row[k] - obs[f"harmonised_{k}"]) < 1e-6 for k in po.STATS) and row["perm"] == -1
    moved = po.one_permutation(0, "strata", hc, harm, inv, po.cohort_of(hc), repeats=1)
    assert any(abs(moved[k] - row[k]) > 1e-3 for k in po.STATS)


def test_run_permutations_resumes_without_changing_a_value(small, tmp_path):
    _, hc = small
    harm, inv, _ = pm.prepare(hc)
    t = tmp_path / "p.csv"
    first = po.run_permutations(hc, harm, inv, "free", 2, t, repeats=1)
    text = t.read_text()
    t.write_text(text + "2,0.5,0.5")                          # a row cut short by an interruption
    again = po.run_permutations(hc, harm, inv, "free", 3, t, repeats=1)
    assert list(again["perm"]) == [0, 1, 2] and again.iloc[:2].equals(first) and t.read_text().startswith(text)
    t.write_text("perm,other\n")
    with pytest.raises(SystemExit):
        po.run_permutations(hc, harm, inv, "free", 1, t, repeats=1)


def _null(excess, p=0.5, observed=0.5):
    return {k: {"excess": excess.get(k, 0.0), "p_upper": p, "observed": observed if k in excess or not excess else 0.5} for k in po.STATS}


def test_reading_separates_the_three_outcomes():
    ok, gap = {"gates": {"age_effect": True, "no_inflation": False}}, {"max_abs_protected_minus_within_batch": 0.10}
    r = po.reading(_null({}), ok, gap)                        # gate 3 is read from the spline-age gap, not the frozen gate's
    assert r["outcome"] == "validated" and all(r["gates"].values()) and not any(r["signal_detected"].values())
    r = po.reading(_null({"cohort_forest": 0.11}), ok, gap)
    assert r["outcome"] == "validated for location and scale only" and not r["gates"]["cohort"] and r["gates"]["batch"]
    assert po.reading(_null({"batch_forest": 0.2, "cohort_forest": 0.2}), ok, gap)["outcome"] == "validated for location and scale only"
    assert po.reading(_null({"cohort_logistic": 0.11}), ok, gap)["outcome"] == "not validated"
    assert po.reading(_null({"batch_logistic": 0.11}), ok, gap)["outcome"] == "not validated"
    assert po.reading(_null({}), {"gates": {"age_effect": False, "no_inflation": True}}, gap)["outcome"] == "not validated"
    r = po.reading(_null({}), {"gates": {"age_effect": True, "no_inflation": True}}, {"max_abs_protected_minus_within_batch": 0.101})
    assert r["outcome"] == "not validated" and not r["gates"]["no_inflation"]
    assert po.reading(_null({"batch_forest": 0.10}, observed=0.60), ok, gap)["gates"]["batch"]      # the allowance and the bar themselves hold
    r = po.reading(_null({"batch_forest": 0.02}, observed=0.61), ok, gap)                  # a high chance level earns no room above the bar
    assert not r["gates"]["batch"] and r["outcome"] == "validated for location and scale only"
    assert r["bar"] == {"batch": hp.GATE_AUROC, "cohort": 0.65} and hp.GATE_AUROC == 0.60
    assert po.reading(_null({"batch_logistic": -0.01}, observed=0.61), ok, gap)["outcome"] == "not validated"
    assert po.reading(_null({"cohort_forest": 0.09}, observed=0.65), ok, gap)["outcome"] == "validated"       # the cohort's bar is 0.65
    assert po.reading(_null({"cohort_forest": 0.09}, observed=0.66), ok, gap)["outcome"] == "validated for location and scale only"
    assert po.reading(_null({"cohort_logistic": -0.01}, observed=0.66), ok, gap)["outcome"] == "not validated"
    assert po.DETECT_FLOOR == {"batch_logistic": 0.03, "batch_forest": 0.03, "cohort_logistic": 0.03, "cohort_forest": 0.05}
    floor = po.DETECT_FLOOR["batch_forest"]
    assert po.reading(_null({"batch_forest": floor + 0.01}, p=0.01), ok, gap)["signal_detected"]["batch_forest"]
    assert not po.reading(_null({"batch_forest": floor + 0.01}, p=0.2), ok, gap)["signal_detected"]["batch_forest"]
    assert not po.reading(_null({"batch_forest": floor - 0.01}, p=0.01), ok, gap)["signal_detected"]["batch_forest"]


def test_group_differences_use_the_harmonisation_s_age_term():
    d, _ = po.synthetic(seed=2001, kind="curved")             # a strongly curved age effect; no inflation is built in
    g = po.group_differences(d)
    assert g["age_term"] == "bs(age, df=4)" and len(g["per_feature"]) == 91 and g["feature_at_max"] in hp.FEATURES
    assert g["max_abs_protected_minus_within_batch"] < 0.05 and g["median_abs_gap"] < 0.02
    assert 0.10 < g["median_abs_d"]["within_batch_raw"] < 0.20          # the planted difference, 0.15 SD
    hc = pm.controls(d)                                       # the frozen gate's straight line for age, on the same rows
    both = pd.concat([hc, d[d["dx"].eq("PD")]], ignore_index=True)
    prot, _ = po.combat(both.assign(pd=both["dx"].eq("PD").astype(int)), hp.FEATURES, "batch", hp.COVARS, label="pd")
    line = [b[1] / s for b, s in (hp._ols(t[hp.FEATURES].to_numpy(float), hp._design(t, fe, group=True)) for t, fe in ((both, True), (prot, False)))]
    assert np.abs(line[1] - line[0]).max() > 2 * g["max_abs_protected_minus_within_batch"]
    assert np.abs(line[1] - line[0]).max() > 0.08             # it would read as inflation where there is none


def test_norms_fitted_on_ppmi_fit_outside_controls_only_after_harmonisation(small):
    _, hc = small
    n = po.norm_transfer(hc)
    raw, harm = n["raw"]["cohort"], n["harmonised"]["cohort"]
    assert sum(v["n"] for v in raw.values()) == len(hc) and set(raw) == {"PPMI", "IXI", "ds000245", "ds005892"}
    assert raw["IXI"]["mean_z_abs_median"] > 0.4 and harm["IXI"]["mean_z_abs_median"] < 0.3
    assert harm["PPMI"]["mean_z_abs_median"] < 0.25 and 0.7 < harm["IXI"]["sd_z_median"] < 1.4
    assert set(n["harmonised"]["batch"]) == set(hc["batch"]) and len(raw["IXI"]["mean_z"]) == 15


def _fake_run(tmp_path, ds, subs, part):
    """A fake BIDS folder and the work folder PIE would leave for it (every value synthetic)."""
    from pie.imaging.cohorts import subject_key

    root, work = tmp_path / "data" / ds, tmp_path / "work" / ds
    work.mkdir(parents=True)
    for s in subs:
        (root / f"sub-{s}" / "anat").mkdir(parents=True)
        (root / f"sub-{s}" / "anat" / f"sub-{s}_T1w.nii.gz").write_bytes(b"fake")
    ids = [f"B{i:010d}" for i in range(len(subs))]
    pd.DataFrame({"image_id": ids, "participant_id": subs, "patno": [subject_key(f"BIDS:{ds}", s) for s in subs]}).to_csv(work / "sessions.csv", index=False)
    rng = np.random.default_rng(len(ds))
    idps = pd.DataFrame(1000 * (6 + rng.normal(size=(len(subs), len(hp.FEATURES)))), columns=hp.FEATURES)
    idps.assign(IMAGEID=ids, BrainSegVol=1.1e6, eTIV=1.5e6, Manufacturer="Siemens", MagneticFieldStrength=3.0).to_csv(work / "fastsurfer_idps.csv", index=False)
    part.to_csv(root / "participants.tsv", sep="\t", index=False)
    return work


def test_outside_reads_the_work_dirs_and_applies_the_age_rule(tmp_path):
    ixi = ["IXI901", "IXI902", "IXI903", "IXI904", "IXI905"]
    w = _fake_run(tmp_path, "ixi", ixi, pd.DataFrame({"participant_id": [f"sub-{s}" for s in ixi], "age": [49.9, 50.0, 63.2, 70.1, 80.0],
                                                     "sex": list("MFFMF"), "group": "control", "site": ["Guys", "Guys", "HH", "IOP", "HH"]}))
    t = pd.read_csv(w / "fastsurfer_idps.csv")
    t.loc[4, "eTIV"] = np.nan                                 # no eTIV: not a complete row
    t.loc[3, "vol_ctx_lh_insula"] = np.nan                    # a volume missing: not usable
    t.to_csv(w / "fastsurfer_idps.csv", index=False)
    a = ["CTL01", "CTL02", "ODN01", "ODP01"]
    _fake_run(tmp_path, "ds000245", a, pd.DataFrame({"participant_id": [f"sub-{s}" for s in a], "Age": [55, 48, 66, 71], "Gender": list("MFMF")}))
    b = ["MJF901", "MJF902", "MJF903"]
    _fake_run(tmp_path, "ds005892", b, pd.DataFrame({"participant_id": [f"sub-{s}" for s in b], "group": ["Control", "PD-MCI", "Other"],
                                                     "age": [61, 72, 65], "sex": list("FMF")}))
    src = {ds: (tmp_path / "data", tmp_path / "work") for ds in ("ds000245", "ds005892", "ixi")}
    d, flow = po.outside(src)
    assert list(d.columns) == po.COLUMNS and len(d) == 2 + 3 + 2
    assert flow["ixi"]["complete_with_group_age_sex"] == 4 and flow["ixi"]["aged_50_or_more"] == 3 and flow["ixi"]["with_all_volumes"] == 2
    assert flow["ixi"]["used_by_batch"] == {"IXI|Guys": 1, "IXI|HH": 1} and flow["ixi"]["used_by_group"] == {"HC": 2}
    assert flow["ds000245"]["used_by_group"] == {"PD": 2, "HC": 1} and flow["ds000245"]["aged_50_or_more"] == 3
    assert flow["ds005892"]["complete_with_group_age_sex"] == 2 and flow["ds005892"]["used_by_group"] == {"HC": 1, "PD": 1}
    assert d.groupby("cohort")["batch"].agg(lambda s: sorted(set(s))).to_dict() == {"IXI": ["IXI|Guys", "IXI|HH"], "ds000245": ["ds000245"],
                                                                                    "ds005892": ["ds005892"]}
    assert d["age"].min() >= 50 and set(d["sex"]) == {0.0, 1.0} and np.isfinite(d[hp.FEATURES].to_numpy(float)).all()


def test_dry_run_writes_every_part_and_a_real_run_is_refused_twice(tmp_path, capsys):
    res = po.main(["--synthetic", "--seed", "3", "--scale", "0.35", "--n-perm", "2", "--repeats", "1", "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "synthetic_pooling_result.json").read_text())
    assert set(saved) == {"flow", "checks", "frozen_test", "observed", "null", "seconds_per_permutation_median", "pd_hc_spline_age", "reading",
                          "norms"}
    assert saved["reading"]["gates"]["no_inflation"] == (saved["pd_hc_spline_age"]["max_abs_protected_minus_within_batch"] <= hp.GATE_D)
    assert saved["flow"]["synthetic"] and saved["flow"]["batches"] == 14 and saved["flow"]["n_perm"] == {"strata": 2, "free": 2}
    assert saved["checks"]["batch_scores_minus_frozen_max_abs"] == 0 and saved["checks"]["round_trip_max_relative_error"] < 1e-9
    assert set(saved["null"]) == {"strata", "free"} and set(saved["null"]["strata"]) == set(po.STATS)
    assert res["reading"]["outcome"] in ("validated", "validated for location and scale only", "not validated")
    assert set(saved["frozen_test"]["gates"]) == {"batch_auroc", "age_effect", "no_inflation"} and len(saved["frozen_test"]["pd_hc_d"]["per_feature"]) == 91
    assert "synthetic dry run" in capsys.readouterr().out and len(pd.read_csv(tmp_path / "synthetic_permutations_strata.csv")) == 2
    with pytest.raises(SystemExit, match="needs"):
        po.main(["--out", str(tmp_path)])
    (tmp_path / po.RESULT).write_text("{}")
    with pytest.raises(SystemExit, match="runs once"):
        po.main(["--derived", "d", "--ppmi", "p", "--bids-data", "b", "--bids-work", "w", "--ixi-data", "i", "--ixi-work", "x", "--out", str(tmp_path)])
