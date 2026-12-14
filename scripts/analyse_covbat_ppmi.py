"""Pre-registered evaluation of CovBat on PPMI's own T1 batches (documentation/preregistration_covbat_ppmi.md).

After ComBat, a random forest still told the acquisition batch of a healthy control a little better than chance
(0.074 above the procedure's measured chance level; the logistic classifier did not). This script asks whether
CovBat (``pie.imaging.covbat``), which also equalises the batches' covariance along the pooled principal components,
reduces what the forest can tell, and whether it keeps what ComBat kept.

The statistic is gate 1's of the frozen harmonisation test with the harmonisation step swapped: the same 91 volumes,
folds, seeds and classifiers. Both frozen scripts are imported and not changed. Two samples:

    all       the primary one: every analysed participant (HC and PD in the batches with at least 10 HC). ComBat
              and CovBat are both scored, each against its own chance level: the mean of label permutations in a
              world where the batch effects are exactly of the form that method removes;
    controls  the frozen test's own sample, where ComBat's 0.074 was measured: CovBat only, reported.

    reduction  ComBat's excess minus CovBat's (forest, all participants): the benefit;
    gate 2     the controls' age effect of hippocampus, thalamus and lateral ventricles against the within-batch estimate;
    gate 3     PD - HC effect sizes with diagnosis protected against the within-batch estimate, all 91 volumes.

    PYTHONPATH=. python scripts/analyse_covbat_ppmi.py --derived D --ppmi P --reference <harmonisation_result.json> \
        --baseline <permutation_result.json> --out <dir> [--workers 16]
    PYTHONPATH=. python scripts/analyse_covbat_ppmi.py --synthetic --n-perm 16 --out <dir>          # every value fake
    PYTHONPATH=. python scripts/analyse_covbat_ppmi.py --calibrate 10 --kind none --n-perm 8 --out <dir>   # synthetic sets
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                 # one thread per process: the permutations run in parallel processes

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pie.imaging import covbat as cb  # noqa: E402
from pie.imaging import harmonize as hz  # noqa: E402

_spec = importlib.util.spec_from_file_location("analyse_harmonisation_permutation", Path(__file__).with_name("analyse_harmonisation_permutation.py"))
pm = importlib.util.module_from_spec(_spec)        # the frozen permutation baseline: controls, permutations, summaries
_spec.loader.exec_module(pm)
hp = pm.hp                                         # the frozen harmonisation test: loader, features, folds, seeds, gates 2 and 3

F = hp.FEATURES
PERCENT_VAR, SCORE_EB = 0.95, False                # CovBat as published: components holding 95 % of the variance, no shrinkage of scores
METHODS, CLASSIFIERS, SAMPLES = ("combat", "covbat"), pm.CLASSIFIERS, ("all", "controls")
N_PERM = {"all": 500, "controls": 1000}
CONFIGS = {"all": [(m, "model", c) for m in METHODS for c in CLASSIFIERS],                       # (method, world, classifier)
           "controls": [("covbat", w, c) for w in ("model", "labels") for c in CLASSIFIERS]}
COMBAT_EXCESS = {"logistic": 0.016, "forest": 0.074}    # what ComBat left in the controls (permutation baseline, 13 December 2026)
ALPHA = 0.05                                       # one-sided: is there a batch signal after ComBat to remove
# Fixed from the synthetic sets of the pre-registration (all participants; no real value went in).
# ComBat's forest excess counts as a signal only above DETECT_FLOOR: 20 sets with nothing to find gave at most 0.027.
# The reduction counts as CovBat's doing only above NO_EFFECT_RANGE's upper end, and as CovBat adding batch signal
# below its lower end: where CovBat could remove nothing (32 sets) it ran from -0.012 to +0.018, the lowest in any of
# the 44 sets was -0.020, and the smallest with a covariance signal of CovBat's own form (12 sets) was +0.058.
DETECT_FLOOR = 0.04
NO_EFFECT_RANGE = {"logistic": (-0.03, 0.03), "forest": (-0.03, 0.03)}
MIN_SHARE = 1 / 3                                  # and CovBat must remove at least a third of what ComBat left
ROUND_TRIP_TOL, REFERENCE_TOL = 1e-9, 1e-6
_G = {}                                            # data of the process running permutations (set by _init)


def key(method, world, clf):
    return f"{method}_{world}_{clf}"


def frames(d):
    """The two samples: the frozen test's controls, and those controls plus the PD participants of their batches."""
    hc = pm.controls(d)
    pd_ = d[d["dx"].eq("PD") & d["batch"].isin(set(hc["batch"]))]
    return {"controls": hc, "all": pd.concat([hc, pd_], ignore_index=True)}, pd_


def harmonise(t, method, **kw):
    """Full fit of one method with the frozen settings; returns (harmonised rows, model)."""
    if method == "combat":
        return hz.combat(t, F, "batch", hp.COVARS, **kw)
    return cb.covbat(t, F, "batch", hp.COVARS, percent_var=PERCENT_VAR, score_eb=SCORE_EB, **kw)


def fit_apply(train, test, method):
    """Fit on the training rows (no label), harmonise the held-out rows with that model."""
    a, model = harmonise(train, method)
    return a, (hz.combat_apply if method == "combat" else cb.covbat_apply)(model, test), model


def batch_auroc(data, method, seed, clf="logistic"):
    """Gate 1's statistic of the frozen test (``hp.batch_auroc``, mode "harmonised") with the harmonisation step
    given by ``method``: the same folds, covariate removal and classifiers. With ``method="combat"`` it returns the
    frozen function's value. Diagnosis is not removed when HC and PD are together: the methods are fitted without it,
    so they equalise the batches whatever their PD share, and removing it afterwards would put a batch offset back."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = data["batch"].to_numpy()
    classes = np.unique(y)
    proba = np.zeros((len(data), len(classes)))
    for tr, te in StratifiedKFold(hp.FOLDS, shuffle=True, random_state=seed).split(data, y):
        a, b, _ = fit_apply(data.iloc[tr], data.iloc[te], method)
        Xa, Xb = hp._resid(a, b, F)
        m = (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)) if clf == "logistic"
             else RandomForestClassifier(500, random_state=seed, n_jobs=1))
        proba[te] = m.fit(Xa, a["batch"]).predict_proba(Xb)
    return float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))


def runs(data, method, clf, repeats):
    """The statistic's repeats (seeds 20261015 + r, as frozen)."""
    return [batch_auroc(data, method, hp.SEED + r, clf) for r in range(repeats)]


def permuted(data, i):
    """Permutation ``i`` of the batch labels; a negative ``i`` is the identity. Controls: the baseline's own
    permutation. HC and PD together: permuted within diagnosis, so every batch keeps its HC and PD counts."""
    lab = data["batch"].to_numpy()
    if i < 0 or data["dx"].nunique() == 1:
        return pm.permuted(lab, i)
    rng, out = np.random.default_rng(pm.PERM_SEED + i), lab.copy()
    for g in ("HC", "PD"):
        m = data["dx"].eq(g).to_numpy()
        out[m] = rng.permutation(lab[m])
    return out


def put_back(model, harm):
    """Volumes with the fitted batch effects put back according to each row's batch label: first CovBat's (the
    shift and scale of every adjusted component's scores), then ComBat's (shift and scale of every volume). For the
    labels the model was fitted with, this returns the unharmonised volumes."""
    cm = model["combat"]
    fit = cb._fitted(cm, harm)
    _, idx = hz._batches(harm, "batch", model["levels"])
    x = (harm[F].to_numpy(float) - fit - model["center"]) / model["scale"]
    sc = x @ model["components"].T
    sd = np.sqrt(model["score_var"])
    raw = ((sc - model["score_grand"]) / sd * np.sqrt(model["score_delta"][idx]) + model["score_gamma"][idx]) * sd + model["score_grand"]
    out = harm.copy()
    out[F] = (x + (raw - sc) @ model["components"]) * model["scale"] + model["center"] + fit
    return hz.combat_apply(pm.inverse_model(cm), out)


def prepare(data, methods=METHODS):
    """Per method, the full-sample fit a model world starts from: (harmonised rows, what puts the effects back), and
    the largest relative error of putting them back under the true labels (must reproduce the volumes)."""
    y, prep, err = data[F].to_numpy(float), {}, {}
    for m in methods:
        if m == "covbat":
            harm, model = harmonise(data, "covbat")
            back = put_back(model, harm)
        else:
            harm, cm = harmonise(data, "combat")
            model = pm.inverse_model(cm)
            back = hz.combat_apply(model, harm)
        prep[m] = (harm, model)
        err[m] = float(np.max(np.abs(back[F].to_numpy(float) - y) / np.maximum(np.abs(y), 1.0)))
    return prep, err


def world(data, prep, method, kind, lab):
    """The data of one world under the labels ``lab``. "labels": the volumes stay with the participant. "model":
    the batch effects that ``method`` fitted follow the label, so they are exactly of the form it removes."""
    if kind == "labels":
        return data.assign(batch=lab)
    harm, model = prep[method]
    return put_back(model, harm.assign(batch=lab)) if method == "covbat" else hz.combat_apply(model, harm.assign(batch=lab))


def one_permutation(i, data, prep, configs, repeats=hp.REPEATS):
    """Every configured statistic for permutation ``i`` of the batch labels."""
    t0 = time.monotonic()
    lab = permuted(data, i)
    row = {"perm": i, **{key(m, w, c): float(np.mean(runs(world(data, prep, m, w, lab), m, c, repeats))) for m, w, c in configs}}
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def _init(data, configs, repeats):
    prep, _ = prepare(data, sorted({m for m, w, _ in configs if w == "model"}))   # recomputed in every process: deterministic
    _G.update(data=data, prep=prep, configs=configs, repeats=repeats)


def _task(i):
    return one_permutation(i, _G["data"], _G["prep"], _G["configs"], _G["repeats"])


def run_permutations(data, prep, n_perm, table, configs, repeats=hp.REPEATS, workers=1):
    """Permutations 0..n_perm-1, one row each in ``table``, appended as they finish. Rows already there are kept: a
    permutation is fixed by its index, so a restart cannot change a value (as in the frozen baseline)."""
    cols = ["perm", *[key(*c) for c in configs], "seconds"]
    table = Path(table)
    if table.exists():
        lines = table.read_text().splitlines()
        if lines[0].split(",") != cols:
            raise SystemExit(f"{table} was written with other settings: {lines[0]}")
        whole = [ln for ln in lines if ln.count(",") == len(cols) - 1 and ln.split(",")[-1] != ""]
        if len(whole) != len(lines) or not table.read_text().endswith("\n"):
            table.write_text("\n".join(whole) + "\n")   # a row cut short by an interruption is dropped: it runs again
    else:
        table.write_text(",".join(cols) + "\n")
    todo = [i for i in range(n_perm) if i not in set(pm._read(table)["perm"])]
    print(f"permutations ({table.name}): {n_perm - len(todo)} done, {len(todo)} to run, {workers} worker(s)", flush=True)
    t0 = time.monotonic()

    def results():
        if workers <= 1 or len(todo) <= 1:
            _G.update(data=data, prep=prep, configs=configs, repeats=repeats)
            yield from map(_task, todo)
        else:
            with ProcessPoolExecutor(min(workers, len(todo)), mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_init, initargs=(data, configs, repeats)) as ex:
                yield from ex.map(_task, todo)

    with open(table, "a") as fh:
        for k, row in enumerate(results(), 1):
            fh.write(",".join(repr(row[c]) for c in cols) + "\n")
            fh.flush()
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} in {time.monotonic() - t0:.0f} s", flush=True)
    out = pm._read(table)
    out = out[out["perm"] < n_perm].sort_values("perm").reset_index(drop=True)
    assert list(out["perm"]) == list(range(n_perm)), "a permutation is missing or duplicated"
    assert not out.isna().any().any(), "a permutation row is incomplete"
    return out


def biology(hc, pd_, method):
    """Gates 2 and 3 of the frozen test (the same regressions, ``hp._ols`` and ``hp._design``) after ``method``."""
    hc_h, m_hc = harmonise(hc, method)
    age = {}
    for s in hp.AGE_SET:
        y = lambda t: t[[f"vol_Left_{s}", f"vol_Right_{s}"]].sum(axis=1).to_numpy(float)
        (bu, _), (bh, _) = hp._ols(y(hc), hp._design(hc, True)), hp._ols(y(hc_h), hp._design(hc, False))
        age[s] = {"beta_per_decade_within_batch_raw": float(bu[1]), "beta_per_decade_harmonised": float(bh[1]),
                  "relative_difference": float(abs(bh[1] - bu[1]) / abs(bu[1]))}
    both = pd.concat([hc, pd_], ignore_index=True).assign(pd=lambda t: t["dx"].eq("PD").astype(int))
    prot, m_prot = harmonise(both, method, label="pd")
    unprot, _ = harmonise(both, method)
    dd = {}
    for name, t, fe in (("within_batch_raw", both, True), ("protected", prot, False), ("unprotected", unprot, False)):
        beta, sd = hp._ols(t[F].to_numpy(float), hp._design(t, fe, group=True))
        dd[name] = beta[1] / sd
    gap = np.abs(dd["protected"] - dd["within_batch_raw"])
    return {"age_effect": age,
            "pd_hc_d": {"max_abs_protected_minus_within_batch": float(gap.max()), "feature_at_max": F[int(gap.argmax())],
                        "median_abs_gap": float(np.median(gap)), "p95_abs_gap": float(np.percentile(gap, 95)),
                        "mean_signed_gap": float((dd["protected"] - dd["within_batch_raw"]).mean()),
                        "median_abs_d": {k: float(np.median(np.abs(v))) for k, v in dd.items()},
                        "per_feature": {f: {k: float(v[i]) for k, v in dd.items()} for i, f in enumerate(F)}},
            "n_pc": {"controls": m_hc.get("n_pc"), "hc_and_pd_protected": m_prot.get("n_pc")},
            "explained_first_10": [float(v) for v in m_hc["explained"][:10]] if "explained" in m_hc else None}


def held_out(data, repeats=hp.REPEATS):
    """What the CovBat step does to rows it was not fitted on, in the gate 1 folds: per volume, the correlation of
    the held-out values (covariates removed) after CovBat with those after ComBat, and the ratio of their
    variances; and the number of components adjusted in each training fold."""
    from sklearn.model_selection import StratifiedKFold
    y, npc, corr, ratio = data["batch"].to_numpy(), [], [], []
    for r in range(repeats):
        rc, rv = np.zeros((len(data), len(F))), np.zeros((len(data), len(F)))
        for tr, te in StratifiedKFold(hp.FOLDS, shuffle=True, random_state=hp.SEED + r).split(data, y):
            a, b, _ = fit_apply(data.iloc[tr], data.iloc[te], "combat")
            rc[te] = hp._resid(a, b, F)[1]
            a, b, model = fit_apply(data.iloc[tr], data.iloc[te], "covbat")
            rv[te] = hp._resid(a, b, F)[1]
            npc.append(model["n_pc"])
        corr.append([np.corrcoef(rc[:, j], rv[:, j])[0, 1] for j in range(len(F))])
        ratio.append(rv.var(0) / rc.var(0))
    corr, ratio = np.mean(corr, 0), np.mean(ratio, 0)
    return {"n_pc_in_training_folds": {"min": int(min(npc)), "median": float(np.median(npc)), "max": int(max(npc))},
            "correlation_with_combat": {"median": float(np.median(corr)), "min": float(corr.min()), "feature_at_min": F[int(corr.argmin())]},
            "variance_ratio_to_combat": {"median": float(np.median(ratio)), "min": float(ratio.min()), "max": float(ratio.max())}}


def reading(null, bio, floor=None, no_effect=None):
    """The outcome, from the primary sample (all participants, model worlds) and gates 2 and 3.

    reduction = ComBat's excess minus CovBat's, per classifier. Harm: gate 2 or 3 fails, or either classifier's
    reduction is below anything seen where CovBat had nothing to remove (it added batch signal). Otherwise nothing to
    remove if the forest's excess after ComBat is not a detected signal; otherwise CovBat reduces the signal if the
    forest's reduction is above anything seen where CovBat had nothing to remove and is at least MIN_SHARE of
    ComBat's excess; otherwise no benefit is shown."""
    floor = DETECT_FLOOR if floor is None else floor
    no_effect = NO_EFFECT_RANGE if no_effect is None else no_effect
    s = {m: {c: null["all"][key(m, "model", c)] for c in pm.CLASSIFIERS} for m in METHODS}
    excess = {m: {c: s[m][c]["excess"] for c in pm.CLASSIFIERS} for m in METHODS}
    reduction = {c: excess["combat"][c] - excess["covbat"][c] for c in pm.CLASSIFIERS}
    share = reduction["forest"] / excess["combat"]["forest"] if excess["combat"]["forest"] > 0 else float("nan")
    gates = {"something_to_remove": bool(s["combat"]["forest"]["p_upper"] <= ALPHA and excess["combat"]["forest"] > floor),
             "signal_reduced": bool(reduction["forest"] > no_effect["forest"][1] and share >= MIN_SHARE),
             "no_signal_added": bool(all(reduction[c] >= no_effect[c][0] for c in pm.CLASSIFIERS)),
             "age_effect": bool(all(v["relative_difference"] <= hp.GATE_AGE_REL for v in bio["age_effect"].values())),
             "no_inflation": bool(bio["pd_hc_d"]["max_abs_protected_minus_within_batch"] <= hp.GATE_D)}
    outcome = ("harm" if not (gates["no_signal_added"] and gates["age_effect"] and gates["no_inflation"]) else
               "nothing to remove" if not gates["something_to_remove"] else
               "reduces the residual batch signal" if gates["signal_reduced"] else "no benefit shown")
    return {"outcome": outcome, "gates": gates, "excess": excess, "reduction": reduction, "share_removed_forest": float(share),
            "detect_floor": floor, "no_effect_range": {c: list(v) for c, v in no_effect.items()}, "min_share": MIN_SHARE, "alpha": ALPHA}


def analyse(d, flow, out, stem="", reference=None, baseline=None, repeats=hp.REPEATS, workers=1, n_perm=None, configs=None):
    n_perm, configs = {**N_PERM, **(n_perm or {})}, {**CONFIGS, **(configs or {})}
    fr, pd_ = frames(d)
    hc = fr["controls"]
    res = {"flow": {**flow, "controls": int(len(hc)), "pd": int(len(pd_)), "batches": int(hc["batch"].nunique()),
                    "per_batch": {s: fr[s]["batch"].value_counts().to_dict() for s in SAMPLES}, "n_perm": n_perm, "repeats": int(repeats),
                    "perm_seed": pm.PERM_SEED, "percent_var": PERCENT_VAR, "score_eb": SCORE_EB},
           "checks": {}, "null": {}}

    # Checks before anything new: ComBat's numbers of 13 December must come back, and the baseline must be the one meant.
    observed = {"controls": {"combat": {c: runs(hc, "combat", c, repeats) for c in CLASSIFIERS}}}
    bio_combat = biology(hc, pd_, "combat")
    if reference is not None:
        diff = {f"auroc_{c}": abs(np.mean(v) - reference["batch_auroc"][f"harmonised_{c}"]["mean"]) for c, v in observed["controls"]["combat"].items()}
        diff.update({f"age_{s}": abs(v["beta_per_decade_harmonised"] / reference["age_effect"][s]["beta_per_decade_harmonised"] - 1)
                     for s, v in bio_combat["age_effect"].items()})
        diff["d_gap"] = abs(bio_combat["pd_hc_d"]["max_abs_protected_minus_within_batch"] - reference["pd_hc_d"]["max_abs_protected_minus_within_batch"])
        res["checks"]["combat_minus_reference_max_abs"] = float(max(diff.values()))
        if max(diff.values()) > REFERENCE_TOL:
            raise SystemExit(f"ComBat's values do not reproduce the reference run: {diff}")
    if baseline is not None:
        got = {c: round(baseline["null"][f"model_harmonised_{c}"]["excess"], 3) for c in CLASSIFIERS}
        res["checks"]["baseline_combat_excess"] = got
        if got != COMBAT_EXCESS:
            raise SystemExit(f"the permutation baseline given is not the one this analysis was written against: {got}")

    observed["controls"]["covbat"] = {c: runs(hc, "covbat", c, repeats) for c in CLASSIFIERS}
    observed["all"] = {m: {c: runs(fr["all"], m, c, repeats) for c in CLASSIFIERS} for m in METHODS}
    res["batch_auroc"] = {s: {f"{m}_{c}": {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                              for m, by in observed[s].items() for c, v in by.items()} for s in SAMPLES}
    res["combat"], res["covbat"] = bio_combat, biology(hc, pd_, "covbat")
    res["held_out"] = {s: held_out(fr[s], repeats) for s in SAMPLES}
    for s in SAMPLES:
        prep, err = prepare(fr[s], sorted({m for m, w, _ in configs[s] if w == "model"}))
        res["checks"][f"round_trip_max_relative_error_{s}"] = err
        if max(err.values()) > ROUND_TRIP_TOL:
            raise SystemExit(f"putting the batch effects back does not reproduce the volumes ({s}: {err})")
        perms = run_permutations(fr[s], prep, n_perm[s], Path(out) / f"{stem}covbat_permutations_{s}.csv", configs[s], repeats, workers)
        res["null"][s] = {key(m, w, c): pm.summarise(res["batch_auroc"][s][f"{m}_{c}"]["mean"], perms[key(m, w, c)]) for m, w, c in configs[s]}
        res[f"seconds_per_permutation_median_{s}"] = float(perms["seconds"].median())
    if all(key(m, "model", c) in res["null"]["all"] for m in METHODS for c in pm.CLASSIFIERS):
        res["reading"] = reading(res["null"], res["covbat"])
    return res


# ---------------------------------------------------------------------------------------------------------------
# Synthetic data (no real value, label or identifier) and the design checks that use it
# ---------------------------------------------------------------------------------------------------------------
KINDS = ("none", "scores", "shape")
LEAD = 10                                           # leading shared components that carry the synthetic covariance effect
SHIFT_SD, SCALE_WIDTH, DECAY = 0.15, 0.3, 1.0       # batch shift SD, half-width of the log scale, spectrum exponent
STRENGTH = {"none": 0.0, "scores": 0.3, "shape": 0.08}   # sized so that ComBat leaves the forest about 0.07 in controls
HC_PER_BATCH = (27, 14, 17, 11, 12, 11, 13, 86, 24)      # the analysed sample of 13 December 2026, per batch (published
PD_PER_BATCH = (64, 45, 73, 41, 17, 77, 69, 243, 279)    # counts): 215 HC and 908 PD


def synthetic(kind="none", strength=None, seed=1, n_hc=None, n_pd=None, shift_sd=SHIFT_SD, scale_width=SCALE_WIDTH, decay=DECAY):
    """Fully synthetic HC and PD. As the frozen test's generator (9 batches, a shift and scale per batch and volume,
    a curved age effect, sex, eTIV, a small PD effect, a PD share that differs by batch), with three changes. The
    batches have exactly the published sizes of the analysed sample (with ``n_hc`` or ``n_pd`` given: that many,
    drawn in those proportions). The volumes vary together: their noise has shared components with an assumed
    spectrum (variance of component k proportional to 1/k; not measured from any data). And the batch shifts and
    scales are smaller, sized so that the unharmonised batch AUROC in controls is near the published 0.77 and 0.75.
    ``kind`` adds a batch effect that is not a shift and scale per volume:

        none    nothing: ComBat's model is complete;
        scores  CovBat's own form: each batch has its own strength for each of the 10 leading shared components;
        shape   not covariance: each batch skews each volume's distribution by its own amount.
    """
    if kind not in KINDS:
        raise ValueError(kind)
    strength = STRENGTH[kind] if strength is None else strength
    rng = np.random.default_rng(seed)
    batches = [f"{v}|PPMI{p}|{f}T" for v, p, f in [("GE", 1, 1.5), ("GE", 1, 3.0), ("GE", 2, 3.0), ("PHILIPS", 1, 1.5), ("PHILIPS", 1, 3.0),
                                                  ("PHILIPS", 2, 3.0), ("SIEMENS", 1, 1.5), ("SIEMENS", 1, 3.0), ("SIEMENS", 2, 3.0)]]
    draw = lambda n, per: np.repeat(np.arange(9), per) if n is None else rng.choice(9, n, p=np.array(per) / sum(per))
    b_hc, b_pd = draw(n_hc, HC_PER_BATCH), draw(n_pd, PD_PER_BATCH)
    b, dx = np.r_[b_hc, b_pd], np.r_[["HC"] * len(b_hc), ["PD"] * len(b_pd)]
    age = np.clip(rng.normal(np.where(np.arange(9)[b] % 3 == 2, 64, 61), 9), 30, 85)
    sex = rng.integers(0, 2, len(b)).astype(float)
    etiv = rng.normal(1.5e6, 1.4e5, len(b)) + 1e5 * sex
    shift, scale = rng.normal(0, shift_sd, (9, len(F))), np.exp(rng.uniform(-scale_width, scale_width, (9, len(F))))
    lam = np.arange(1, len(F) + 1) ** -decay
    basis = np.linalg.qr(rng.normal(size=(len(F), len(F))))[0]
    s = rng.normal(size=(len(b), len(F))) * np.sqrt(lam * len(F) / lam.sum())
    if kind == "scores":
        s[:, :LEAD] *= np.exp(strength * rng.normal(size=(9, LEAD)))[b]
    noise = s @ basis.T
    if kind == "shape":
        noise = noise + (strength * rng.normal(size=(9, len(F))))[b] * (noise ** 2 - 1)
    age_eff = -0.04 * (age - 60) - 0.0015 * np.clip(age - 60, 0, None) ** 2
    vent = np.array(["Ventricle" in f or "Inf_Lat" in f for f in F])
    z = (np.where(vent, -1, 1) * age_eff[:, None] + 0.3 * sex[:, None] + (etiv[:, None] - 1.5e6) / 2e5
         - 0.15 * (dx == "PD")[:, None] + noise * scale[b] + shift[b])
    d = pd.DataFrame(1000 * (5 + z), columns=F)
    d = d.assign(PATNO=np.arange(len(b)), dx=dx, batch=np.array(batches)[b], age=age, sex=sex, eTIV=etiv)
    return d, {"synthetic": True, "kind": kind, "strength": strength, "seed": seed}


def _calibration_task(task):
    """One synthetic set, one sample, one permutation index (-1: the observed labels): gate 1's statistic after each
    method in that method's own model world."""
    kind, strength, seed, sample, i, repeats = task
    k = (kind, strength, seed, sample)
    if _G.get("cal_key") != k:
        data = frames(synthetic(kind, strength, seed)[0])[0][sample]
        _G.update(cal_key=k, cal_data=data, cal_prep=prepare(data)[0])
    data, prep = _G["cal_data"], _G["cal_prep"]
    lab = permuted(data, i)
    row = {"kind": kind, "strength": strength, "seed": seed, "sample": sample, "perm": i}
    for m in METHODS:
        w = data if i < 0 else world(data, prep, m, "model", lab)
        row.update({f"{m}_{c}": float(np.mean(runs(w, m, c, repeats))) for c in CLASSIFIERS})
    return row


def calibrate(kind, strength, seeds, n_perm, out, sample="all", repeats=hp.REPEATS, workers=1):
    """How the reading behaves when the truth is known: synthetic sets of one ``kind``. Per set and method, the
    observed statistic minus the mean of ``n_perm`` permutations in that method's own model world (the excess), and
    the reduction (ComBat's excess minus CovBat's) per classifier."""
    strength = STRENGTH[kind] if strength is None else strength
    tasks = [(kind, strength, s, sample, i, repeats) for s in seeds for i in range(-1, n_perm)]
    if workers <= 1:
        rows = list(map(_calibration_task, tasks))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            rows = list(ex.map(_calibration_task, tasks, chunksize=1))
    raw = pd.DataFrame(rows)
    stats = [f"{m}_{c}" for m in METHODS for c in CLASSIFIERS]
    obs, null = raw[raw["perm"] < 0].set_index("seed")[stats], raw[raw["perm"] >= 0].groupby("seed")[stats]
    exc = obs - null.mean()
    upper = pd.DataFrame({c: [(1 + (null.get_group(s)[c] >= obs.loc[s, c]).sum()) / (1 + n_perm) for s in obs.index] for c in stats}, index=obs.index)
    cal = obs.add_prefix("observed_").join(exc.add_prefix("excess_")).join(upper.add_prefix("p_"))
    for c in CLASSIFIERS:
        cal[f"reduction_{c}"] = exc[f"combat_{c}"] - exc[f"covbat_{c}"]
    cal = cal.reset_index()
    cal.insert(0, "sample", sample)
    cal.insert(0, "strength", strength)
    cal.insert(0, "kind", kind)
    out = Path(out)
    raw.to_csv(out / f"calibration_{sample}_{kind}_{strength}_raw.csv", index=False)
    cal.to_csv(out / f"calibration_{sample}_{kind}_{strength}.csv", index=False)
    return cal


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--derived", default="Imaging/derived")
    ap.add_argument("--ppmi", default="PPMI")
    ap.add_argument("--reference", help="harmonisation_result.json of the frozen test's run (required for a real run)")
    ap.add_argument("--baseline", help="permutation_result.json of the frozen baseline's run (required for a real run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true", help="dry run on fully synthetic data (reads nothing real)")
    ap.add_argument("--calibrate", type=int, default=0, metavar="K", help="K synthetic sets (seeds --first-seed..) of --kind; reads nothing real")
    ap.add_argument("--kind", default="scores", choices=KINDS)
    ap.add_argument("--strength", type=float, default=None)
    ap.add_argument("--sample", default="all", choices=SAMPLES, help="for --calibrate")
    ap.add_argument("--first-seed", type=int, default=1001, help="for --calibrate")
    ap.add_argument("--n-perm", type=int, default=None, help="for both samples (default: 500 all, 1,000 controls)")
    ap.add_argument("--repeats", type=int, default=hp.REPEATS)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.calibrate:
        cal = calibrate(a.kind, a.strength, range(a.first_seed, a.first_seed + a.calibrate), a.n_perm or 8, out, a.sample, a.repeats, a.workers)
        for c in [c for c in cal.columns if c.startswith(("excess_", "reduction_"))]:
            print(f"synthetic sets, {a.sample}, {a.kind}, {c}: {cal[c].mean():+.3f} (SD {cal[c].std(ddof=1):.3f}, range "
                  f"{cal[c].min():+.3f} to {cal[c].max():+.3f}, {len(cal)} sets)")
        return cal
    if not a.synthetic and not (a.reference and a.baseline):
        raise SystemExit("--reference and --baseline are required for a real run")
    stem = "synthetic_" if a.synthetic else ""
    result = out / f"{stem}covbat_result.json"
    if result.exists() and not a.synthetic:
        raise SystemExit(f"{result} exists: this analysis is run once")
    d, flow = synthetic(a.kind, a.strength) if a.synthetic else hp.load(a.derived, a.ppmi)
    ref, base = (None, None) if a.synthetic else (json.loads(Path(a.reference).read_text()), json.loads(Path(a.baseline).read_text()))
    res = analyse(d, flow, out, stem, ref, base, a.repeats, a.workers, {s: a.n_perm for s in SAMPLES} if a.n_perm else None)
    result.write_text(json.dumps(res, indent=1, default=str))
    tag, r, b = ("synthetic dry run: " if a.synthetic else ""), res["reading"], res["batch_auroc"]
    for c in CLASSIFIERS:
        n = {m: res["null"]["all"][key(m, "model", c)] for m in METHODS}
        print(f"{tag}all participants, {c}: ComBat {b['all'][f'combat_{c}']['mean']:.3f} (chance {n['combat']['null_mean']:.3f}, excess "
              f"{n['combat']['excess']:+.3f}, p {n['combat']['p_upper']:.3f}); CovBat {b['all'][f'covbat_{c}']['mean']:.3f} (chance "
              f"{n['covbat']['null_mean']:.3f}, excess {n['covbat']['excess']:+.3f}, p {n['covbat']['p_upper']:.3f}); reduction {r['reduction'][c]:+.3f}")
        n = res["null"]["controls"][key("covbat", "model", c)]
        print(f"{tag}controls, {c}: ComBat {b['controls'][f'combat_{c}']['mean']:.3f}; CovBat {b['controls'][f'covbat_{c}']['mean']:.3f} "
              f"(chance {n['null_mean']:.3f}, excess {n['excess']:+.3f}, p {n['p_upper']:.3f})")
    print(f"{tag}age relative difference {max(v['relative_difference'] for v in res['covbat']['age_effect'].values()):.3f}; max |d gap| "
          f"{res['covbat']['pd_hc_d']['max_abs_protected_minus_within_batch']:.3f}; components {res['covbat']['n_pc']}; share of the forest's "
          f"excess removed {r['share_removed_forest']:.2f}; gates {r['gates']} -> {r['outcome']}")
    return res


if __name__ == "__main__":
    main()
