"""Pre-registered pooling test (documentation/preregistration_pooling_open.md): can PIE's harmonised T1 volumes be
pooled across cohorts? PPMI's nine acquisition batches are pooled with the three sites of IXI (healthy adults: Guy's,
Hammersmith, Institute of Psychiatry) and two open Parkinson's datasets (OpenNeuro ds000245 and ds005892): 14 batches
in four cohorts. Outside PPMI, participants aged 50 or more are used.

The frozen PPMI harmonisation test (scripts/analyse_harmonisation_ppmi.py) is applied to the pooled sample as it is:
batch classifiers on in-fold harmonised volumes, the controls' age effects, PD - HC differences with diagnosis
protected. Added here:

    cohort  the same classifiers, asked whether a control aged 50 or more is from PPMI or from outside it;
    chance  what the fold-wise procedure scores when the batch label carries nothing that ComBat does not remove
            (the model world of scripts/analyse_harmonisation_permutation.py): the labels are permuted within age
            band and sex, so that covariate differences between batches stay in the reference (``strata``, the
            reference), and freely, as on 13 December (``free``, reported);
    norms   reported, no gate: out-of-fold z-scores of every batch's controls under norms fitted on PPMI's
            training controls, without and with harmonisation.

Gates: (1) batch AUROC of both classifiers at most 0.60 and (1c) cohort AUROC at most 0.65, each also at most 0.10
above its chance level; (2) the three age effects within 10 % of the within-batch estimate; (3) every PD - HC d
within 0.10 of the within-batch estimate, with age entered as the harmonisation enters it (``group_differences``;
the frozen gate's straight line is reported).

    PYTHONPATH=. python scripts/analyse_pooling_open.py --derived D --ppmi P --bids-data B --bids-work BW \
        --ixi-data I --ixi-work IW --out <dir> [--workers 16]             # run once: refuses a second result
    PYTHONPATH=. python scripts/analyse_pooling_open.py --synthetic --out <dir>                 # every value fake
    PYTHONPATH=. python scripts/analyse_pooling_open.py --calibrate 8 --kind clean --n-perm 12 --out <dir>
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

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))
from pie.imaging.harmonize import combat, combat_apply  # noqa: E402


def _frozen(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pm = _frozen("analyse_harmonisation_permutation")  # the frozen chance-level analysis: model world, summaries
hp = pm.hp                                         # the frozen harmonisation test: loader, features, gates, seeds
bp = _frozen("analyse_bids_public")                # the frozen BIDS test: the loader of PIE's work dirs

REFERENCE_COHORT = "PPMI"
IXI = "ixi"                                        # the BIDS folder scripts/ixi_to_bids.py writes
OUTSIDE = {"ds000245": "ds000245", "ds005892": "ds005892", IXI: "IXI"}       # dataset folder -> cohort
OUTSIDE_AGE_MIN = 50.0
PERM_SEED = 20261214                               # permutation i uses seed PERM_SEED + i
N_PERM = {"strata": 500, "free": 200}
REFERENCE_WORLD = "strata"
AGE_BANDS = (50.0, 60.0, 70.0)                     # strata: under 50, 50-59, 60-69, 70 or more; by sex
ALLOWANCE, ALPHA = pm.ALLOWANCE, pm.ALPHA          # 0.10 above chance; one-sided 0.05
AGE_SPLINE_DF = 4                                  # gate 3: the age term of the harmonisation (combat's spline_df)
CLASSIFIERS = pm.CLASSIFIERS
STATS = [f"{t}_{c}" for t in ("batch", "cohort") for c in CLASSIFIERS]
BAR = {"batch": hp.GATE_AUROC, "cohort": 0.65}     # the frozen test's 0.60; for the cohort, 0.10 above what synthetic sets with nothing to find score
DETECT_FLOOR = {"batch_logistic": 0.03, "batch_forest": 0.03, "cohort_logistic": 0.03, "cohort_forest": 0.05}   # above every clean synthetic set
Z_FEATURES = [bp.col(s) for s in bp.STRUCTURES]    # the 15 structures of the BIDS test
COLUMNS = ["cohort", "batch", "dx", "age", "sex", "eTIV", *hp.FEATURES]
RESULT = "pooling_result.json"
_G = {}                                            # data of a process that runs permutations (set by _init)


# ---------------------------------------------------------------------------------------------------- inputs
def _counts(values):
    """Value -> count, as plain strings and integers (for the result file)."""
    return {str(k): int(v) for k, v in pd.Series(np.asarray(values)).value_counts().sort_index().items()}


def outside(sources):
    """Rows of the outside datasets in the pooled layout, and the flow of each as counts. ``sources`` maps a dataset
    folder name to (the folder holding its BIDS folder, the folder holding PIE's work dir of the same name)."""
    bp.DATASETS.setdefault(IXI, {"age": "age", "sex": "sex", "group": lambda t: t["group"].map({"control": "control"})})
    frames, flow = [], {}
    for ds, (data, work) in sources.items():
        t, fl = bp.load_dataset(ds, data, work)
        t = t.assign(dx=t["group"].map({"control": "HC", "PD": "PD"}), cohort=OUTSIDE[ds], batch=OUTSIDE[ds])
        if ds == IXI:
            site = pd.read_csv(Path(data) / ds / "participants.tsv", sep="\t", dtype=str).set_index("participant_id")["site"]
            t["batch"] = "IXI|" + t["sub"].map(site).fillna("unknown")
        vols = t.reindex(columns=hp.FEATURES).apply(pd.to_numeric, errors="coerce")
        t[hp.FEATURES] = vols
        ok = t["complete"] & t["dx"].notna() & t[["age", "sex"]].notna().all(axis=1)
        old = ok & (t["age"] >= OUTSIDE_AGE_MIN)
        full = old & np.isfinite(vols).all(axis=1)
        fl.update(complete_with_group_age_sex=int(ok.sum()), aged_50_or_more=int(old.sum()), with_all_volumes=int(full.sum()),
                  used_by_group=_counts(t.loc[full, "dx"]), used_by_batch=_counts(t.loc[full, "batch"]))
        frames.append(t.loc[full, COLUMNS])
        flow[ds] = fl
    return pd.concat(frames, ignore_index=True), flow


def pooled(derived, ppmi, sources):
    """PPMI's baseline sample of the frozen test, then the outside rows: one frame, and the flow."""
    p, flow = hp.load(derived, ppmi)
    o, oflow = outside(sources)
    d = pd.concat([p.assign(cohort=REFERENCE_COHORT)[COLUMNS], o], ignore_index=True)
    d[["age", "sex", "eTIV", *hp.FEATURES]] = d[["age", "sex", "eTIV", *hp.FEATURES]].astype(float)
    return d, {"ppmi": flow, "outside": oflow}


SYNTHETIC_BATCHES = (   # batch, cohort, controls, PD: the planned sample's shape, as counts only
    [(f"{v}|PPMI{p}|{f}T", "PPMI", h, q) for (v, p, f), h, q in zip(
        [("GE", 1, 1.5), ("GE", 1, 3.0), ("GE", 2, 3.0), ("PHILIPS", 1, 1.5), ("PHILIPS", 1, 3.0), ("PHILIPS", 2, 3.0),
         ("SIEMENS", 1, 1.5), ("SIEMENS", 1, 3.0), ("SIEMENS", 2, 3.0)],
        [27, 14, 17, 11, 12, 11, 13, 86, 24], [60, 50, 73, 30, 28, 77, 60, 250, 280])]
    + [("IXI|Guys", "IXI", 170, 0), ("IXI|HH", "IXI", 87, 0), ("IXI|IOP", "IXI", 17, 0), ("ds000245", "ds000245", 15, 30),
       ("ds005892", "ds005892", 22, 33)])


def synthetic(seed=1, kind="clean", scale=1.0):
    """Fully synthetic pooled sample (no real value, label or identifier) of the planned shape. Every batch has an
    additive and a multiplicative effect, larger outside PPMI; age acts on a curve; outside rows are aged 50 or more.

    ``kind``: ``clean`` (nothing but what ComBat models), ``skew`` (outside PPMI the noise of every volume is skewed:
    a difference ComBat leaves), ``curved`` (a strongly curved age effect and nothing else: the classifiers' quadratic
    age adjustment leaves a trace of age, and only PPMI has participants under 50)."""
    rng = np.random.default_rng(seed)
    f = hp.FEATURES
    b, dx = [], []
    for k, (_, _, n_hc, n_pd) in enumerate(SYNTHETIC_BATCHES):
        n_hc, n_pd = max(hp.MIN_HC, round(n_hc * scale)), round(n_pd * scale)
        b += [k] * (n_hc + n_pd)
        dx += ["HC"] * n_hc + ["PD"] * n_pd
    b, dx = np.array(b), np.array(dx)
    names, cohorts = (np.array([s[i] for s in SYNTHETIC_BATCHES]) for i in (0, 1))
    out = cohorts[b] != REFERENCE_COHORT
    age = np.where(out, np.clip(rng.normal(63, 8, len(b)), OUTSIDE_AGE_MIN, 90), np.clip(rng.normal(np.where(b % 3 == 2, 64, 61), 11), 30, 85))
    sex = (rng.random(len(b)) < np.where(cohorts[b] == "IXI", 0.39, np.where(out, 0.5, 0.59))).astype(float)
    etiv = rng.normal(1.5e6, 1.4e5, len(b)) + 1e5 * sex + rng.normal(0, 3e4, len(names))[b]
    shift = rng.normal(0, 1, (len(names), len(f))) * np.where(cohorts != REFERENCE_COHORT, 1.0, 0.6)[:, None]
    spread = rng.uniform(0.7, 1.4, (len(names), len(f)))
    curve = 0.006 if kind == "curved" else 0.0015
    age_eff = -0.04 * (age - 60) - curve * np.clip(age - 60, 0, None) ** 2 + (0.004 * np.clip(50 - age, 0, None) ** 2 if kind == "curved" else 0)
    vent = np.array(["Ventricle" in c or "Inf_Lat" in c for c in f])
    noise = rng.normal(size=(len(b), len(f)))
    if kind == "skew":
        noise = np.where(out[:, None], (noise + 0.5 * (noise ** 2 - 1)) / np.sqrt(1.5), noise)       # mean 0, variance 1, skewed
    z = (np.where(vent, -1, 1) * age_eff[:, None] + 0.3 * sex[:, None] + (etiv[:, None] - 1.5e6) / 2e5
         - 0.15 * (dx == "PD")[:, None] + noise * spread[b] + shift[b])
    d = pd.DataFrame(1000 * (5 + z), columns=f)
    d = d.assign(cohort=cohorts[b], batch=names[b], dx=dx, age=age, sex=sex, eTIV=etiv)[COLUMNS]
    return d, {"synthetic": True, "kind": kind, "seed": seed}


# ---------------------------------------------------------------------------------------------------- statistics
def _classifier(clf, seed):
    """The two fixed classifiers of the frozen test."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)) if clf == "logistic"
            else RandomForestClassifier(500, random_state=seed, n_jobs=1))


def shared_age(hc):
    """The controls in the age range every cohort has (``OUTSIDE_AGE_MIN`` or more)."""
    return hc["age"].to_numpy(float) >= OUTSIDE_AGE_MIN


def fold_scores(hc, seed, modes=("harmonised",)):
    """One repeat of the frozen gate-1 procedure (``hp.batch_auroc``: the same folds, in-fold ComBat, residualisation
    and classifiers), scoring two targets from the same folds: the batch (macro one-vs-rest AUROC, the frozen
    statistic) and the cohort (PPMI or not; a classifier of its own). The cohort classifiers are trained and scored
    on the controls aged ``OUTSIDE_AGE_MIN`` or more, the age range every cohort has: only PPMI has younger controls,
    and telling those from an outside control is telling age. Returns ``{mode_target_classifier: AUROC}``."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    y = hc["batch"].to_numpy()
    classes = np.unique(y)
    c = (hc["cohort"].to_numpy() != REFERENCE_COHORT).astype(int)
    shared = shared_age(hc)
    keys = [(m, k) for m in modes for k in (CLASSIFIERS if m != "covariates" else ("logistic",))]
    pb, pc = {k: np.zeros((len(hc), len(classes))) for k in keys}, {k: np.zeros(len(hc)) for k in keys}
    for tr, te in StratifiedKFold(hp.FOLDS, shuffle=True, random_state=seed).split(hc, y):
        for m in modes:
            a, b = hc.iloc[tr], hc.iloc[te]
            if m == "harmonised":
                a, model = combat(a, hp.FEATURES, "batch", hp.COVARS)
                b = combat_apply(model, b)
            Xa, Xb = (a[hp.COVARS].to_numpy(float), b[hp.COVARS].to_numpy(float)) if m == "covariates" else hp._resid(a, b, hp.FEATURES)
            for k in (k for mm, k in keys if mm == m):
                pb[(m, k)][te] = _classifier(k, seed).fit(Xa, a["batch"]).predict_proba(Xb)
                pc[(m, k)][te[shared[te]]] = _classifier(k, seed).fit(Xa[shared[tr]], c[tr][shared[tr]]).predict_proba(Xb[shared[te]])[:, 1]
    out = {}
    for m, k in keys:
        out[f"{m}_batch_{k}"] = float(roc_auc_score(y, pb[(m, k)], multi_class="ovr", average="macro", labels=classes))
        out[f"{m}_cohort_{k}"] = float(roc_auc_score(c[shared], pc[(m, k)][shared]))
    return out


def statistic(hc, repeats, modes=("harmonised",)):
    """The mean over ``repeats`` runs (seeds ``hp.SEED + r``) of every score, and each run."""
    runs = [fold_scores(hc, hp.SEED + r, modes) for r in range(repeats)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}, runs


def strata(hc):
    """Age band (under 50, 50-59, 60-69, 70 or more) by sex: the strata the reference permutes within."""
    return np.digitize(hc["age"].to_numpy(float), AGE_BANDS) * 2 + (hc["sex"].to_numpy(float) > 0.5)


def permuted(labels, i, groups=None):
    """Permutation ``i`` of the batch labels, within ``groups`` when given (every group keeps its labels); a negative
    ``i`` is the identity."""
    labels = np.asarray(labels)
    if i < 0:
        return labels
    rng = np.random.default_rng(PERM_SEED + i)
    if groups is None:
        return rng.permutation(labels)
    out = labels.copy()
    for g in np.unique(groups):
        k = np.flatnonzero(groups == g)
        out[k] = rng.permutation(labels[k])
    return out


def cohort_of(hc):
    """Batch -> cohort (a batch belongs to one cohort)."""
    m = hc.groupby("batch")["cohort"].agg(lambda s: sorted(set(s)))
    assert (m.map(len) == 1).all(), "a batch spans two cohorts"
    return m.map(lambda v: v[0]).to_dict()


def one_permutation(i, world, hc, harm, inv, cohorts, repeats=hp.REPEATS):
    """The four harmonised scores of permutation ``i``: the controls harmonised on the full sample get each batch's
    fitted location and scale effect back according to the permuted label, and the cohort follows the label."""
    t0 = time.monotonic()
    lab = permuted(hc["batch"].to_numpy(), i, strata(hc) if world == "strata" else None)
    data = combat_apply(inv, harm.assign(batch=lab, cohort=[cohorts[b] for b in lab]))
    stat, _ = statistic(data, repeats)
    return {"perm": i, **{k: stat[f"harmonised_{k}"] for k in STATS}, "seconds": round(time.monotonic() - t0, 1)}


def _init(hc, world, repeats):
    """Start of a process that runs permutations: the full-sample fit is recomputed there (deterministic)."""
    harm, inv, _ = pm.prepare(hc)
    _G.update(hc=hc, harm=harm, inv=inv, world=world, repeats=repeats, cohorts=cohort_of(hc))


def _task(i):
    return one_permutation(i, _G["world"], _G["hc"], _G["harm"], _G["inv"], _G["cohorts"], _G["repeats"])


def run_permutations(hc, harm, inv, world, n_perm, table, repeats=hp.REPEATS, workers=1):
    """Permutations 0..n_perm-1 of one world, one row each in ``table`` (appended as they finish). Rows already there
    are kept: a permutation is fixed by its index, so a restart cannot change a value."""
    cols = ["perm", *STATS, "seconds"]
    table = Path(table)
    if table.exists():
        lines = table.read_text().splitlines()
        if lines[0].split(",") != cols:
            raise SystemExit(f"{table} was written with other settings: {lines[0]}")
        whole = [ln for ln in lines if ln.count(",") == len(cols) - 1 and ln.split(",")[-1] != ""]
        if len(whole) != len(lines) or not table.read_text().endswith("\n"):
            table.write_text("\n".join(whole) + "\n")   # a row cut short by an interruption is dropped as text: it runs again
    else:
        table.write_text(",".join(cols) + "\n")
    done = pm._read(table)
    todo = [i for i in range(n_perm) if i not in set(done["perm"])]
    print(f"permutations ({world}): {n_perm - len(todo)} done, {len(todo)} to run, {workers} worker(s)", flush=True)
    t0 = time.monotonic()

    def results():
        if workers <= 1 or len(todo) <= 1:
            _G.update(hc=hc, harm=harm, inv=inv, world=world, repeats=repeats, cohorts=cohort_of(hc))
            yield from map(_task, todo)
        else:                                      # fresh processes (no fork of a threaded parent), each with its own fit
            with ProcessPoolExecutor(min(workers, len(todo)), mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_init, initargs=(hc, world, repeats)) as ex:
                yield from ex.map(_task, todo)

    with open(table, "a") as fh:
        for k, row in enumerate(results(), 1):
            fh.write(",".join(repr(row[c]) for c in cols) + "\n")
            fh.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} in {time.monotonic() - t0:.0f} s", flush=True)
    out = pm._read(table)
    out = out[out["perm"] < n_perm].sort_values("perm").reset_index(drop=True)
    assert list(out["perm"]) == list(range(n_perm)), "a permutation is missing or duplicated"
    assert not out.isna().any().any(), "a permutation row is incomplete"
    return out


def norm_transfer(hc, seed=hp.SEED):
    """Reported, no gate. Out-of-fold z of every control (the 15 structures of the BIDS test) under norms fitted on
    the PPMI controls of the training folds (age, age squared, sex, eTIV): on the volumes as they are, and after
    ComBat fitted on the training controls of every batch and applied to the held-out ones. Per batch and cohort:
    the median and largest |mean z| over the structures and the median SD of z."""
    from sklearn.model_selection import StratifiedKFold

    from pie.imaging import normative

    cols = ["z_" + f for f in Z_FEATURES]
    z = {m: np.full((len(hc), len(cols)), np.nan) for m in ("raw", "harmonised")}
    for tr, te in StratifiedKFold(hp.FOLDS, shuffle=True, random_state=seed).split(hc, hc["batch"].to_numpy()):
        for m in z:
            a, b = hc.iloc[tr], hc.iloc[te]
            if m == "harmonised":
                a, model = combat(a, hp.FEATURES, "batch", hp.COVARS)
                b = combat_apply(model, b)
            a = a.reset_index(drop=True)
            norms = normative.fit(a, Z_FEATURES, ["age", "sex", "eTIV"], reference=a["cohort"].eq(REFERENCE_COHORT).to_numpy())
            z[m][te] = normative.zscores(b, norms)[cols].to_numpy(float)
    out = {}
    for m, v in z.items():
        out[m] = {}
        for level in ("batch", "cohort"):
            g = pd.DataFrame(v, columns=Z_FEATURES).groupby(hc[level].to_numpy())
            mean, sd, n = g.mean(), g.std(ddof=1), g.size()
            out[m][level] = {k: {"n": int(n[k]), "mean_z_abs_median": float(mean.loc[k].abs().median()),
                                 "mean_z_abs_max": float(mean.loc[k].abs().max()), "sd_z_median": float(sd.loc[k].median()),
                                 "mean_z": {f: float(mean.loc[k, f]) for f in Z_FEATURES}} for k in mean.index}
    return out


def group_differences(d):
    """Gate 3 with age modelled as the harmonisation models it: PD - HC d of every volume, within batch on the
    volumes as they are and without batch terms on the volumes harmonised with diagnosis protected.

    The frozen gate fits a straight line for age in both regressions. In a pooled sample whose patients and controls
    differ in age make-up (control-only cohorts aged 50 or more beside PPMI's range), what a line misses of the age
    effect lands on the group term of the regression that has no batch terms, and the gap grows without any
    inflation by the harmonisation (synthetic sets, before the freeze). Here both regressions use the
    harmonisation's own age term, a cubic B-spline with ``AGE_SPLINE_DF`` df. Everything else is the frozen gate: the
    rows, sex and eTIV, d as the group coefficient over the residual SD, the largest absolute difference."""
    from patsy import dmatrix

    hc = pm.controls(d)
    both = pd.concat([hc, d[d["dx"].eq("PD") & d["batch"].isin(set(hc["batch"]))]], ignore_index=True)
    both = both.assign(pd=both["dx"].eq("PD").astype(int))
    prot, _ = combat(both, hp.FEATURES, "batch", hp.COVARS, label="pd")

    def d_of(t, batch_terms):
        cols = [np.ones(len(t)), t["dx"].eq("PD").to_numpy(float), *np.asarray(dmatrix(f"bs(age, df={AGE_SPLINE_DF}) - 1", t)).T,
                t["sex"].to_numpy(float), t["eTIV"].to_numpy(float) / 1e6]
        if batch_terms:
            cols += list(pd.get_dummies(t["batch"], drop_first=True, dtype=float).to_numpy().T)
        beta, sd = hp._ols(t[hp.FEATURES].to_numpy(float), np.column_stack(cols))
        return beta[1] / sd

    dd = {"within_batch_raw": d_of(both, True), "protected": d_of(prot, False)}
    gap = np.abs(dd["protected"] - dd["within_batch_raw"])
    return {"age_term": f"bs(age, df={AGE_SPLINE_DF})", "max_abs_protected_minus_within_batch": float(gap.max()),
            "feature_at_max": hp.FEATURES[int(gap.argmax())], "median_abs_gap": float(np.median(gap)),
            "median_abs_d": {k: float(np.median(np.abs(v))) for k, v in dd.items()},
            "per_feature": {f: {k: float(v[i]) for k, v in dd.items()} for i, f in enumerate(hp.FEATURES)}}


def reading(null, frozen, differences, allowance=ALLOWANCE, alpha=ALPHA, floor=DETECT_FLOOR, bar=BAR):
    """The gates and the outcome. ``null`` holds the four scores against the reference world; ``frozen`` is the
    frozen test's result on the pooled sample (its gate 2 is taken as it is); ``differences`` is
    ``group_differences`` (gate 3: the largest gap at most ``hp.GATE_D``).

    Gate 1 (batch) and gate 1c (cohort) hold when both classifiers score at most ``bar`` (0.60 for the batch, the
    frozen test's; 0.65 for the cohort) and at most ``allowance`` above the reference mean. Both are needed: the
    reference scores below 0.50 when the fold-wise procedure leaves nothing to find, which makes ``bar`` alone too
    lenient, and far above 0.50 when the data themselves let a classifier read traces of imperfectly removed batch
    effects (heavy tails; synthetic sets), which makes the allowance alone too lenient. The outcome is
    ``validated`` when the four gates hold; ``validated for location and scale only`` when all that fails is a
    random forest (batch or cohort); ``not validated`` otherwise. A residual signal counts as detected for a score
    whose one-sided p is at most ``alpha`` and whose excess is above ``floor`` (reported, not a gate)."""
    within = {k: bool(null[k]["excess"] <= allowance and null[k]["observed"] <= bar[k.split("_")[0]]) for k in STATS}
    detected = {k: bool(null[k]["p_upper"] <= alpha and null[k]["excess"] > floor[k]) for k in STATS}
    gates = {"batch": within["batch_logistic"] and within["batch_forest"], "cohort": within["cohort_logistic"] and within["cohort_forest"],
             "age_effect": bool(frozen["gates"]["age_effect"]),
             "no_inflation": bool(differences["max_abs_protected_minus_within_batch"] <= hp.GATE_D)}
    linear = within["batch_logistic"] and within["cohort_logistic"] and gates["age_effect"] and gates["no_inflation"]
    outcome = "validated" if all(gates.values()) else "validated for location and scale only" if linear else "not validated"
    return {"outcome": outcome, "gates": gates, "within_bar_and_allowance": within, "signal_detected": detected, "bar": dict(bar),
            "allowance": allowance, "alpha": alpha, "detect_floor": dict(floor), "reference": REFERENCE_WORLD}


def analyse(d, flow, n_perm, out, repeats=hp.REPEATS, workers=1, stem=""):
    """Everything, in the order of the pre-registration. ``n_perm``: permutations per world."""
    out = Path(out)
    hc = pm.controls(d)
    frozen = hp.analyse(d, flow, repeats)                           # the 13 December test, as frozen, on the pooled sample
    harm, inv, err = pm.prepare(hc)
    if err > pm.ROUND_TRIP_TOL:
        raise SystemExit(f"putting the batch effects back does not reproduce the volumes (relative error {err:.2e})")
    observed, runs = statistic(hc, repeats, ("harmonised", "raw", "covariates"))
    same = {f"{m}_{c}": abs(observed[f"{m}_batch_{c}"] - frozen["batch_auroc"][f"{m}_{c}"]["mean"]) for m, c in
            (("harmonised", "logistic"), ("harmonised", "forest"), ("raw", "logistic"), ("raw", "forest"), ("covariates", "logistic"))}
    if max(same.values()) > pm.REFERENCE_TOL:                       # this script's fold loop must give the frozen statistic
        raise SystemExit(f"the batch scores do not reproduce the frozen test's: {same}")
    used = d[d["batch"].isin(set(hc["batch"]))]
    res = {"flow": {**flow, "controls": int(len(hc)), "batches": int(hc["batch"].nunique()), "controls_per_cohort": _counts(hc["cohort"]),
                    "controls_in_the_cohort_score": _counts(hc.loc[shared_age(hc), "cohort"]),
                    "controls_per_batch": _counts(hc["batch"]), "pd_per_batch": _counts(used.loc[used["dx"].eq("PD"), "batch"]),
                    "strata_sizes": _counts(strata(hc)), "n_perm": dict(n_perm), "repeats": int(repeats), "perm_seed": PERM_SEED},
           "checks": {"round_trip_max_relative_error": err, "batch_scores_minus_frozen_max_abs": float(max(same.values()))},
           "frozen_test": frozen,
           "observed": {k: {"mean": v, "min": float(min(r[k] for r in runs)), "max": float(max(r[k] for r in runs))} for k, v in observed.items()},
           "null": {}, "seconds_per_permutation_median": {}}
    for world, n in n_perm.items():
        perms = run_permutations(hc, harm, inv, world, n, out / f"{stem}permutations_{world}.csv", repeats, workers)
        res["null"][world] = {k: pm.summarise(observed[f"harmonised_{k}"], perms[k]) for k in STATS}
        res["seconds_per_permutation_median"][world] = float(perms["seconds"].median())
    res["pd_hc_spline_age"] = group_differences(d)
    res["reading"] = reading(res["null"][REFERENCE_WORLD], frozen, res["pd_hc_spline_age"])
    res["norms"] = norm_transfer(hc)
    return res


def calibrate(seeds, kind, n_perm, out, repeats=hp.REPEATS, workers=1):
    """How the two references behave on synthetic sets of a known kind: each score's excess over each world's mean."""
    rows = []
    for seed in seeds:
        d, _ = synthetic(seed, kind)
        hc = pm.controls(d)
        harm, inv, _ = pm.prepare(hc)
        observed, _ = statistic(hc, repeats)
        row = {"kind": kind, "seed": seed, **{f"observed_{k}": observed[f"harmonised_{k}"] for k in STATS}}
        for world in N_PERM:
            perms = run_permutations(hc, harm, inv, world, n_perm, Path(out) / f"calibration_{kind}_seed{seed}_{world}.csv", repeats, workers)
            row.update({f"excess_{world}_{k}": observed[f"harmonised_{k}"] - perms[k].mean() for k in STATS})
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(out) / f"calibration_{kind}.csv", index=False)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--derived", help="PPMI: PIE's derived folder (fastsurfer_idps.csv)")
    ap.add_argument("--ppmi", help="PPMI study tables")
    ap.add_argument("--bids-data", help="folder holding the BIDS folders ds000245 and ds005892")
    ap.add_argument("--bids-work", help="folder holding PIE's work dirs ds000245 and ds005892")
    ap.add_argument("--ixi-data", help="folder holding the BIDS folder ixi (scripts/ixi_to_bids.py)")
    ap.add_argument("--ixi-work", help="folder holding PIE's work dir ixi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true", help="dry run on fully synthetic data (reads nothing real)")
    ap.add_argument("--calibrate", type=int, default=0, metavar="K", help="K synthetic sets of --kind (seeds 2001..); reads nothing real")
    ap.add_argument("--kind", default="clean", choices=("clean", "skew", "curved"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0, help="size of the synthetic sample against the planned one (tests)")
    ap.add_argument("--n-perm", type=int, help="permutations per world (default: 500 within strata, 200 free)")
    ap.add_argument("--repeats", type=int, default=hp.REPEATS)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_perm = dict(N_PERM) if a.n_perm is None else {w: a.n_perm for w in N_PERM}
    if a.calibrate:
        cal = calibrate(range(2001, 2001 + a.calibrate), a.kind, n_perm[REFERENCE_WORLD], out, a.repeats, a.workers)
        for c in [c for c in cal.columns if c.startswith("excess_")]:
            print(f"synthetic calibration ({a.kind}), {c[7:]}: observed minus world mean {cal[c].mean():+.3f} (SD {cal[c].std(ddof=1):.3f}, "
                  f"range {cal[c].min():+.3f} to {cal[c].max():+.3f}, {len(cal)} sets)")
        return cal
    stem = "synthetic_" if a.synthetic else ""
    if not a.synthetic:
        need = ("derived", "ppmi", "bids_data", "bids_work", "ixi_data", "ixi_work")
        if any(getattr(a, k) is None for k in need):
            raise SystemExit("a real run needs --derived, --ppmi, --bids-data, --bids-work, --ixi-data and --ixi-work")
        if (out / RESULT).exists():
            raise SystemExit(f"{out / RESULT} exists: this analysis runs once (a second run is a new, dated pre-registration)")
    d, flow = synthetic(a.seed, a.kind, a.scale) if a.synthetic else pooled(a.derived, a.ppmi, {
        "ds000245": (a.bids_data, a.bids_work), "ds005892": (a.bids_data, a.bids_work), IXI: (a.ixi_data, a.ixi_work)})
    res = analyse(d, flow, n_perm, out, a.repeats, a.workers, stem)
    (out / f"{stem}{RESULT}").write_text(json.dumps(res, indent=1, default=str))
    tag = "synthetic dry run: " if a.synthetic else ""
    for k in STATS:
        s, f = res["null"][REFERENCE_WORLD][k], res["null"]["free"][k]
        print(f"{tag}{k}: unharmonised {res['observed']['raw_' + k]['mean']:.3f}, harmonised {s['observed']:.3f}; chance {s['null_mean']:.3f} "
              f"(2.5-97.5 % {s['null_p2_5']:.3f}-{s['null_p97_5']:.3f}), excess {s['excess']:+.3f}, p {s['p_upper']:.3f}; "
              f"labels permuted freely: chance {f['null_mean']:.3f}, excess {f['excess']:+.3f}")
    fz, r, g = res["frozen_test"], res["reading"], res["pd_hc_spline_age"]
    print(f"{tag}age effects: largest relative difference {max(v['relative_difference'] for v in fz['age_effect'].values()):.3f}; "
          f"PD - HC: largest |d gap| {g['max_abs_protected_minus_within_batch']:.3f} ({g['feature_at_max']}); with the frozen gate's "
          f"straight line for age (reported) {fz['pd_hc_d']['max_abs_protected_minus_within_batch']:.3f}")
    print(f"{tag}gates {r['gates']} | residual signal detected {r['signal_detected']} -> {r['outcome'].upper()}")
    return res


if __name__ == "__main__":
    main()
