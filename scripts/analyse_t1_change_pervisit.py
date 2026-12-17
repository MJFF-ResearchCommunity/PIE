"""Pre-registered test of change over time from PIE's per-visit (cross-sectional) T1 volumes
(documentation/preregistration_t1_change_pervisit.md).

Sample: PPMI participants with repeat T1 visits on the scanner of their first visit. PIE holds no control with a
follow-up T1, so the sample is patients and prodromal participants. Reads ``fastsurfer_idps.csv`` (and the pre-11-Oct
table for the same-day pairs); processes no image.

Gates:
  1. noise      the measurement noise between visits (residuals around each participant's own line, 3 or more
                visits), as a mean absolute % difference per hemisphere, is no larger than the published
                across-session error of FreeSurfer's cross-sectional stream: the 95 % CI of the ratio ends at or
                below 1 for the median over seven structures, for hippocampus and for lateral ventricles
  2. step       the first visit does not sit off the line through the later visits: the 95 % CI of the mean
                step lies inside +-1.5 % of the volume, hippocampus and lateral ventricles (left + right)
  3. change     the median annualised change lies in its pre-specified window and its 95 % CI excludes 0:
                hippocampus and lateral ventricles (left + right)

    PYTHONPATH=. python scripts/analyse_t1_change_pervisit.py --derived D --ppmi P --out <dir>     # once: refuses a second result
    PYTHONPATH=. python scripts/analyse_t1_change_pervisit.py --synthetic --out <dir>               # dry run: every value fake
    PYTHONPATH=. python scripts/analyse_t1_change_pervisit.py --calibrate 200 --out <dir>           # synthetic scenarios
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED, B, MIN_SPAN = 20261215, 2000, 0.75
MIN_THREE, MIN_RATE = 40, 100                    # fewer participants than this: the gate cannot be judged, the script stops
STRUCT = ["Putamen", "Caudate", "Thalamus", "Pallidum", "Hippocampus", "Amygdala", "Lateral_Ventricle"]
KEYS = [f"vol_{s}_{r}" for r in STRUCT for s in ("Left", "Right")] + ["vol_Brain_Stem"]      # the reliability analysis's 15
BILATERAL = STRUCT + ["Brain_Stem"]              # left + right; the brainstem as it is
GATED = ("Hippocampus", "Lateral_Ventricle")
# Jovicich 2013, Table 4: across-session error of FreeSurfer's cross-sectional stream, mean absolute % difference
# relative to the mean, per hemisphere, averaged over eight 3 T sites (sessions a mean 17 days apart)
PUBLISHED_ERROR = {"Hippocampus": 3.26, "Amygdala": 7.03, "Caudate": 2.57, "Putamen": 4.61, "Pallidum": 7.44,
                   "Thalamus": 4.97, "Lateral_Ventricle": 2.35}
STEP_MAX = 1.5                                   # % of the volume
WINDOWS = {"Hippocampus": (-2.0, -0.27), "Lateral_Ventricle": (0.5, 6.0)}      # %/yr, median (sources in the pre-registration)
HEALTHY = {"Hippocampus": -0.84, "Amygdala": -0.81, "Thalamus": -0.69, "Caudate": -0.24, "Putamen": -0.43,
           "Pallidum": -0.40, "Brain_Stem": -0.31, "Lateral_Ventricle": 4.40}    # Fjell 2009, one year, healthy, mean age 76: report only
ABS = 2 / np.sqrt(np.pi)                         # mean |difference| of two scans, per unit of the noise SD of one scan
COHORT = {"Parkinson's Disease": "PD", "Prodromal": "Prodromal", "Healthy Control": "HC"}
USED = ("PD", "Prodromal")
SPAN_BINS = [(0.75, 1.25), (1.25, 2.25), (2.25, 99.0)]
RESULT = "t1_change_result.json"


# ---------------------------------------------------------------------------------------------------- real tables

def frame(v, cov):
    """One row per usable visit from ``manifest.t1_visits`` and ``labels.covariates``: ``pid``, ``cohort``, ``years``
    (since the participant's first visit kept here), ``same_scanner`` (``scanner_id`` equal to that first visit's)
    and the 15 volumes. Counts every exclusion."""
    flow = {"rows": int(len(v)), "participants": int(v["PATNO"].nunique())}
    u = v[v["t1_qc_pass"].astype(bool) & v["SCAN_DATE"].notna()]
    flow["usable_dated_rows"] = int(len(u))
    u = u[u[KEYS].notna().all(axis=1)]
    flow["with_all_15_volumes"] = int(len(u))
    u = u[(u[KEYS] > 0).all(axis=1)]          # an empty label (0 mm3) is a failed segmentation of that structure
    flow["with_all_15_volumes_above_0"] = int(len(u))
    u = u.sort_values(["PATNO", "SCAN_DATE", "IMAGEID"]).drop_duplicates(["PATNO", "SCAN_DATE"])
    flow["one_row_per_visit_day"] = int(len(u))
    u = u.merge(cov[["PATNO", "COHORT"]].drop_duplicates("PATNO"), on="PATNO", how="left")
    cohort = u["COHORT"].map(COHORT).fillna("other")
    first = u.groupby("PATNO")[["SCAN_DATE", "scanner_id"]].transform("first")
    s = pd.DataFrame({"pid": u["PATNO"].to_numpy(), "cohort": cohort.to_numpy(),
                      "years": ((u["SCAN_DATE"] - first["SCAN_DATE"]).dt.days / 365.25).to_numpy(float),
                      "same_scanner": (u["scanner_id"].astype(str) == first["scanner_id"].astype(str)).to_numpy()})
    s[KEYS] = u[KEYS].to_numpy(float)
    return s, flow


def same_day_pairs(derived):
    """The same-day MPRAGE + repeat pairs of the T1 reliability analysis: two usable rows of one participant on one
    real date, in the pre-11-Oct table (where both scans of a day were rows). One row per scan: ``pair``, volumes."""
    from pie.imaging.manifest import QC

    t = pd.read_csv(Path(derived) / "fastsurfer_idps.pre_20261011.csv", low_memory=False)
    t = t[QC["t1"](t).to_numpy()]
    day = pd.to_datetime(t["SCAN_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    t = t.assign(day=day)[day.notna() & ~day.fillna("").str.startswith("9999")]
    t = t[t[KEYS].notna().all(axis=1) & (t[KEYS] > 0).all(axis=1)].sort_values(["PATNO", "day", "IMAGEID"])
    g = t.groupby(["PATNO", "day"])
    t = t[g["IMAGEID"].transform("size") >= 2]
    t = t.groupby(["PATNO", "day"]).head(2)
    pair = t.groupby(["PATNO", "day"]).ngroup()
    out = pd.DataFrame({"pair": pair.to_numpy()})
    out[KEYS] = t[KEYS].to_numpy(float)
    return out


def load(derived, ppmi):
    from pie.imaging.labels import covariates
    from pie.imaging.manifest import t1_visits

    s, flow = frame(t1_visits(derived), covariates(ppmi))
    return s, same_day_pairs(derived), flow


# ------------------------------------------------------------------------------------------------- synthetic data

MEAN = {"Putamen": 4800, "Caudate": 3500, "Thalamus": 7500, "Pallidum": 2000, "Hippocampus": 4000, "Amygdala": 1600,
        "Lateral_Ventricle": 15000, "Brain_Stem": 21000}
# noise SD of one scan, % of the volume, per hemisphere: the disclosed same-day MDC95 / (1.96 * sqrt(2)); pallidum assumed
SAME_DAY_SD = {"Putamen": 1.91, "Caudate": 1.50, "Thalamus": 1.12, "Pallidum": 1.80, "Hippocampus": 1.06, "Amygdala": 2.15,
               "Lateral_Ventricle": 0.74, "Brain_Stem": 1.55}
TRUE_RATE = {"Putamen": -0.45, "Caudate": -0.25, "Thalamus": -0.70, "Pallidum": -0.40, "Hippocampus": -0.90, "Amygdala": -0.80,
             "Lateral_Ventricle": 3.0, "Brain_Stem": -0.30}          # %/yr, the prodromal group; patients 1.2 times as fast


def _name(key):
    return key.replace("vol_Left_", "").replace("vol_Right_", "").replace("vol_", "")


def synthetic(seed=1, noise_k=1.0, step=0.0, rate_scale=1.0, curve=0.0, n=(161, 194), scanner_sd=2.0):
    """Fully synthetic visits (no real value, label, date or identifier) of the planned shape: 2 to 4 visits about
    1 to 4 years apart, known annual change per participant (speeding up by the fraction ``curve`` a year),
    measurement noise ``noise_k`` times the same-day noise, an offset of ``step`` % on every first visit, a scanner
    change in about one participant in six (volumes shift by ``scanner_sd`` % from then on), and 29 same-day pairs."""
    rng = np.random.default_rng(seed)
    rows = []
    cohorts = ["PD"] * n[0] + ["Prodromal"] * n[1]
    for i, c in enumerate(cohorts):
        k = rng.choice([2, 3, 4], p=[0.665, 0.29, 0.045])
        gaps = rng.choice([1.0, 1.5, 2.0], size=k - 1, p=[0.70, 0.10, 0.20]) + rng.normal(0, 0.08, k - 1)
        years = np.r_[0.0, np.cumsum(np.clip(gaps, 0.5, None))]
        change_at = rng.integers(1, k) if rng.random() < (0.13 if k == 2 else 0.23) else k      # first visit on another scanner
        truth = {st: MEAN[st] * rng.normal(1, 0.10) for st in MEAN}
        rate = {st: rate_scale * (1.2 if c == "PD" else 1.0) * (TRUE_RATE[st] + rng.normal(0, 0.6)) for st in MEAN}
        rate["Lateral_Ventricle"] = rate_scale * (1.2 if c == "PD" else 1.0) * (-1.0 + rng.gamma(2.5, 1.6))
        shift = {st: rng.normal(0, scanner_sd) for st in MEAN}
        for j, y in enumerate(years):
            row = {"pid": f"s{i:04d}", "cohort": c, "years": float(y), "same_scanner": bool(j < change_at)}
            for key in KEYS:
                st = _name(key)
                v = truth[st] * (1 + rate[st] / 100 * (y + curve * y ** 2 / 2)) * (1 + (step / 100 if j == 0 else 0.0))
                v *= 1 + (shift[st] / 100 if j >= change_at else 0.0)
                row[key] = v * (1 + rng.normal(0, noise_k * SAME_DAY_SD[st] / 100))
            rows.append(row)
    pairs = []
    for i in range(29):
        truth = {st: MEAN[st] * rng.normal(1, 0.10) for st in MEAN}
        for _ in range(2):
            pairs.append({"pair": i, **{key: truth[_name(key)] * (1 + rng.normal(0, SAME_DAY_SD[_name(key)] / 100)) for key in KEYS}})
    flow = {"synthetic": True, "seed": int(seed), "noise_k": float(noise_k), "step": float(step), "rate_scale": float(rate_scale),
            "curve": float(curve)}
    return pd.DataFrame(rows), pd.DataFrame(pairs), flow


# ------------------------------------------------------------------------------------------------------ statistics

def measures(s):
    """The visits with the left + right sum of each structure added (and the brainstem under its plain name)."""
    out = s.copy()
    for st in STRUCT:
        out[st] = out[f"vol_Left_{st}"] + out[f"vol_Right_{st}"]
    out["Brain_Stem"] = out["vol_Brain_Stem"]
    return out


def _fit(t, y):
    """Straight line per column of ``y`` over ``t`` (centred): coefficients (value at the mean time, slope) and
    residuals."""
    x = np.c_[np.ones(len(t)), t - t.mean()]
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta, y - x @ beta


def noise(m, cols):
    """Measurement noise between visits. For each participant with 3 or more visits, the residual sum of squares
    around their own straight line, in %^2 of their mean volume, and its degrees of freedom (visits - 2)."""
    rss, df = [], []
    for _, g in m.groupby("pid", sort=True):
        if len(g) < 3:
            continue
        y = g[cols].to_numpy(float)
        _, res = _fit(g["years"].to_numpy(float), y)
        rss.append((res ** 2).sum(0) / y.mean(0) ** 2 * 1e4)
        df.append(len(g) - 2)
    return np.array(rss, float).reshape(len(df), len(cols)), np.array(df, float)


def same_day_sd(pairs, cols):
    """Noise SD of one scan from same-day pairs, % of the pair's mean: sqrt(sum d^2 / 2n)."""
    a = pairs.groupby("pair")[cols].first().to_numpy(float)
    b = pairs.groupby("pair")[cols].last().to_numpy(float)
    d = 200 * (a - b) / (a + b)
    return np.sqrt((d ** 2).sum(0) / (2 * len(d))), int(len(d))


def first_visit_step(m, cols):
    """For each participant with 3 or more visits: the first visit minus the value their later visits' straight line
    gives at that time, in % of their mean volume, and a weight (inverse of the variance factor of that
    extrapolation, 1 + 1/m + (t0 - mean t)^2 / Sxx). A first visit that is off the line (a protocol or software
    change after baseline, more motion in a first scan) shows as a mean different from 0."""
    d, w = [], []
    for _, g in m.groupby("pid", sort=True):
        if len(g) < 3:
            continue
        t, y = g["years"].to_numpy(float), g[cols].to_numpy(float)
        tl = t[1:]
        sxx = ((tl - tl.mean()) ** 2).sum()
        if sxx <= 1e-6:
            continue
        beta, _ = _fit(tl, y[1:])
        d.append(100 * (y[0] - (beta[0] + beta[1] * (t[0] - tl.mean()))) / y.mean(0))
        w.append(1 / (1 + 1 / len(tl) + (t[0] - tl.mean()) ** 2 / sxx))
    return np.array(d, float).reshape(len(w), len(cols)), np.array(w, float)


def rates(m, cols, min_span=MIN_SPAN):
    """Annualised change per participant with 2 or more visits spanning ``min_span`` years: the slope of their own
    straight line over all visits, in % of their mean volume per year; and the total change first to last, in %."""
    rows = {}
    for pid, g in m.groupby("pid", sort=True):
        t = g["years"].to_numpy(float)
        if len(g) < 2 or t.max() - t.min() < min_span:
            continue
        y = g[cols].to_numpy(float)
        beta, _ = _fit(t, y)
        rows[pid] = {"cohort": g["cohort"].iloc[0], "span": float(t.max() - t.min()), "visits": int(len(g)),
                     **dict(zip(cols, 100 * beta[1] / y.mean(0))),
                     **{f"total_{c}": x for c, x in zip(cols, 100 * (y[-1] - y[0]) / y.mean(0))}}
    return pd.DataFrame.from_dict(rows, orient="index")


def _median_ci(x, rng, b):
    x = np.asarray(x, float)
    boot = np.median(x[rng.integers(0, len(x), (b, len(x)))], axis=1)
    return {"n": int(len(x)), "median": float(np.median(x)), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "mean": float(x.mean()), "sd": float(x.std(ddof=1))}


def common_intercept(m, col, rng, b):
    """Reported: % change since the first visit against years since it, every later visit, one intercept and a slope
    per cohort (participants resampled for the CI). An intercept away from 0 is a step; unlike ``first_visit_step``
    it also moves when participants followed for longer change at another rate."""
    g = m.groupby("pid")
    first = g[col].transform("first")
    later = m[m["years"] > g["years"].transform("min")]
    y = 100 * (later[col] - first[later.index]) / first[later.index]
    x = np.c_[np.ones(len(later)), *[np.where(later["cohort"].eq(c), later["years"], 0.0) for c in USED]]
    pid = later["pid"].to_numpy()
    est = np.linalg.lstsq(x, y.to_numpy(float), rcond=None)[0]
    ids = np.unique(pid)
    where = {p: np.flatnonzero(pid == p) for p in ids}
    boot = []
    for _ in range(min(b, 500)):
        rows = np.concatenate([where[p] for p in rng.choice(ids, len(ids))])
        boot.append(np.linalg.lstsq(x[rows], y.to_numpy(float)[rows], rcond=None)[0][0])
    return {"intercept": float(est[0]), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "slope_per_cohort": {c: float(v) for c, v in zip(USED, est[1:])}, "n_visits": int(len(later))}


def reading(res):
    """The three gates and the outcome fixed in the pre-registration."""
    n, st, ch = res["noise"], res["first_visit_step"], res["annual_change"]
    gates = {"noise": bool(n["median_ratio_ci95"][1] <= 1 and all(n["per_structure"][s]["ratio_ci95"][1] <= 1 for s in GATED)),
             "step": bool(all(-STEP_MAX <= st[s]["ci95"][0] and st[s]["ci95"][1] <= STEP_MAX for s in GATED)),
             "change": bool(all(WINDOWS[s][0] <= ch[s]["median"] <= WINDOWS[s][1] and not ch[s]["ci95"][0] <= 0 <= ch[s]["ci95"][1]
                                for s in GATED))}
    if all(gates.values()):
        outcome = "validated for group-level change"
    elif gates["step"] and gates["change"]:
        outcome = "validated for group-level change, noisier than the published benchmark"
    else:
        outcome = "not validated"
    return {"outcome": outcome, "gates": gates, "step_max": STEP_MAX, "windows": {k: list(v) for k, v in WINDOWS.items()},
            "published_error": PUBLISHED_ERROR}


def analyse(s, pairs, flow, b=B):
    rng = np.random.default_rng(SEED)
    m = measures(s).sort_values(["pid", "years"]).reset_index(drop=True)
    per = m.groupby("pid").agg(cohort=("cohort", "first"), visits=("years", "size"))
    flow = {**flow, "participants_by_cohort": per["cohort"].value_counts().to_dict(),
            "with_2_or_more_visits": per[per["visits"] >= 2]["cohort"].value_counts().to_dict()}
    m = m[m["cohort"].isin(USED)]
    ss = m[m["same_scanner"]]
    ss = ss[ss.groupby("pid")["pid"].transform("size") >= 2]
    n_vis = ss.groupby("pid").agg(cohort=("cohort", "first"), visits=("years", "size"), span=("years", lambda t: t.max() - t.min()))
    flow["same_scanner_2_or_more_visits"] = n_vis["cohort"].value_counts().to_dict()
    flow["same_scanner_3_or_more_visits"] = n_vis[n_vis["visits"] >= 3]["cohort"].value_counts().to_dict()
    flow["same_scanner_spanning_min_span"] = n_vis[n_vis["span"] >= MIN_SPAN]["cohort"].value_counts().to_dict()
    flow["visits_per_participant_same_scanner"] = {int(k): int(v) for k, v in n_vis["visits"].value_counts().sort_index().items()}
    changed = m[m["pid"].isin(m.loc[~m["same_scanner"], "pid"])]           # every visit of a participant whose scanner changed
    flow["participants_with_a_scanner_change"] = int(changed["pid"].nunique())
    res = {"flow": flow}

    # Gate 1: noise between visits
    cols = KEYS + BILATERAL
    rss, df = noise(ss, cols)
    if len(df) < MIN_THREE:
        raise SystemExit(f"{len(df)} participants with 3 or more same-scanner visits, fewer than {MIN_THREE}: gates 1 and 2 cannot be judged")
    idx = rng.integers(0, len(df), (b, len(df)))
    sig = np.sqrt(rss.sum(0) / df.sum())
    sig_b = np.sqrt(rss[idx].sum(1) / df[idx].sum(1)[:, None])
    keep = rss / df[:, None] <= np.quantile(rss / df[:, None], 0.95, axis=0)        # reported: without the most deviant 5 %
    sig_trim = np.sqrt((rss * keep).sum(0) / (df[:, None] * keep).sum(0))
    sd_day, n_pairs = same_day_sd(pairs, KEYS) if len(pairs) else (np.full(len(KEYS), np.nan), 0)
    at = {c: i for i, c in enumerate(cols)}
    per_s = {}
    for st in STRUCT:
        i, j = at[f"vol_Left_{st}"], at[f"vol_Right_{st}"]
        err, err_b = ABS * (sig[i] + sig[j]) / 2, ABS * (sig_b[:, i] + sig_b[:, j]) / 2
        day = ABS * (sd_day[i] + sd_day[j]) / 2
        per_s[st] = {"error_abs_pct": float(err), "ci95": [float(v) for v in np.percentile(err_b, [2.5, 97.5])],
                     "published": PUBLISHED_ERROR[st], "ratio_to_published": float(err / PUBLISHED_ERROR[st]),
                     "ratio_ci95": [float(v) for v in np.percentile(err_b / PUBLISHED_ERROR[st], [2.5, 97.5])],
                     "error_abs_pct_without_top_5pct": float(ABS * (sig_trim[i] + sig_trim[j]) / 2),
                     "same_day_error_abs_pct": float(day), "ratio_to_same_day": float(err / day) if day > 0 else None}
    ratios = np.array([per_s[st]["ratio_to_published"] for st in STRUCT])
    med_b = np.median(np.stack([ABS * (sig_b[:, at[f"vol_Left_{st}"]] + sig_b[:, at[f"vol_Right_{st}"]]) / 2 / PUBLISHED_ERROR[st]
                                for st in STRUCT], axis=1), axis=1)
    res["noise"] = {"participants": int(len(df)), "degrees_of_freedom": int(df.sum()), "same_day_pairs": n_pairs,
                    "median_ratio_to_published": float(np.median(ratios)),
                    "median_ratio_ci95": [float(v) for v in np.percentile(med_b, [2.5, 97.5])], "per_structure": per_s,
                    "per_measure": {c: {"sd_one_scan_pct": float(sig[at[c]]), "mdc95_between_visits_pct": float(1.96 * np.sqrt(2) * sig[at[c]]),
                                        "mdc95_same_day_pct": float(1.96 * np.sqrt(2) * sd_day[KEYS.index(c)]) if c in KEYS and n_pairs else None}
                                    for c in cols}}

    # Gate 2: the first visit against the line through the later ones
    d, w = first_visit_step(ss, BILATERAL)
    idx = rng.integers(0, len(w), (b, len(w)))
    res["first_visit_step"] = {}
    for k, st in enumerate(BILATERAL):
        boot = (w[idx] * d[idx, k]).sum(1) / w[idx].sum(1)
        res["first_visit_step"][st] = {"n": int(len(w)), "mean": float((w * d[:, k]).sum() / w.sum()),
                                       "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
                                       "unweighted_median": float(np.median(d[:, k]))}

    # Gate 3: annualised change
    r = rates(ss, BILATERAL)
    if len(r) < MIN_RATE:
        raise SystemExit(f"{len(r)} participants spanning {MIN_SPAN} years on one scanner, fewer than {MIN_RATE}: gate 3 cannot be judged")
    res["annual_change"] = {st: {**_median_ci(r[st], rng, b), "window": list(WINDOWS[st]) if st in WINDOWS else None,
                                 "healthy_published": HEALTHY[st]} for st in BILATERAL}
    res["annual_change_by_cohort"] = {c: {st: _median_ci(g[st], rng, b) for st in BILATERAL} for c, g in r.groupby("cohort")}
    diff = {}
    for st in BILATERAL:
        p, q = (r.loc[r["cohort"].eq(c), st].to_numpy(float) for c in USED)
        boot = np.median(p[rng.integers(0, len(p), (b, len(p)))], axis=1) - np.median(q[rng.integers(0, len(q), (b, len(q)))], axis=1)
        diff[st] = {"pd_minus_prodromal_median": float(np.median(p) - np.median(q)), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}
    res["pd_minus_prodromal"] = diff
    res["span_years"] = {"median": float(r["span"].median()), "min": float(r["span"].min()), "max": float(r["span"].max())}
    # per group, to detect a 25 % slowing of the mean annualised change (two-sided 5 %, 80 % power), from these rates
    res["participants_per_group_for_25pct_slowing"] = {
        st: int(np.ceil(2 * (1.96 + 0.8416) ** 2 * r[st].var(ddof=1) / (0.25 * r[st].mean()) ** 2)) if abs(r[st].mean()) > 1e-6 else None
        for st in BILATERAL}

    # Reported, no gate
    res["total_change_by_span"] = {st: {f"{lo:g}-{hi:g}": {"n": int(k.sum()), "median_total_pct": float(r.loc[k, f"total_{st}"].median()) if k.sum() else None,
                                                             "sd_annualised": float(r.loc[k, st].std(ddof=1)) if k.sum() > 1 else None}
                                        for lo, hi in SPAN_BINS for k in [(r["span"] >= lo) & (r["span"] < hi)]} for st in GATED}
    res["common_intercept"] = {st: common_intercept(ss, st, rng, b) for st in GATED}
    mdc = {st: res["noise"]["per_measure"][st]["mdc95_between_visits_pct"] for st in BILATERAL}
    res["individual_change_beyond_mdc95"] = {st: {"mdc95_between_visits_pct": float(mdc[st]),
                                                  "share_of_participants": float((r[f"total_{st}"].abs() > mdc[st]).mean())} for st in BILATERAL}
    rc = rates(changed, BILATERAL) if len(changed) else pd.DataFrame()
    res["scanner_change"] = {"participants": int(len(rc)),
                             "per_structure": {st: {"median": float(rc[st].median()), "sd": float(rc[st].std(ddof=1)),
                                                    "sd_same_scanner": float(r[st].std(ddof=1))} for st in BILATERAL} if len(rc) > 2 else {}}
    res["reading"] = reading(res)
    return res


# ------------------------------------------------------------------------------------------------------ calibration

SCENARIOS = {"as planned": {}, "noise x1.5": {"noise_k": 1.5}, "noise x2": {"noise_k": 2.0}, "noise x2.5": {"noise_k": 2.5},
             "noise x3": {"noise_k": 3.0}, "noise x4": {"noise_k": 4.0},
             "step +1 %": {"step": 1.0}, "step +1.5 %": {"step": 1.5}, "step +2 %": {"step": 2.0}, "step -2 %": {"step": -2.0},
             "step +3 %": {"step": 3.0}, "noise x2 and step +2 %": {"noise_k": 2.0, "step": 2.0},
             "change speeding up 5 % a year": {"curve": 0.05}, "noise x2, speeding up 5 % a year": {"noise_k": 2.0, "curve": 0.05},
             "change speeding up 20 % a year": {"curve": 0.2},
             "no change": {"rate_scale": 0.0}, "half the change": {"rate_scale": 0.5}, "twice the change": {"rate_scale": 2.0}}


def _one(job):
    name, seed, b = job
    s, pairs, flow = synthetic(seed, **SCENARIOS[name])
    res = analyse(s, pairs, flow, b=b)
    return {"scenario": name, "seed": seed, "outcome": res["reading"]["outcome"], **{f"gate_{k}": v for k, v in res["reading"]["gates"].items()},
            "median_ratio": res["noise"]["median_ratio_to_published"],
            **{f"ratio_{st}": res["noise"]["per_structure"][st]["ratio_to_published"] for st in GATED},
            **{f"step_{st}": res["first_visit_step"][st]["mean"] for st in GATED},
            **{f"rate_{st}": res["annual_change"][st]["median"] for st in GATED}}


def calibrate(n_sets, out, workers=1, b=300):
    """Synthetic sets of the planned shape under each scenario: how often each gate holds."""
    jobs = [(name, seed, b) for name in SCENARIOS for seed in range(1, n_sets + 1)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            rows = pool.map(_one, jobs, chunksize=4)
    else:
        rows = [_one(j) for j in jobs]
    t = pd.DataFrame(rows)
    t.to_csv(out / "calibration.csv", index=False)
    for name, g in t.groupby("scenario", sort=False):
        print(f"synthetic calibration, {name} ({len(g)} sets): gates hold noise {g['gate_noise'].mean():.2f}, step {g['gate_step'].mean():.2f}, "
              f"change {g['gate_change'].mean():.2f}; outcomes {g['outcome'].value_counts().to_dict()}")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--derived")
    ap.add_argument("--ppmi")
    ap.add_argument("--synthetic", action="store_true", help="dry run on fully synthetic data (reads nothing real)")
    ap.add_argument("--calibrate", type=int, default=0, help="synthetic sets per scenario")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.calibrate:
        return calibrate(a.calibrate, out, a.workers)
    target = out / ("synthetic_result.json" if a.synthetic else RESULT)
    if not a.synthetic:
        if target.exists():
            raise SystemExit(f"{target} exists: this analysis runs once. A rerun is a new, dated pre-registration")
        if not (a.derived and a.ppmi):
            raise SystemExit("--derived and --ppmi are needed (or --synthetic)")
    s, pairs, flow = synthetic(a.seed) if a.synthetic else load(a.derived, a.ppmi)
    res = analyse(s, pairs, flow)
    target.write_text(json.dumps(res, indent=1, default=str))
    tag = "synthetic dry run: " if a.synthetic else ""
    n, st, ch, rd = res["noise"], res["first_visit_step"], res["annual_change"], res["reading"]
    print(f"{tag}noise between visits: median ratio to the published error {n['median_ratio_to_published']:.2f} "
          f"({n['participants']} participants; " + ", ".join(f"{s_} {n['per_structure'][s_]['error_abs_pct']:.2f} % vs {PUBLISHED_ERROR[s_]:.2f}" for s_ in GATED) + ")")
    print(f"{tag}first-visit step: " + ", ".join(f"{s_} {st[s_]['mean']:+.2f} % [{st[s_]['ci95'][0]:+.2f}, {st[s_]['ci95'][1]:+.2f}]" for s_ in GATED))
    print(f"{tag}annualised change, median: " + ", ".join(f"{s_} {ch[s_]['median']:+.2f} %/yr [{ch[s_]['ci95'][0]:+.2f}, {ch[s_]['ci95'][1]:+.2f}] (n {ch[s_]['n']})" for s_ in GATED))
    print(f"{tag}gates {rd['gates']} -> {rd['outcome'].upper()}")
    return res


if __name__ == "__main__":
    main()
