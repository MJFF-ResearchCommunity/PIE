"""Pre-registered test of PIE's T1 path on open data of adults over 50 (documentation/preregistration_open_older.md).

Data (OpenNeuro, CC0), downloaded 17 December 2026, the participants with two or more T1w images:
  PAN   Precision Aging Network (ds007522): 114 adults aged 50 to 79, 234 T1w sessions on one Siemens Skyra, dated
        by each session's scans.tsv (acq_time): 114 baseline, 14 repeat visits 7 to 51 days later, 94 + 12 follow-ups
        two to three years later.
  DLBS  Dallas Lifespan Brain Study (ds004856): 314 adults aged 21 to 97 with two or three waves four to five years
        apart, Philips, undated (age at each wave in participants.tsv); ten sessions hold a second T1w run.
PIE's own commands read both BIDS folders. PIE keeps one T1 per visit day, so DLBS is given to it as two views made
of links (no image changed): every session's run 1, and the ten run-2 images.

Parts (each has its own outcome):
  A  dated sessions (PAN). A1: at least 95 % of the 234 sessions end with a usable row (T1 QC pass and an eTIV).
     A2: for every row PIE wrote, its scan date equals the scans.tsv date, its visit order equals the dates' order and
     its years from baseline equal the dates' difference (within a day); each participant's first session date
     equals participants.tsv's baseline_scan_datetime. Outcome of A: A1 and A2.
  A3 change over two years (PAN), its own outcome: from baseline to the last follow-up on the same scanner, the
     median annualised change of the hippocampus lies in [-2.0, -0.27] %/yr and of the lateral ventricles in
     [0.5, 6.0] %/yr (the frozen change test's windows), each with a 95 % CI that excludes 0. Nearly every pair spans
     the scanner's software upgrade (VE11 to XA30, December 2024).
  B  repeat scans of adults over 50: PAN's 14 repeat baseline visits, 7 to 51 days later on the same scanner and
     software. The error between the two scans, as a mean absolute % difference per hemisphere, against the
     published error of FreeSurfer's cross-sectional stream in adults aged 50 to 80 (Jovicich 2013, the travelling
     test's gate 1b): the 95 % CI of the ratio ends at or below 1 for the median over the six grey structures and for
     the hippocampus. Fewer than 12 usable pairs: not tested. The lateral ventricles have a line of their own.
     DLBS's ten second runs, taken because the first had motion, are reported beside it with no gate.
  C  a check of eTIV against brain mask volume: robust z of log(eTIV / MaskVol), adjusted for age (Theil-Sen line),
     beyond 3, within each dataset. Truth from the same person's other scans: a scan more than 10 % from them failed;
     within 3 %, consistent. C1: at least 80 % of failures flagged, tested when there are at least 8; C2: at most 2 %
     of consistent scans flagged.

    PYTHONPATH=. python scripts/analyse_open_older.py views --data <data dir> --views <views dir>
    PYTHONPATH=. python scripts/analyse_open_older.py analyse --data <data dir> --work <work root> --out <dir>   # once
    PYTHONPATH=. python scripts/analyse_open_older.py analyse --synthetic --out <dir>                            # dry run
    PYTHONPATH=. python scripts/analyse_open_older.py calibrate --draws 50 --out <dir>                           # scenarios
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))


def _frozen(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _frozen("analyse_t1_change_pervisit")     # the frozen change test: structures, published error, change windows

SEED, B = 20261217, 2000
PAN, DLBS = "ds007522", "ds004856"
RUN1, RUN2 = f"{DLBS}_run1", f"{DLBS}_run2"     # the two link views of DLBS
STRUCT = cp.STRUCT                              # putamen, caudate, thalamus, pallidum, hippocampus, amygdala, lateral ventricle
GREY = [s for s in STRUCT if s != "Lateral_Ventricle"]
PUBLISHED_ERROR = cp.PUBLISHED_ERROR            # Jovicich 2013, Table 4: mean absolute % difference per hemisphere
WINDOWS = cp.WINDOWS                            # %/yr: hippocampus (-2.0, -0.27), lateral ventricles (0.5, 6.0)
COMPLETE = 0.95                                 # A1
ONE_DAY = 1.0 / 365.25                          # A2: years
MIN_FOLLOW_YEARS = 1.0                          # A3: a follow-up counts from a year after baseline
MIN_PAIRS = 12                                  # B: PAN's repeat pairs
CHECK_Z, FAIL, CONSISTENT, OTHERS_AGREE = 3.0, 0.10, 0.03, 0.05   # C
SENSITIVITY, MIN_FAILURES, FALSE_FLAGS = 0.80, 8, 0.02            # C1, C2
ROOT_FILES = ("dataset_description.json", "participants.tsv", "participants.json", "README", "CHANGES")
PATH_RE = re.compile(r"(sub-[^/_]+)/(ses-[^/_]+)/anat/[^/]*_T1w\.nii\.gz$")
RUN_RE = re.compile(r"_run-(\d+)_")


# ---------------------------------------------------------------------------------------------------- views
def views(data, out):
    """Two views of DLBS made of links: every session's run-1 T1w (with its sidecar), and the run-2 T1w images."""
    src, out = Path(data) / DLBS, Path(out)
    counts = {}
    for name, run in ((RUN1, "1"), (RUN2, "2")):
        v = out / name
        if v.exists():
            raise SystemExit(f"{v} exists: views are made once")
        n = 0
        for f in ROOT_FILES:
            if (src / f).exists():
                v.mkdir(parents=True, exist_ok=True)
                os.symlink((src / f).resolve(), v / f)
        for nii in sorted(src.glob("sub-*/ses-*/anat/*_T1w.nii.gz")):
            m = re.search(r"_run-(\d+)_", nii.name)
            if (m.group(1) if m else "1") != run:
                continue
            for p in (nii, nii.with_name(nii.name[:-7] + ".json")):
                if p.exists():
                    dst = v / p.relative_to(src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(p.resolve(), dst)
            n += 1
        counts[name] = n
    return counts


# ---------------------------------------------------------------------------------------------------- reading
def _pie_rows(work):
    """PIE's rows of one work folder, one per image: sub, ses, run, QC, volumes, eTIV, MaskVol and (for dated data)
    ``manifest.t1_visits``'s date fields. Failed rows keep their identifiers; their measures are NaN."""
    from pie.imaging.manifest import t1_visits

    work = Path(work)
    sess = pd.read_csv(work / "sessions.csv", dtype={"image_id": str, "participant_id": str})
    p = work / "fastsurfer_idps.csv"
    if not p.exists() or p.stat().st_size <= 2:
        return pd.DataFrame(columns=["IMAGEID", "sub", "ses", "run", "t1_qc_pass"]), {"indexed": int(len(sess)), "segmented": 0}
    v = t1_visits(work)
    v["IMAGEID"] = v["IMAGEID"].astype(str)
    v = v.merge(sess[["image_id", "member_prefix"]].rename(columns={"image_id": "IMAGEID"}), on="IMAGEID", how="left")
    parts = v["member_prefix"].astype(str).str.extract(PATH_RE)
    v["sub"], v["ses"] = parts[0], parts[1]
    v["run"] = v["member_prefix"].astype(str).str.extract(RUN_RE)[0].fillna("1")
    v["usable"] = v["t1_qc_pass"].astype(bool) & (pd.to_numeric(v["eTIV"], errors="coerce") > 0)
    for s in STRUCT:
        v[s] = v[f"vol_Left_{s}"] + v[f"vol_Right_{s}"]
    return v, {"indexed": int(len(sess)), "segmented": int(len(v)), "qc_pass": int(v["t1_qc_pass"].sum()), "usable": int(v["usable"].sum())}


def _pan_truth(root):
    """Every PAN T1w image: sub, ses, the scans.tsv date, the participants.tsv baseline date and age."""
    root = Path(root)
    part = pd.read_csv(root / "participants.tsv", sep="\t", dtype=str).set_index("participant_id")
    rows = []
    for nii in sorted(root.glob("sub-*/ses-*/anat/*_T1w.nii.gz")):
        sub, ses = nii.parts[-4], nii.parts[-3]
        sc = next(iter(nii.parents[1].glob("*_scans.tsv")), None)
        t = pd.read_csv(sc, sep="\t") if sc else pd.DataFrame(columns=["filename", "acq_time"])
        hit = t[t["filename"].astype(str).str.endswith(f"anat/{nii.name}")]
        rows.append({"sub": sub, "ses": ses, "date": pd.to_datetime(hit["acq_time"].iloc[0] if len(hit) else None, errors="coerce").normalize(),
                     "baseline_date": pd.to_datetime(part.loc[sub, "baseline_scan_datetime"], errors="coerce").normalize() if sub in part.index else pd.NaT,
                     "baseline_age": pd.to_numeric(part.loc[sub, "age"], errors="coerce") if sub in part.index else np.nan})
    return pd.DataFrame(rows)


def _dlbs_truth(root):
    root = Path(root)
    part = pd.read_csv(root / "participants.tsv", sep="\t", dtype=str).set_index("participant_id")
    rows = []
    for nii in sorted(root.glob("sub-*/ses-*/anat/*_T1w.nii.gz")):
        sub, ses = nii.parts[-4], nii.parts[-3]
        m = re.search(r"_run-(\d+)_", nii.name)
        wave = ses.replace("ses-wave", "")
        rows.append({"sub": sub, "ses": ses, "run": m.group(1) if m else "1",
                     "age": pd.to_numeric(part.loc[sub, f"AgeMRI_W{wave}"], errors="coerce") if sub in part.index else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- statistics
def _boot(n, seed=SEED, b=B):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def _ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def _wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


# ---------------------------------------------------------------------------------------------------- part A
def part_a(pie, truth):
    """Dated sessions: completeness, dates as the dataset gives them, two-year change."""
    out = {"sessions_in_data": int(len(truth))}
    d = truth.merge(pie, on=["sub", "ses"], how="left", suffixes=("", "_pie"))
    d["usable"] = d["usable"].fillna(False).astype(bool)
    out["usable"] = int(d["usable"].sum())
    out["A1"] = {"share": float(d["usable"].mean()), "bar": COMPLETE, "pass": bool(d["usable"].mean() >= COMPLETE),
                 "by_session": d.groupby("ses")["usable"].agg(["sum", "size"]).astype(int).apply(list, axis=1).to_dict()}
    u = d[d["usable"]].copy()
    w = d[d["IMAGEID"].notna()].copy()                        # every row PIE wrote, QC pass or not
    qc = w[w["t1_qc_pass"].astype(bool)]
    first = qc.sort_values("date").groupby("sub")["date"].first()               # PIE's baseline: earliest QC-passing visit
    years_true = (w["date"] - w["sub"].map(first)).dt.days / 365.25
    rank_true = w.sort_values(["sub", "date"]).groupby("sub").cumcount()
    has_base = w["sub"].isin(first.index)
    checks = {
        "scan_date_equals_scans_tsv": int((pd.to_datetime(w["SCAN_DATE"]).dt.normalize() == w["date"]).sum()),
        "visit_order_as_dates": int((w["visit_index"] == rank_true.reindex(w.index)).sum()),
    }
    years_ok = int(((w["years_from_bl"] - years_true).abs() <= ONE_DAY)[has_base].sum())
    earliest = w.sort_values("date").drop_duplicates("sub").set_index("sub")     # whole rows: groupby.first mixes rows
    base_ok = pd.to_datetime(earliest["SCAN_DATE"]).dt.normalize() == earliest["baseline_date"]
    out["A2"] = {"rows": int(len(w)), **checks, "rows_with_a_baseline": int(has_base.sum()), "years_from_baseline_within_a_day": years_ok,
                 "participants": int(len(earliest)), "first_session_date_equals_participants_tsv": int(base_ok.sum()),
                 "pass": bool(len(w) > 0 and all(v == len(w) for v in checks.values()) and years_ok == int(has_base.sum())
                              and bool(base_ok.all()))}
    # A3: baseline (the first usable session) to the last usable session at least a year later, same scanner
    rows = []
    for sub, g in u.sort_values("date").groupby("sub"):
        b, later = g.iloc[0], g[(g["years_from_bl"] >= MIN_FOLLOW_YEARS) & (g["scanner_id"] == g.iloc[0]["scanner_id"])]
        if len(later):
            f = later.iloc[-1]
            yrs = f["years_from_bl"] - b["years_from_bl"]
            rows.append({"sub": sub, "years": yrs, "software_changed": str(f.get("SoftwareVersions")) != str(b.get("SoftwareVersions")),
                         **{s: 100 * (f[s] / b[s] - 1) / yrs for s in STRUCT}})
    ch = pd.DataFrame(rows)
    a3 = {"participants": int(len(ch)), "median_years": float(ch["years"].median()) if len(ch) else None,
          "software_version_changed": int(ch["software_changed"].sum()) if len(ch) else 0,
          "other_participants_with_a_follow_up_on_another_scanner": int(sum(
              ((g["years_from_bl"] >= MIN_FOLLOW_YEARS) & (g["scanner_id"] != g.sort_values("date").iloc[0]["scanner_id"])).any()
              for _, g in u.groupby("sub")))}
    ok = len(ch) >= 10
    for s, (lo, hi) in WINDOWS.items():
        if not ok:
            a3[s] = {"median": None, "ci": None, "window": [lo, hi], "pass": False}
            continue
        x = ch[s].to_numpy()
        med = float(np.median(x))
        ci = _ci(np.median(x[_boot(len(x))], axis=1))
        a3[s] = {"median": med, "ci": ci, "window": [lo, hi],
                 "pass": bool(lo <= med <= hi and (ci[1] < 0 if hi < 0 else ci[0] > 0))}
    a3["reported"] = {s: float(ch[s].median()) for s in STRUCT if s not in WINDOWS} if ok else {}
    a3["pass"] = bool(ok and all(a3[s]["pass"] for s in WINDOWS))
    a3["outcome"] = "as expected" if a3["pass"] else ("not judged: fewer than 10 participants" if not ok else "not as expected")
    out["A3"] = a3
    out["outcome"] = "validated" if out["A1"]["pass"] and out["A2"]["pass"] else "not validated"
    return out


# ---------------------------------------------------------------------------------------------------- part B
def pairs_of(pan, run1, run2, dlbs_truth):
    """The repeat pairs, aged 50 and over: PAN baseline and its repeat visit (ses-02, within 90 days); DLBS run 1 and
    run 2 of the same session. Both scans usable. Returns the pairs (one row each, a_<s>/b_<s> volumes) and the flow."""
    keys = [f"vol_{h}_{s}" for s in STRUCT for h in ("Left", "Right")] + ["eTIV"]
    flow, rows = {}, []
    p = pan.set_index(["sub", "ses"])
    subs = sorted({s for s, ses in p.index if ses == "ses-02"})
    flow["pan_repeat_visits"] = len(subs)
    for sub in subs:
        a, b = p.loc[(sub, "ses-01")] if (sub, "ses-01") in p.index else None, p.loc[(sub, "ses-02")]
        if a is None or not (a["usable"] and b["usable"]):
            continue
        if not abs(b["years_from_bl"] - a["years_from_bl"]) * 365.25 <= 90:      # unknown or longer: not a repeat
            continue
        rows.append({"dataset": PAN, "sub": sub, **{f"a_{k}": a[k] for k in keys}, **{f"b_{k}": b[k] for k in keys}})
    r1, r2 = run1.set_index(["sub", "ses"]), run2.set_index(["sub", "ses"])
    age = dlbs_truth[dlbs_truth["run"] == "1"].set_index(["sub", "ses"])["age"]
    flow["dlbs_second_runs"] = int(len(r2))
    for key, b in r2.iterrows():
        a = r1.loc[key] if key in r1.index else None
        if a is None or not (a["usable"] and b["usable"]) or not age.get(key, np.nan) >= 50:
            continue
        rows.append({"dataset": DLBS, "sub": key[0], **{f"a_{k}": a[k] for k in keys}, **{f"b_{k}": b[k] for k in keys}})
    d = pd.DataFrame(rows)
    flow["usable_pairs"] = int(len(d))
    flow["by_dataset"] = d["dataset"].value_counts().to_dict() if len(d) else {}
    return d, flow


def _pair_errors(d):
    """Per structure, one value per pair: the absolute % difference between the two scans (relative to their mean),
    averaged over the two hemispheres. And eTIV's absolute % difference."""
    diff = {}
    for s in STRUCT:
        per_side = [100 * (d[f"b_vol_{h}_{s}"] - d[f"a_vol_{h}_{s}"]).abs() / ((d[f"a_vol_{h}_{s}"] + d[f"b_vol_{h}_{s}"]) / 2)
                    for h in ("Left", "Right")]
        diff[s] = ((per_side[0] + per_side[1]) / 2).to_numpy(float)
    etiv = (100 * (d["b_eTIV"] - d["a_eTIV"]).abs() / ((d["a_eTIV"] + d["b_eTIV"]) / 2)).to_numpy(float)
    return diff, etiv


def _motion_line(d, qc):
    """DLBS: the first run (motion) against its repeat. Reported, no gate."""
    out = {"pairs": int(len(d)), **qc}
    if len(d):
        diff, etiv = _pair_errors(d)
        out.update({"error_pct": {s: float(diff[s].mean()) for s in STRUCT},
                    "ratio": {s: float(diff[s].mean() / PUBLISHED_ERROR[s]) for s in STRUCT},
                    "median_ratio_six_grey": float(np.median([diff[s].mean() / PUBLISHED_ERROR[s] for s in GREY])),
                    "etiv_mean_abs_pct": float(etiv.mean())})
    return out


def part_b(d, flow, motion_qc=None):
    out = {"flow": flow, "motion_repeats_reported": _motion_line(d[d["dataset"] == DLBS], motion_qc or {})}
    d = d[d["dataset"] == PAN]
    if len(d) < MIN_PAIRS:
        out["outcome"] = f"not tested: {len(d)} usable PAN pairs, fewer than {MIN_PAIRS}"
        return out
    n = len(d)
    diff, etiv = _pair_errors(d)
    idx = _boot(n)
    err = {s: float(diff[s].mean()) for s in STRUCT}
    ratio = {s: err[s] / PUBLISHED_ERROR[s] for s in STRUCT}
    boot_ratio = {s: diff[s][idx].mean(axis=1) / PUBLISHED_ERROR[s] for s in STRUCT}
    med = float(np.median([ratio[s] for s in GREY]))
    med_boot = np.median(np.stack([boot_ratio[s] for s in GREY], axis=1), axis=1)
    med_ci, hip_ci = _ci(med_boot), _ci(boot_ratio["Hippocampus"])
    lv_ci = _ci(boot_ratio["Lateral_Ventricle"])
    out.update({
        "pairs": n,
        "error_pct": err, "published_pct": {s: PUBLISHED_ERROR[s] for s in STRUCT}, "ratio": ratio,
        "median_ratio_six_grey": {"value": med, "ci": med_ci, "pass": bool(med_ci[1] <= 1.0)},
        "hippocampus": {"value": ratio["Hippocampus"], "ci": hip_ci, "pass": bool(hip_ci[1] <= 1.0)},
        "lateral_ventricles_own_line": {"value": ratio["Lateral_Ventricle"], "ci": lv_ci, "within_published": bool(lv_ci[1] <= 1.0)},
        "etiv_mean_abs_pct": float(etiv.mean()), "etiv_max_abs_pct": float(etiv.max()),
        "median_over_pairs_reported": {s: float(np.median(diff[s])) for s in STRUCT},
        "largest_pair_error_pct": {s: float(diff[s].max()) for s in STRUCT},
        "median_ratio_six_grey_leaving_one_pair_out": [float(min(v)), float(max(v))] if (v := [
            np.median([np.delete(diff[s], i).mean() / PUBLISHED_ERROR[s] for s in GREY]) for i in range(n)]) else None,
    })
    out["outcome"] = ("within the published error" if out["median_ratio_six_grey"]["pass"] and out["hippocampus"]["pass"]
                      else "not shown within the published error")
    return out


# ---------------------------------------------------------------------------------------------------- part C
def _z(y, age=None):
    if age is None:
        r = y
    else:
        slope, intercept, _, _ = stats.theilslopes(y, age)
        r = y - (intercept + slope * age)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    return (r - np.median(r)) / mad, float(mad)


def truth_of(g):
    """Per scan of one person (usable scans): 'failure', 'consistent', 'grey' or 'unknown'; and, for a person with
    exactly two scans, whether the pair fails (more than 10 % apart)."""
    e = g["eTIV"].to_numpy(float)
    lab, pair_fail = np.array(["unknown"] * len(e), dtype=object), False
    if len(e) == 2:
        r = e.max() / e.min() - 1
        if r > FAIL:
            pair_fail = True
        elif r <= CONSISTENT:
            lab[:] = "consistent"
        else:
            lab[:] = "grey"
    elif len(e) >= 3:
        for i in range(len(e)):
            o = np.delete(e, i)
            if o.max() / o.min() - 1 > OTHERS_AGREE:
                continue
            dev = abs(e[i] / np.median(o) - 1)
            lab[i] = "failure" if dev > FAIL else "consistent" if dev <= CONSISTENT else "grey"
    return lab, pair_fail


def part_c(frames):
    """``frames``: dataset -> usable scans with sub, age, eTIV, MaskVol."""
    out, tot = {"by_dataset": {}}, {"units": 0, "caught": 0, "consistent": 0, "false": 0}
    plain_tot = {"caught": 0, "false": 0}
    for ds, f in frames.items():
        f = f[(f["eTIV"] > 0) & (f["MaskVol"] > 0) & f["age"].notna()].copy()
        y = np.log(f["eTIV"].to_numpy(float) / f["MaskVol"].to_numpy(float))
        f["z"], sd = _z(y, f["age"].to_numpy(float))
        f["z_plain"], sd_plain = _z(y)
        f["flag"], f["flag_plain"] = f["z"].abs() > CHECK_Z, f["z_plain"].abs() > CHECK_Z
        labels, units = [], []
        for sub, g in f.groupby("sub"):
            lab, pair_fail = truth_of(g)
            labels.append(pd.Series(lab, index=g.index))
            if pair_fail:
                units.append({"kind": "pair", "flagged": bool(g["flag"].any()), "flagged_plain": bool(g["flag_plain"].any())})
        f["truth"] = pd.concat(labels) if labels else pd.Series(dtype=object)
        for _, r in f[f["truth"] == "failure"].iterrows():
            units.append({"kind": "scan", "flagged": bool(r["flag"]), "flagged_plain": bool(r["flag_plain"])})
        u = pd.DataFrame(units, columns=["kind", "flagged", "flagged_plain"])
        cons = f[f["truth"] == "consistent"]
        row = {"usable_scans": int(len(f)), "people": int(f["sub"].nunique()), "robust_sd_pct": 100 * sd, "robust_sd_plain_pct": 100 * sd_plain,
               "flagged": int(f["flag"].sum()), "flagged_plain": int(f["flag_plain"].sum()),
               "truth": f["truth"].value_counts().to_dict(), "failure_units": int(len(u)),
               "failure_units_by_kind": u["kind"].value_counts().to_dict() if len(u) else {},
               "caught": int(u["flagged"].sum()) if len(u) else 0, "caught_plain": int(u["flagged_plain"].sum()) if len(u) else 0,
               "consistent_scans": int(len(cons)), "false_flags": int(cons["flag"].sum()), "false_flags_plain": int(cons["flag_plain"].sum()),
               "flags_with_unknown_truth": int((f["flag"] & f["truth"].isin(["unknown", "grey"])).sum())}
        out["by_dataset"][ds] = row
        tot["units"] += row["failure_units"]; tot["caught"] += row["caught"]
        tot["consistent"] += row["consistent_scans"]; tot["false"] += row["false_flags"]
        plain_tot["caught"] += row["caught_plain"]; plain_tot["false"] += row["false_flags_plain"]
    sens = tot["caught"] / tot["units"] if tot["units"] else float("nan")
    fpr = tot["false"] / tot["consistent"] if tot["consistent"] else float("nan")
    c1_tested = tot["units"] >= MIN_FAILURES
    out["C1"] = {"failure_units": tot["units"], "caught": tot["caught"], "sensitivity": sens, "ci": _wilson(tot["caught"], tot["units"]),
                 "bar": SENSITIVITY, "tested": bool(c1_tested), "pass": bool(c1_tested and sens >= SENSITIVITY)}
    out["C2"] = {"consistent_scans": tot["consistent"], "false_flags": tot["false"], "rate": fpr, "ci": _wilson(tot["false"], tot["consistent"]),
                 "bar": FALSE_FLAGS, "pass": bool(tot["consistent"] > 0 and fpr <= FALSE_FLAGS)}
    out["plain_check_reported"] = {"caught": plain_tot["caught"], "false_flags": plain_tot["false"],
                                   "sensitivity": plain_tot["caught"] / tot["units"] if tot["units"] else None,
                                   "false_flag_rate": plain_tot["false"] / tot["consistent"] if tot["consistent"] else None}
    if not c1_tested:
        out["outcome"] = (f"sensitivity not tested ({tot['units']} failures, fewer than {MIN_FAILURES}); "
                          + ("false flags within the bar" if out["C2"]["pass"] else "false flags above the bar"))
    else:
        out["outcome"] = "supports the check" if out["C1"]["pass"] and out["C2"]["pass"] else "does not support the check"
    return out


# ---------------------------------------------------------------------------------------------------- whole analysis
def analyse(data, work):
    data, work = Path(data), Path(work)
    pan, f_pan = _pie_rows(work / PAN)
    run1, f_r1 = _pie_rows(work / RUN1)
    run2, f_r2 = _pie_rows(work / RUN2)
    pt, dt = _pan_truth(data / PAN), _dlbs_truth(data / DLBS)
    res = {"flow": {PAN: {"t1w_images": int(len(pt)), **f_pan}, RUN1: {"t1w_images": int((dt["run"] == "1").sum()), **f_r1},
                    RUN2: {"t1w_images": int((dt["run"] == "2").sum()), **f_r2}}}
    res["A"] = part_a(pan, pt)
    pairs, pflow = pairs_of(pan.merge(pt[["sub", "ses"]], on=["sub", "ses"]), run1, run2, dt)
    ten = run2[["sub", "ses"]].drop_duplicates()
    r1_ten, r2_ten = run1.merge(ten, on=["sub", "ses"]), run2.merge(ten, on=["sub", "ses"])
    motion_qc = {"first_runs_found": int(len(r1_ten)),
                 "first_run_qc_fail": int((~r1_ten["t1_qc_pass"].astype(bool)).sum()) if len(r1_ten) else 0,
                 "first_run_outlier_flag": int(r1_ten["t1_outlier"].fillna(False).astype(bool).sum()) if "t1_outlier" in r1_ten else 0,
                 "second_run_qc_fail": int((~r2_ten["t1_qc_pass"].astype(bool)).sum()) if len(r2_ten) else 0}
    res["B"] = part_b(pairs, pflow, motion_qc)
    pan_u = pan[pan["usable"]].merge(pt, on=["sub", "ses"], how="left")
    pan_u["age"] = pan_u["baseline_age"] + pan_u["years_from_bl"]
    r1_u = run1[run1["usable"]].merge(dt[dt["run"] == "1"][["sub", "ses", "age"]], on=["sub", "ses"], how="left")
    res["C"] = part_c({PAN: pan_u[["sub", "age", "eTIV", "MaskVol"]], DLBS: r1_u[["sub", "age", "eTIV", "MaskVol"]]})
    return res


# ---------------------------------------------------------------------------------------------------- synthetic
def synthetic(root, seed=1, n_pan=114, n_dlbs=314, failures=(6, 4), noise=1.5, date_error=False, n_repeat=(14, 10),
              fail_size=0.22, ratio_sd=0.025):
    """A fake data tree and fake PIE work folders with the real designs' shape. Every label and value is made up.
    ``noise``: % SD of a volume from one scan to the next; ``fail_size``: how far a failed scan's eTIV is off;
    ``ratio_sd``: the spread of eTIV / brain mask volume between people (log scale); the mask shrinks with age."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    data, work = root / "data", root / "work"
    base_vol = {"Putamen": 4800, "Caudate": 3500, "Thalamus": 7000, "Pallidum": 1900, "Hippocampus": 4000, "Amygdala": 1600,
                "Lateral_Ventricle": 14000}
    slope = {"Hippocampus": -0.9, "Lateral_Ventricle": 2.5}            # %/yr

    def idps_rows(scans):
        size, ratio = np.exp(rng.normal(0, 0.10)), np.exp(rng.normal(0, ratio_sd))      # one person: head size, eTIV / mask
        out = []
        for ses, run, years, age, etiv_factor in scans:
            row = {"IMAGEID": f"B{rng.integers(1e9):010d}", "SCAN_DATE": "9999-01-01", "Manufacturer": "Synthetic",
                   "ManufacturersModelName": "Fake", "DeviceSerialNumber": "0000", "MagneticFieldStrength": 3}
            for s, v in base_vol.items():
                for h in ("Left", "Right"):
                    row[f"vol_{h}_{s}"] = v * (1 + slope.get(s, -0.3) / 100 * years) * (1 + rng.normal(0, noise / 100))
            row["vol_Brain_Stem"] = 20000 * (1 + rng.normal(0, 0.01))
            row["MaskVol"] = 1.45e6 * size * (1 - 0.003 * (age - 55)) * (1 + rng.normal(0, 0.01))
            row["BrainSegVol"] = 1.1e6
            row["eTIV"] = 1.5e6 * size * ratio * etiv_factor * (1 + rng.normal(0, 0.01))
            out.append((ses, run, row))
        return out

    # PAN-shaped: dated
    pdir, pw = data / PAN, work / PAN
    pdir.mkdir(parents=True), pw.mkdir(parents=True)
    t0 = pd.Timestamp("2020-01-06")
    prow, sess, idps = [], [], []
    rep = set(range(n_repeat[0]))
    follow = set(range(n_pan - 94, n_pan))
    follow2 = set(range(n_pan - 12, n_pan))                            # 12 second follow-ups, as in the data
    fail_pan = set(rng.choice(sorted(follow), size=failures[1] // 2, replace=False))
    for i in range(n_pan):
        sub = f"sub-S{i:03d}"
        start = t0 + pd.Timedelta(days=int(rng.integers(0, 900)))
        visits = [("ses-01", start)]
        if i in rep:
            visits.append(("ses-02", start + pd.Timedelta(days=int(rng.integers(7, 52)))))
        if i in follow:
            visits.append(("ses-follow01", start + pd.Timedelta(days=int(rng.integers(709, 1270)))))
        if i in follow2:
            visits.append(("ses-follow02", visits[-1][1] + pd.Timedelta(days=int(rng.integers(120, 300)))))
        age = int(rng.integers(50, 80))
        prow.append({"participant_id": sub, "age": age, "sex": "F", "handedness": "R", "site": "Fake",
                     "baseline_scan_datetime": start.strftime("%Y-%m-%dT10:00:00")})
        scans = [(ses, "1", (d - start).days / 365.25, age + (d - start).days / 365.25,
                  1 - fail_size if (i in fail_pan and ses == "ses-follow01") else 1.0) for ses, d in visits]
        for (ses, _, row), (_, d) in zip(idps_rows(scans), visits):
            rel = f"{sub}/{ses}/anat/{sub}_{ses}_rec-defaced_T1w.nii.gz"
            (pdir / rel).parent.mkdir(parents=True, exist_ok=True)
            (pdir / rel).write_bytes(b"")
            when = d + pd.Timedelta(days=1) if (date_error and i == 0 and ses != "ses-01") else d
            pd.DataFrame({"filename": [f"anat/{sub}_{ses}_rec-defaced_T1w.nii.gz"], "acq_time": [when.strftime("%Y-%m-%dT10:00:00.000000")]}).to_csv(
                pdir / sub / ses / f"{sub}_{ses}_scans.tsv", sep="\t", index=False)
            row.update(PATNO=1000 + i, SCAN_DATE=d.strftime("%Y-%m-%d"))
            sess.append({"image_id": row["IMAGEID"], "participant_id": sub[4:], "member_prefix": rel, "patno": 1000 + i})
            idps.append(row)
    pd.DataFrame(prow).to_csv(pdir / "participants.tsv", sep="\t", index=False)
    pd.DataFrame(sess).to_csv(pw / "sessions.csv", index=False)
    pd.DataFrame(idps).to_csv(pw / "fastsurfer_idps.csv", index=False)

    # DLBS-shaped: undated waves, ten second runs
    ddir = data / DLBS
    ddir.mkdir(parents=True)
    drow = []
    out = {RUN1: ([], []), RUN2: ([], [])}
    three = set(range(179))
    fail3 = set(rng.choice(sorted(three), size=failures[0], replace=False))
    fail2 = set(rng.choice(sorted(set(range(n_dlbs)) - three), size=failures[1] - failures[1] // 2, replace=False))
    second = set(rng.choice(sorted(three), size=n_repeat[1], replace=False))
    for i in range(n_dlbs):
        sub = f"sub-D{i:03d}"
        age1 = float(rng.integers(55, 75) if i in second else rng.integers(30, 85))     # the ten with a second run: 62 to 83 at wave 3
        waves = [1, 2, 3] if i in three else [1, 2]
        ages = {1: age1, 2: age1 + 4, 3: age1 + 9}
        drow.append({"participant_id": sub, **{f"AgeMRI_W{w}": (ages[w] if w in waves else "xx") for w in (1, 2, 3)}})
        bad_wave = waves[int(rng.integers(len(waves)))] if (i in fail3 or i in fail2) else None
        scans = [(f"ses-wave{w}", "1", ages[w] - age1, ages[w], 1 - fail_size if w == bad_wave else 1.0) for w in waves]
        if i in second:
            scans.append(("ses-wave3", "2", 9.0, ages[3], 1.0))
        for (ses, run, row) in idps_rows(scans):
            rel = f"{sub}/{ses}/anat/{sub}_{ses}_acq-MPRAGE_run-{run}_T1w.nii.gz"
            (ddir / rel).parent.mkdir(parents=True, exist_ok=True)
            (ddir / rel).write_bytes(b"")
            view = RUN1 if run == "1" else RUN2
            row.update(PATNO=5000 + i)
            out[view][0].append({"image_id": row["IMAGEID"], "participant_id": sub[4:], "member_prefix": rel, "patno": 5000 + i})
            out[view][1].append(row)
    pd.DataFrame(drow).to_csv(ddir / "participants.tsv", sep="\t", index=False)
    for view, (s_rows, i_rows) in out.items():
        (work / view).mkdir(parents=True)
        pd.DataFrame(s_rows).to_csv(work / view / "sessions.csv", index=False)
        pd.DataFrame(i_rows).to_csv(work / view / "fastsurfer_idps.csv", index=False)
    return data, work


def calibrate(n=50):
    """Synthetic scenarios before the freeze: how often part B passes by the scan-to-scan noise of a volume, and how
    often part C passes by how far a failed scan's eTIV is off. Seeds 1000 + k, the same in every scenario."""
    out = {"draws": n, "B": {}, "C": {}}
    with tempfile.TemporaryDirectory() as t:
        for noise in (1.0, 1.5, 2.0, 2.5):
            r = []
            for k in range(n):
                d, w = synthetic(Path(t) / f"b{noise}_{k}", seed=1000 + k, noise=noise)
                b = analyse(d, w)["B"]
                r.append((b["outcome"] == "within the published error", b["hippocampus"]["value"], b["median_ratio_six_grey"]["value"]))
            out["B"][f"noise_{noise}_pct"] = {"pass_rate": float(np.mean([x[0] for x in r])),
                                               "hippocampus_ratio_median": float(np.median([x[1] for x in r])),
                                               "six_grey_ratio_median": float(np.median([x[2] for x in r]))}
        for size in (0.11, 0.15, 0.20, 0.25):
            r = []
            for k in range(n):
                d, w = synthetic(Path(t) / f"c{size}_{k}", seed=1000 + k, fail_size=size)
                c = analyse(d, w)["C"]
                r.append((c["C1"]["pass"], c["C1"]["sensitivity"], c["C2"]["rate"], c["outcome"] == "supports the check"))
            out["C"][f"failure_{int(round(100 * size))}_pct_off"] = {
                "C1_pass_rate": float(np.mean([x[0] for x in r])), "sensitivity_median": float(np.median([x[1] for x in r])),
                "false_flag_rate_median": float(np.median([x[2] for x in r])), "supports_rate": float(np.mean([x[3] for x in r]))}
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def summary(res):
    a, b, c = res["A"], res["B"], res["C"]
    lines = [f"A  {a['outcome']}: A1 {a['A1']['share']:.3f} ({a['usable']} of {a['sessions_in_data']}) {'pass' if a['A1']['pass'] else 'FAIL'}; "
             f"A2 {'pass' if a['A2']['pass'] else 'FAIL'}",
             f"A3 {a['A3']['outcome']} (n {a['A3']['participants']}, software changed in {a['A3']['software_version_changed']})"]
    for s in WINDOWS:
        x = a["A3"][s]
        if x["median"] is not None:
            lines.append(f"   {s}: {x['median']:+.2f} %/yr [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] window {x['window']}")
    if "pairs" in b:
        lines.append(f"B  {b['outcome']}: {b['pairs']} pairs; median ratio {b['median_ratio_six_grey']['value']:.2f} "
                     f"[{b['median_ratio_six_grey']['ci'][0]:.2f}, {b['median_ratio_six_grey']['ci'][1]:.2f}]; hippocampus "
                     f"{b['hippocampus']['value']:.2f} [{b['hippocampus']['ci'][0]:.2f}, {b['hippocampus']['ci'][1]:.2f}]")
    else:
        lines.append(f"B  {b['outcome']}")
    m = b["motion_repeats_reported"]
    if m.get("pairs"):
        lines.append(f"   DLBS first run with motion vs repeat (no gate): {m['pairs']} pairs, median ratio {m['median_ratio_six_grey']:.2f}")
    lines.append(f"C  {c['outcome']}: C1 {c['C1']['caught']} of {c['C1']['failure_units']}; C2 {c['C2']['false_flags']} of {c['C2']['consistent_scans']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("views")
    v.add_argument("--data", required=True)
    v.add_argument("--views", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--data")
    a.add_argument("--work")
    a.add_argument("--out", required=True)
    a.add_argument("--synthetic", action="store_true")
    c = sub.add_parser("calibrate")
    c.add_argument("--draws", type=int, default=50)
    c.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "calibrate":
        res = calibrate(args.draws)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "open_older_calibration.json").write_text(json.dumps(_jsonable(res), indent=1))
        print(json.dumps(_jsonable(res), indent=1))
        return 0
    if args.cmd == "views":
        print(json.dumps(views(args.data, args.views)))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        with tempfile.TemporaryDirectory() as t:
            data, work = synthetic(t)
            res = analyse(data, work)
        res["synthetic"] = True
        name = "open_older_synthetic.json"
    else:
        name = "open_older_result.json"
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists: the analysis runs once")
        res = analyse(args.data, args.work)
    (out / name).write_text(json.dumps(_jsonable(res), indent=1))
    print(summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
