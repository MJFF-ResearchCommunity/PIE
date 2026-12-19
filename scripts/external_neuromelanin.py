"""Offline scorer for an activated, custodian-verified independent cohort only.

Input field definitions are in documentation/external_imaging_run.md.
The user must obtain an appropriate paired release and lock a study-specific
addendum to establish independent provenance, direction and timing first.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from pie.imaging.manifest import QC, _vendor

NM = ["nms_sn_l_cr", "nms_sn_r_cr"]
DAT = ["POSCOMMISSURAL_PUTAMEN_" + side + "_REF_CWM" for side in "LR"]
CHECKS = ["n_sn_l", "n_sn_r", "sn_slab_coverage_l", "sn_slab_coverage_r", "repeat_motion_mm_max",
          "nm_ref_l_mean", "nm_ref_r_mean", "nm_ref_l_sd", "nm_ref_r_sd", "n_repeats", "nm_clipped_fraction",
          *[f"nm_{k}_{s}" for k in ("valid", "support") for s in ("l", "r", "ref")]]


def rho(x, y, b):
    out = {"n": len(x), "rho": None, "valid": 0, "ci95": [None,None]}
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return out
    out["rho"] = float(np.corrcoef(rankdata(x), rankdata(y))[0,1])
    rng = np.random.default_rng(20261218)
    results = []
    for start in range(0, b, 250):
        indices = rng.integers(len(x), size=(min(250, b-start), len(x)))
        u = rankdata(x[indices], axis=1)
        v = rankdata(y[indices], axis=1)
        u -= u.mean(1, keepdims=True)
        v -= v.mean(1, keepdims=True)
        denom = np.sqrt((u**2).sum(1) * (v**2).sum(1))
        ok = denom > 0
        results.extend(((u*v).sum(1)[ok]/denom[ok]).tolist())
    out["valid"] = len(results)
    if len(results) >= .95 * b:
        out["ci95"] = np.percentile(results,[2.5,97.5]).tolist()
    return out


def match(nm, spect):
    if nm.person.isna().any() or spect.person.isna().any():
        raise ValueError("Missing participant code")
    n = nm.reset_index(drop=True).copy()
    s = spect.copy()
    n["mri_day"] = pd.to_datetime(n.mri_day, format="%Y-%m-%d", errors="coerce")
    s["spect_day"] = pd.to_datetime(s.spect_day, format="%Y-%m-%d", errors="coerce")
    if n.mri_day.isna().any() or s.spect_day.isna().any():
        raise ValueError("Verified study dates required")
    for k in ("shape", "voxel_mm"):
        # Dimensions are the three spatial axes, in corresponding order.
        dims = n[k].astype(str).str.split("x", expand=True).apply(pd.to_numeric, errors="coerce").to_numpy()
        if dims.shape[1] != 3:
            raise ValueError("Three spatial dimensions required")
        if k == "shape":
            voxels = dims
        else:
            mm = voxels * dims
    criteria = {"pd": n.diagnosis.eq("PD"), "sequence": _vendor(n.manufacturer).eq("SIEMENS") & n.sequence.eq("2D_GRE_MT"),
                "complete": n.complete.eq(1), "slab": np.isfinite(mm).all(1) & (mm.min(1) >= 24 - 1e-6),
                "qc": np.isfinite(n[CHECKS]).all(axis=1) & QC["nm"](n),
                "bilateral": np.isfinite(n[NM]).all(axis=1)}
    counts = {"input_mri_rows": len(n), "input_people": n.person.nunique(), "input_spect_rows": len(s)}
    for k, ok in criteria.items():
        n = n.loc[np.asarray(ok, bool)[n.index]].copy()
        counts["remaining_mri_" + k] = len(n)
    n["ambiguous"] = n.duplicated(["person", "mri_day"], keep=False)
    n = n.sort_values(["person","mri_day"]).drop_duplicates("person", keep="first")
    counts["ambiguous_first_mri"] = int(n.ambiguous.sum())
    n = n[~n.ambiguous].drop(columns="ambiguous")
    valid = s.valid.eq(1) & np.isfinite(s[DAT]).all(axis=1)
    eligible = s[valid].copy()
    counts["excluded_spect_rows"] = int((~valid).sum())
    eligible["ambiguous"] = eligible.duplicated(["person","spect_day"], keep=False)
    pairs = n.merge(eligible[["person","spect_day","ambiguous",*DAT]], on="person", validate="one_to_many")
    pairs["gap"] = (pairs.mri_day - pairs.spect_day).dt.days.abs()
    pairs = pairs[pairs.gap <= 180].sort_values(["person","gap","spect_day"]).drop_duplicates("person")
    counts["no_valid_spect_within_180d"] = len(n) - len(pairs)
    counts["ambiguous_nearest_spect"] = int(pairs.ambiguous.sum())
    return pairs[~pairs.ambiguous].copy(), counts


def evaluate(nm, spect, b=10000):
    d, counts = match(nm.reset_index(drop=True), spect.reset_index(drop=True))
    (l,r),(a,c) = d[NM].to_numpy(float).T, d[DAT].to_numpy(float).T
    close = d.gap.to_numpy() <= 90
    untied = a != c
    signed = rho(l-r, a-c, b)
    lower = signed["ci95"][0]
    return {"flow": counts, "pairs": len(d), "draws": b, "signed": signed,
            "within_90d": rho((l-r)[close], (a-c)[close], b),
            "ties": int((~untied).sum()), "left": rho(l,a,b), "right": rho(r,c,b),
            "means": rho((l+r)/2,(a+c)/2,b),
            "lower_sbr_side": rho(np.where(a<c,l,r)[untied], np.minimum(a,c)[untied], b),
            "passes_numeric_criteria": b == 10000 and len(d) >= 100 and lower is not None and lower > 0}


def load(folder, expected):
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    info = folder / "release.json"
    if digest(info) != expected:
        raise ValueError("Unknown release")
    m = json.loads(info.read_text())
    if (not m.get("study") or not m.get("addendum_commit") or
            not all(m.get(k) is True for k in ("new_independent_cohort", "snceg_training_excluded",
                     "laterality_verified_blind", "ioflupane_cwm_postcommissural", "v7_native_verified",
                     "eligibility_frozen", "dates_verified"))):
        raise ValueError("Cohort-specific preregistration and provenance required")
    tables = []
    for f in ["nm.csv","spect.csv"]:
        path = folder / f
        if digest(path) != m[f]:
            raise ValueError("Input digest changed")
        tables.append(pd.read_csv(path, dtype={"person":str}))
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("sha256")
    args = p.parse_args()
    print(json.dumps(evaluate(*load(args.folder, args.sha256)), allow_nan=False, indent=2))
