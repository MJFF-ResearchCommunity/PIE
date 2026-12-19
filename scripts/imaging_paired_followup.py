"""Paired imaging analyses on reused cohorts. See documentation/imaging_followup_plan.md.

Set PYTHONPATH=. and use the imaging environment. All outputs are aggregate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import analyse_t1_change_pervisit as cp
import nm_staged

SEED, B = 20261217, 2000
LV = [f"vol_{side}_Lateral_Ventricle" for side in ("Left", "Right")]
CP = [f"vol_{side}_choroid_plexus" for side in ("Left", "Right")]
BOTH = ["compartment_l", "compartment_r"]
NM = ["nms_sn_l_cr", "nms_sn_r_cr"]
DAT = ["POSCOMMISSURAL_PUTAMEN_" + side + "_REF_CWM" for side in "LR"]


def estimate(point, boot):
    return {"estimate": float(point), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}


def correlation(x, y, b=B):
    """Spearman with paired bootstrap, reranking each sample including ties."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = len(x)
    if n < 3 or min(np.ptp(x), np.ptp(y)) == 0:
        return {"n": n, "estimate": None, "ci95": [None, None]}
    idx = np.random.default_rng(SEED).integers(n, size=(b, n))
    def centre(a):
        z = rankdata(a[idx], axis=1)
        return z - z.mean(axis=1, keepdims=True)
    a, c = centre(x), centre(y)
    den = np.sqrt((a**2).sum(1) * (c**2).sum(1))
    boot = (a * c).sum(1)[den > 0] / den[den > 0]
    return {"n": n, "valid_draws": len(boot), **estimate(np.corrcoef(rankdata(x), rankdata(y))[0, 1], boot)}


def nm_pairs(d, sbr):
    """Match without using either magnitude. Keep at most one pair per person."""
    if d["patno"].duplicated().any():
        raise ValueError("Ambiguous NM sessions")
    pairs = d.merge(sbr[["PATNO", "DATSCAN_DATE", *DAT]], left_on="patno", right_on="PATNO", how="inner")
    pairs["days"] = (pairs["DATSCAN_DATE"] - pd.to_datetime(pairs["acquisition_date"], errors="coerce")).dt.days
    pairs["gap"] = pairs["days"].abs()
    pairs = pairs[pairs["gap"] <= 180].sort_values(["patno", "gap", "DATSCAN_DATE"]).copy()
    pairs["ambiguous"] = pairs.duplicated(["patno", "DATSCAN_DATE"], keep=False)
    pairs = pairs.drop_duplicates("patno")
    valid = np.isfinite(pairs[DAT].apply(pd.to_numeric, errors="coerce")).all(axis=1)
    flow = {"no_match_by_180d": len(d) - len(pairs), "ambiguous": int(pairs.ambiguous.sum()),
            "missing_bilateral_sbr": int((~pairs.ambiguous & ~valid).sum())}
    return pairs[~pairs.ambiguous & valid], flow


def nm_stats(d, b=B):
    (l, r), (a, c) = d[NM].to_numpy(float).T, d[DAT].to_numpy(float).T
    same = a == c
    take_left = a < c
    main = correlation(l - r, a - c, b)
    close = d["gap"].to_numpy() <= 90
    return {"matched": len(l), "median_absolute_days": float(d.gap.median()) if len(d) else None,
            "after_mri": int((d.days > 0).sum()), "ties": int(same.sum()), "asymmetry": main,
            "asymmetry_90d": correlation((l - r)[close], (a - c)[close], b),
            "left": correlation(l, a, b), "right": correlation(r, c, b),
            "bilateral": correlation((l + r) / 2, (a + c) / 2, b),
            "lower_sbr_side": correlation(np.where(take_left, l, r)[~same], np.minimum(a, c)[~same], b),
            "advance": bool(len(l) >= 50 and main["ci95"][0] is not None and main["ci95"][0] > 0)}


def neuromelanin(folder, ppmi):
    from pie.imaging.labels import covariates, dat_sbr_table

    d, flow = nm_staged.load(folder, "nms_sn_mean_cr", "")
    raw = pd.read_csv(folder / "nm_native_features.csv", low_memory=False)
    flow["native_rows"] = len(raw)
    d = d.merge(raw[["patno", *NM]], on="patno", validate="one_to_one")
    d = d[(d.vendor == "SIEMENS") & np.isfinite(d[NM]).all(axis=1)]
    flow["qc_full_siemens_bilateral"] = len(d)
    cohort = covariates(ppmi).set_index("PATNO")["COHORT"]
    d = d[d.patno.map(cohort) == "Parkinson's Disease"]
    flow["pd"] = len(d)
    sbr, _ = dat_sbr_table(ppmi, source="xing")
    pairs, counts = nm_pairs(d, sbr)
    return {"flow": {**flow, **counts}, **nm_stats(pairs)}


def compartments(v):
    """No imputation. A recorded zero plexus volume contributes zero."""
    if not np.isfinite(v[LV + CP]).all().all() or (v[CP] < 0).any().any() or (v[LV] <= 0).any().any():
        raise ValueError("Incomplete ventricular compartments")
    z = v.copy()
    z[BOTH] = z[LV].to_numpy(float) + z[CP].to_numpy(float)
    z["vent"] = z[LV].sum(axis=1)
    z["compartment"] = z[BOTH].sum(axis=1)
    return z


def paired_noise(rss, df, b=B):
    """Pooled within-person SD by hemisphere. Paired bootstrap over independent people."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(df), size=(b, len(df)))
    sd = np.sqrt(rss.sum(0) / df.sum())
    draws = np.sqrt(rss[idx].sum(1) / df[idx].sum(1)[:, None])
    def avg(x):
        return x[..., :4].reshape(*x.shape[:-1], 2, 2).mean(-1)
    old, new = avg(sd)
    aa, bb = avg(draws).T
    ratio = estimate(new / old, bb / aa)
    return {"n": len(df), "df": int(df.sum()), "original_sd_pct": estimate(old, aa),
            "composite_sd_pct": estimate(new, bb), "paired_ratio": ratio,
            "bilateral_mdc95_pct": dict(zip(["original", "composite"], (sd[4:] * 1.96 * np.sqrt(2)).tolist()))}


def repeatability(d, b=B):
    """Group by person and scanner. Sum residual SS and df within person before bootstrap."""
    cols = LV + BOTH + ["vent", "compartment"]
    g = d.groupby(["sub", "scanner"])
    keep = g.size() > 1
    var = (g[cols].var() / g[cols].mean()**2 * 1e4).loc[keep]
    df = g.size()[keep] - 1
    rss = var.mul(df, axis=0).groupby(level=0).sum()
    return {"repeat_groups": len(df), **paired_noise(rss.to_numpy(), df.groupby(level=0).sum().to_numpy(), b)}


def followup(s, b=B):
    rng = np.random.default_rng(SEED)
    s = s.sort_values(["pid", "years"])
    s = s[s.cohort.isin(cp.USED) & s.same_scanner]
    s = s[s.groupby("pid").pid.transform("size") >= 2]
    s = compartments(s)
    cols = ["vent", "compartment"]
    rss, df = cp.noise(s, LV + BOTH + cols)
    if len(df) < cp.MIN_THREE:
        raise ValueError("Insufficient repeat visits")
    noise = paired_noise(rss, df, b)
    scale = cp.ABS / cp.PUBLISHED_ERROR["Lateral_Ventricle"]
    ref = noise["composite_sd_pct"]
    ratio = {"estimate": ref["estimate"] * scale, "ci95": [x * scale for x in ref["ci95"]]}
    diff, w = cp.first_visit_step(s, cols)
    it = rng.integers(len(w), size=(b, len(w)))
    boot = (diff[it] * w[it, None]).sum(1) / w[it].sum(1)[:, None]
    step = {k: estimate(np.average(diff[:, i], weights=w), boot[:, i]) for i, k in enumerate(cols)}
    rates = cp.rates(s, cols)
    if len(rates) < cp.MIN_RATE:
        raise ValueError("Insufficient spans")
    ir = rng.integers(len(rates), size=(b, len(rates)))
    rate = {k: estimate(rates[k].median(), np.median(rates[k].to_numpy()[ir], axis=1)) for k in cols}
    return {"same_scanner_n": int(s.pid.nunique()), "visits": len(s), "noise": noise,
            "zero_plexus_scan_count": int((s[CP] == 0).any(axis=1).sum()), "ratio_to_published": ratio,
            "step_n": len(w), "step_pct": step, "rate_n": len(rates), "rate_pct_per_year": rate}


def longitudinal(derived, ppmi, travelling):
    from pie.imaging.labels import covariates
    from pie.imaging.manifest import QC, t1_visits
    from analyse_travelling_onharmony import session_label

    visits = t1_visits(derived)
    cov = covariates(ppmi)
    s, flow = cp.frame(visits, cov)
    # Recover the extra labels in the identical order set by cp.frame. Fail on any disagreement.
    u = visits[visits.t1_qc_pass & visits.SCAN_DATE.notna() & (visits[cp.KEYS] > 0).all(axis=1)]
    u = u.sort_values(["PATNO", "SCAN_DATE", "IMAGEID"]).drop_duplicates(["PATNO", "SCAN_DATE"])
    if not np.array_equal(s.pid, u.PATNO) or not np.array_equal(s[cp.KEYS], u[cp.KEYS]):
        raise ValueError("Visit alignment mismatch")
    s[CP] = u[CP].to_numpy()
    result = followup(s)
    ses = pd.read_csv(travelling / "sessions.csv", dtype={"image_id": str, "participant_id": str})
    v = pd.read_csv(travelling / "fastsurfer_idps.csv", dtype={"IMAGEID": str})
    v = v[QC["t1"](v)].merge(ses[["image_id", "participant_id", "session"]], left_on="IMAGEID",
                             right_on="image_id", validate="one_to_one")
    v["sub"] = v["participant_id"]
    v["scanner"] = v.session.map(lambda x: session_label(x)[0])
    if v.scanner.isna().any() or len(v) != 165 or v.duplicated(["sub", "session"]).any():
        raise ValueError("Unexpected travelling sample")
    external = repeatability(compartments(v))
    rate = result["rate_pct_per_year"]["compartment"]
    lo, hi = result["step_pct"]["compartment"]["ci95"]
    gates = {"less_noise": result["noise"]["paired_ratio"]["ci95"][1] < 1,
             "historical_benchmark": result["ratio_to_published"]["ci95"][1] <= 1,
             "step": -1.5 <= lo <= hi <= 1.5, "rate": 0.5 <= rate["estimate"] <= 6 and rate["ci95"][0] > 0,
             "repeatability": external["paired_ratio"]["ci95"][1] < 1}
    return {"flow": flow, "ppmi": result, "on_harmony": external, "checks": gates, "advance": all(gates.values())}


def single_shell_example():
    """A point of exact non-identifiability in the isotropic tissue submodel."""
    def signal(f, d, b):
        return (1 - f) * np.exp(-b * d) + f * np.exp(-b * 0.003)
    target = signal(0.1, 0.0008, 1000)
    d2 = -np.log((target - 0.25 * np.exp(-3)) / 0.75) / 1000
    return [{"water_fraction": f, "tissue_diffusivity_mm2_s": float(d),
             "signal": [float(signal(f, d, b)) for b in (0, 1000, 2000)]}
            for f, d in [(0.1, 0.0008), (0.25, d2)]]


def diffusion_stats(d, b=B):
    """Paired within-stratum AUC difference. Use the same resampled indices for both markers."""
    import analyse_dwi_fw as fw

    if d.patno.duplicated().any():
        raise ValueError("Expected one row per participant")
    d = d[d.group.eq("prodromal") & d.dat_d_nsdiss.isin([0, 1])].copy()
    put = ["putamen_l_fw", "putamen_r_fw"]
    ok = d.fw_method.eq("multishell_nls") & d[put].ge(0).all(axis=1) & d[put].le(1).all(axis=1)
    flow = {"eligible_with_dat": len(d), "missing_or_ineligible_putamen": int((~ok).sum()),
            "missing_sn_after_putamen": int((ok & ~np.isfinite(d[fw.VALUE])).sum())}
    d = d[ok & np.isfinite(d[fw.VALUE])].copy()
    d["put"] = d[put].mean(axis=1)
    if d.stratum.str.contains("nan", case=False).any():
        raise ValueError("Unknown stratum")
    pos = d.dat_d_nsdiss.eq(1)
    counts = {"deficient": int(pos.sum()), "normal": int((~pos).sum())}
    strata = {}
    rng = np.random.default_rng(SEED)
    total = 0
    values = np.zeros((b + 1, 2))
    for name, part in d.groupby("stratum"):
        x, y = [part.loc[part.dat_d_nsdiss == label, ["put", fw.VALUE]].to_numpy(float) for label in (1, 0)]
        strata[str(name)] = [len(x), len(y)]
        if not len(x) or not len(y):
            continue
        total += len(x) * len(y)
        # Bootstrap multiplicities give exactly the Mann–Whitney statistic including ties.
        def weights(n):
            return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=b)])
        wx, wy = weights(len(x)), weights(len(y))
        for j in range(2):
            delta = x[:, j, None] - y[None, :, j]
            values[:, j] += ((wx @ ((delta > 0) + 0.5 * (delta == 0))) * wy).sum(axis=1)
    if not total:
        raise ValueError("No comparable pairs")
    putamen, sn = (values / total).T
    diff = putamen - sn
    ev = {k: estimate(x[0], x[1:]) for k, x in (("putamen", putamen), ("sn", sn), ("difference", diff))}
    eligible = np.sum([v for v in strata.values() if min(v) > 0], axis=0)
    return {"flow": flow, "counts": counts, "strata_deficient_normal": strata, "comparable_pairs": total,
            "auc": ev, "rho_sbr_pct_expected": correlation(d["put"], d["sbr_pct_expected"], b),
            "advance": bool(min(eligible) >= 50 and ev["putamen"]["ci95"][0] > .5 and ev["difference"]["ci95"][0] > 0)}


def diffusion(folder, ppmi):
    import analyse_dwi_fw as fw

    d, flow = fw.load([folder / "dwi_features.csv"], ppmi)
    return {"selection": flow, "putamen": diffusion_stats(d), "synthetic": single_shell_example()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["nm", "dwi", "t1"])
    parser.add_argument("--input", required=True, type=Path, help="PIE features folder")
    parser.add_argument("--ppmi", required=True, type=Path)
    parser.add_argument("--travelling", type=Path, help="For T1, ON-Harmony directory containing sessions and IDPs")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Output exists")
    if a.analysis == "t1" and a.travelling is None:
        parser.error("T1 requires --travelling")
    tables = {"nm": ["nm_native_features.csv", "nm_features.csv"], "dwi": ["dwi_features.csv"],
              "t1": ["fastsurfer_idps.csv"]}
    files = [a.input / name for name in tables[a.analysis]]
    if a.analysis == "t1":
        files += [a.travelling / name for name in ("sessions.csv", "fastsurfer_idps.csv")]
    result = {"design": "exploratory reuse", "draws": B, "seed": SEED,
              "sha256": {str(i) + "_" + f.name: hashlib.sha256(f.read_bytes()).hexdigest() for i, f in enumerate(files)}}
    if a.analysis == "t1":
        result.update(longitudinal(a.input, a.ppmi, a.travelling))
    elif a.analysis == "nm":
        result.update(neuromelanin(a.input, a.ppmi))
    else:
        result.update(diffusion(a.input, a.ppmi))
    payload = json.dumps(result, indent=2, default=float, allow_nan=False)
    with a.out.open("x") as out:
        out.write(payload)


if __name__ == "__main__":
    main()
