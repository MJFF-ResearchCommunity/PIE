"""Pre-registered external test of PIE's T1 path (documentation/preregistration_bids_public.md): two open, non-PPMI
Parkinson's datasets on OpenNeuro (ds000245 and ds005892), read from their BIDS folders by PIE's own commands.

Gates: (1) end to end: in each dataset at least 95 % of the participants with a T1w image end with a complete row
(a segmentation passing ``QC["t1"]`` and a FreeSurfer eTIV); (2) agreement with FreeSurfer volumes produced by others
(ds000245, OpenNeuro's fMRIPrep derivative): median Lin's CCC over 15 structures >= 0.75, no structure with Pearson
r < 0.65, and eTIV r >= 0.95 with a mean difference under 5 %; (3) age: the partial correlations with age of
hippocampus and thalamus (negative) and lateral ventricles (positive), pooled over both datasets, each have a 95 % CI
that excludes 0.

    PYTHONPATH=. python scripts/analyse_bids_public.py fetch --out <data dir>          # download; sizes and MD5 checked
    PYTHONPATH=. python scripts/analyse_bids_public.py analyse --data <data dir> --work <work root> --out <dir> \
        [--ppmi-derived <PPMI derived dir> --ppmi <PPMI study data>]                   # run once: refuses a second result
    PYTHONPATH=. python scripts/analyse_bids_public.py analyse --synthetic --out <dir>  # dry run: every value is fake
"""
import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pie.stats.agreement import agreement, ccc  # noqa: E402

SEED, BOOT = 20261213, 2000
GATE_COMPLETE, GATE_CCC, GATE_R_MIN, GATE_ETIV_R, GATE_ETIV_DIFF = 0.95, 0.75, 0.65, 0.95, 0.05
PAIRS = ["Putamen", "Caudate", "Pallidum", "Thalamus", "Hippocampus", "Amygdala", "Lateral-Ventricle"]
STRUCTURES = [f"{s}-{p}" for p in PAIRS for s in ("Left", "Right")] + ["Brain-Stem"]                      # the 15 of gate 2
EXTRA = ([f"{s}-{p}" for p in ("Accumbens-area", "VentralDC", "Cerebellum-Cortex", "Cerebellum-White-Matter", "Inf-Lat-Vent")
          for s in ("Left", "Right")] + ["3rd-Ventricle", "4th-Ventricle"])                                # reported, no gate
FS_ALIASES = {"Left-Thalamus": ("Left-Thalamus-Proper",), "Right-Thalamus": ("Right-Thalamus-Proper",)}    # FreeSurfer 6 names
AGE_SET = {"Hippocampus": -1, "Thalamus": -1, "Lateral-Ventricle": +1}                                     # left + right; expected sign
GROUP_SET = ["Putamen", "Hippocampus", "Thalamus", "Lateral-Ventricle"]                                    # PD - control, reported
REFERENCE_DATASET = "ds000245"
ROOT_FILES = ("dataset_description.json", "participants.tsv", "participants.json", "T1w.json", "README", "CHANGES")
T1W_KEY = re.compile(r"sub-[^/]+/(ses-[^/]+/)?anat/[^/]*_T1w\.(nii\.gz|json)")
DATASETS = {   # column names in each participants.tsv; the group of ds000245 is in its participant labels
    "ds000245": {"age": "Age", "sex": "Gender", "group": lambda t: t["participant_id"].str.match(r"sub-CTL").map({True: "control", False: "PD"})
                 .where(t["participant_id"].str.match(r"sub-(CTL|ODN|ODP)"))},
    "ds005892": {"age": "age", "sex": "sex", "group": lambda t: t["group"].map({"Control": "control", "HC": "control", "PD-NC": "PD", "PD-MCI": "PD"})},
}
OPENNEURO = "https://s3.amazonaws.com/openneuro.org"
REFERENCE_URL = "https://openneuro-derivatives.s3.amazonaws.com/fmriprep/ds000245-fmriprep/sourcedata/freesurfer/{sub}/stats/aseg.stats"
POINTER_URL = "https://raw.githubusercontent.com/OpenNeuroDerivatives/ds000245-fmriprep/{ref}/sourcedata/freesurfer/{sub}/stats/aseg.stats"
COMMIT_URL = "https://api.github.com/repos/OpenNeuroDerivatives/ds000245-fmriprep/commits/HEAD"
AGENT = {"User-Agent": "PIE-validation/1.0 (public data fetch)"}


def col(structure):
    """PIE's column for an aseg structure name (``features._clean``)."""
    return "vol_" + re.sub(r"[^A-Za-z0-9]+", "_", structure).strip("_")


# ---------------------------------------------------------------------------------------------------- fetch
def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as r:
        return r.read()


def s3_list(prefix, base=OPENNEURO):
    """``(key, bytes, etag)`` of every object under ``prefix`` in a public bucket (ListObjectsV2, all pages)."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000", **({"continuation-token": token} if token else {})}
        x = _get(f"{base}?{urllib.parse.urlencode(q)}").decode()
        out += [(k, int(s), e.replace("&quot;", "").strip('"')) for k, e, s in
                re.findall(r"<Key>([^<]+)</Key>.*?<ETag>([^<]+)</ETag>.*?<Size>(\d+)</Size>", x, flags=re.S)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return out
        token = m.group(1)


def wanted(keys, ds):
    """Of a dataset's keys, the T1w images with their sidecars and the root files the analysis reads."""
    return [(k, s, e) for k, s, e in keys if k[len(ds) + 1:] in ROOT_FILES or T1W_KEY.fullmatch(k[len(ds) + 1:])]


def checked(blob, size, md5=None):
    """The blob's sha256 once its size (and MD5, when one is known) match; an error otherwise."""
    if len(blob) != size or (md5 and hashlib.md5(blob).hexdigest() != md5):
        raise ValueError(f"download does not match: {len(blob)} bytes against {size}" + (", or the MD5 differs" if md5 else ""))
    return hashlib.sha256(blob).hexdigest()


def fetch(out):
    """Download the T1w images, sidecars and participant tables of both datasets and the reference ``aseg.stats`` files
    into ``out``, each checked against the size and MD5 its source states; writes ``fetch_manifest.csv``."""
    out, rows = Path(out), []
    for ds in DATASETS:
        for key, size, etag in wanted(s3_list(f"{ds}/"), ds):
            dest = out / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            md5 = etag if re.fullmatch(r"[0-9a-f]{32}", etag) else None            # a multipart ETag is not an MD5
            blob = dest.read_bytes() if dest.exists() and dest.stat().st_size == size else _get(f"{OPENNEURO}/{urllib.parse.quote(key)}")
            sha = checked(blob, size, md5)
            dest.write_bytes(blob)
            rows.append({"dataset": ds, "path": key, "bytes": size, "md5_checked": bool(md5), "sha256": sha})
    try:
        ref = json.loads(_get(COMMIT_URL))["sha"]
    except Exception:                                                              # rate limit: the branch head, unnamed
        ref = "HEAD"
    subs = sorted({Path(r["path"]).name.split("_")[0] for r in rows if r["dataset"] == REFERENCE_DATASET and r["path"].endswith("_T1w.nii.gz")})
    for sub in subs:
        dest = out / "reference" / REFERENCE_DATASET / sub / "stats" / "aseg.stats"
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            key = re.search(r"MD5E-s(\d+)--([0-9a-f]{32})", _get(POINTER_URL.format(ref=ref, sub=sub)).decode())
            blob = _get(REFERENCE_URL.format(sub=sub))
            sha = checked(blob, int(key.group(1)), key.group(2))
        except Exception as e:                                                     # no reference for this participant: counted
            rows.append({"dataset": "reference", "path": f"{sub}/stats/aseg.stats", "bytes": 0, "md5_checked": False, "sha256": f"MISSING {type(e).__name__}"})
            continue
        dest.write_bytes(blob)
        rows.append({"dataset": "reference", "path": f"{sub}/stats/aseg.stats", "bytes": len(blob), "md5_checked": True, "sha256": sha})
    man = pd.DataFrame(rows)
    man.to_csv(out / "fetch_manifest.csv", index=False)
    (out / "fetch_source.json").write_text(json.dumps({"openneuro": OPENNEURO, "reference_commit": ref, "reference_url": REFERENCE_URL}, indent=1))
    return man


# ---------------------------------------------------------------------------------------------------- inputs
def participants(root, ds):
    """``sub``, ``age``, ``sex`` (1 = male, 0 = female) and ``group`` (control / PD) from a dataset's participants.tsv."""
    t = pd.read_csv(Path(root) / "participants.tsv", sep="\t", dtype=str)
    cfg = DATASETS[ds]
    return pd.DataFrame({"sub": t["participant_id"], "age": pd.to_numeric(t[cfg["age"]], errors="coerce"),
                         "sex": t[cfg["sex"]].str.upper().str[0].map({"M": 1.0, "F": 0.0}), "group": cfg["group"](t)})


def load_dataset(ds, data, work):
    """One row per participant with a T1w image: age, sex, group, PIE's volumes and eTIV (NaN where PIE produced
    none), ``qc_pass``, ``complete`` (QC pass and an eTIV) and ``t1_outlier``; and the flow, as counts."""
    from pie.imaging.cohorts import subject_key
    from pie.imaging.manifest import QC, t1_outliers

    root, w = Path(data) / ds, Path(work) / ds
    part = participants(root, ds)
    with_t1 = sorted({p.name.split("_")[0] for p in root.glob("sub-*/**/*_T1w.nii.gz")})
    flow = {"participants_tsv": int(len(part)), "with_t1w": len(with_t1), "t1w_images": len(list(root.glob("sub-*/**/*_T1w.nii.gz")))}
    sess = pd.read_csv(w / "sessions.csv", dtype={"image_id": str, "participant_id": str}) if (w / "sessions.csv").exists() else pd.DataFrame(
        columns=["image_id", "participant_id", "patno"])
    flow["indexed"] = int(len(sess))
    flow["keys_as_expected"] = bool(len(sess)) and bool((sess["patno"].astype("int64") == [subject_key(f"BIDS:{ds}", s) for s in sess["participant_id"]]).all())
    p = w / "fastsurfer_idps.csv"
    idps = pd.read_csv(p, dtype={"IMAGEID": str}, low_memory=False) if p.exists() and p.stat().st_size > 2 else pd.DataFrame(columns=["IMAGEID"])
    flow["segmented"] = int(len(idps))
    f = w / "failures.csv"
    flow["failure_lines"] = len([ln for ln in f.read_text().splitlines() if ln.strip()]) if f.exists() else 0
    if len(idps):
        idps = idps.join(t1_outliers(idps)).copy()
        idps["qc_pass"] = QC["t1"](idps).astype(bool)
        idps = idps.merge(sess[["image_id", "participant_id"]], left_on="IMAGEID", right_on="image_id", how="left")
        idps["sub"] = "sub-" + idps["participant_id"].astype(str)
        idps = idps.sort_values(["sub", "IMAGEID"]).drop_duplicates("sub")
    else:
        idps = pd.DataFrame(columns=["sub", "qc_pass", "eTIV", "t1_outlier"])
    d = pd.DataFrame({"sub": with_t1}).merge(part, on="sub", how="left").merge(idps, on="sub", how="left").copy()
    d["qc_pass"] = d["qc_pass"].fillna(False).astype(bool)
    d["eTIV"] = pd.to_numeric(d["eTIV"], errors="coerce")
    d["complete"] = d["qc_pass"] & np.isfinite(d["eTIV"])
    d["t1_outlier"] = d["t1_outlier"].fillna(False).astype(bool)
    d.insert(0, "dataset", ds)
    flow.update(qc_pass=int(d["qc_pass"].sum()), with_etiv=int(np.isfinite(d["eTIV"]).sum()), complete=int(d["complete"].sum()),
                robust_z_outliers=int(d["t1_outlier"].sum()), groups=d["group"].fillna("unknown").value_counts().to_dict(),
                no_age_or_sex=int(d[["age", "sex"]].isna().any(axis=1).sum()))
    return d, flow


def reference(data):
    """The public FreeSurfer ``aseg.stats`` of the reference dataset as ``ref_<structure>`` and ``ref_eTIV`` per
    participant, and the FreeSurfer version lines the files carry."""
    from pie.imaging.fastsurfer import parse_stats

    rows, versions = [], set()
    for p in sorted((Path(data) / "reference" / REFERENCE_DATASET).glob("sub-*/stats/aseg.stats")):
        d = parse_stats(p)
        versions |= {ln.split(None, 2)[2].strip() for ln in p.read_text().splitlines() if ln.startswith("# cvs_version")}
        row = {"sub": p.parts[-3], "ref_eTIV": d.get("eTIV", np.nan)}
        for s in STRUCTURES + EXTRA:
            row["ref_" + s] = next((d[n] for n in (s, *FS_ALIASES.get(s, ())) if n in d), np.nan)
        rows.append(row)
    return pd.DataFrame(rows, columns=["sub", "ref_eTIV"] + ["ref_" + s for s in STRUCTURES + EXTRA]), sorted(versions)


# ---------------------------------------------------------------------------------------------------- statistics
def gate1(frames):
    out = {ds: {"with_t1w": int(len(d)), "complete": int(d["complete"].sum()), "share": float(d["complete"].mean()) if len(d) else 0.0}
           for ds, d in frames.items()}
    for v in out.values():
        v["pass"] = bool(v["share"] >= GATE_COMPLETE)
    out["pass"] = bool(all(v["pass"] for v in out.values()))
    return out


def _summary(X, Y):
    """Median CCC, median r and lowest r over the columns of two matched tables (rows = participants)."""
    c = np.array([ccc(Y[:, j], X[:, j]) for j in range(X.shape[1])])
    r = np.array([np.corrcoef(X[:, j], Y[:, j])[0, 1] for j in range(X.shape[1])])
    return float(np.median(c)), float(np.median(r)), float(np.min(r)), int(np.argmin(r))


def gate2(d, ref, boot=BOOT, seed=SEED):
    """Agreement of PIE's volumes with the reference, over the QC-passing participants that have a reference file."""
    m = d[d["qc_pass"]].merge(ref, on="sub", how="inner")
    m = m[np.isfinite(m[[col(s) for s in STRUCTURES] + ["ref_" + s for s in STRUCTURES]].astype(float)).all(axis=1)]
    out = {"n": int(len(m)), "qc_pass_without_reference": int(d["qc_pass"].sum() - d[d["qc_pass"]]["sub"].isin(ref["sub"]).sum())}
    if len(m) < 10:
        return {**out, "pass_ccc": False, "pass_min_r": False, "pass_etiv": False, "pass": False, "note": "fewer than 10 pairs"}

    def per(structures, frame):
        res = {}
        for s in structures:
            if col(s) in frame:
                a = agreement(pd.to_numeric(frame[col(s)], errors="coerce"), frame["ref_" + s])
                res[s] = {**a, "bias_pct": float(100 * a["bias"] / a["ref_mean"])} if a["n"] >= 3 else a
        return res

    out["structures"], out["extra"] = per(STRUCTURES, m), per(EXTRA, m)
    X, Y = m[[col(s) for s in STRUCTURES]].to_numpy(float), m[["ref_" + s for s in STRUCTURES]].to_numpy(float)
    out["median_ccc"], out["median_r"], out["min_r"], j = _summary(X, Y)
    out["min_r_structure"] = STRUCTURES[j]
    rng = np.random.default_rng(seed)
    bs = np.array([_summary(X[i], Y[i])[:3] for i in (rng.integers(0, len(m), len(m)) for _ in range(boot))])
    out["median_ccc_ci"], out["median_r_ci"], out["min_r_ci"] = ([float(v) for v in np.percentile(bs[:, k], [2.5, 97.5])] for k in range(3))
    keep = ~m["t1_outlier"].to_numpy(bool)
    out["without_robust_z_outliers"] = {"n": int(keep.sum()), **dict(zip(("median_ccc", "median_r", "min_r"), _summary(X[keep], Y[keep])[:3]))} \
        if keep.sum() >= 10 else {"n": int(keep.sum())}
    e = m[np.isfinite(m["eTIV"]) & np.isfinite(m["ref_eTIV"])]
    a = agreement(e["eTIV"], e["ref_eTIV"])
    out["etiv"] = {**a, "mean_diff_pct": float(100 * a["bias"] / a["ref_mean"])} if a["n"] >= 3 else a
    out["pass_ccc"] = bool(out["median_ccc"] >= GATE_CCC)
    out["pass_min_r"] = bool(out["min_r"] >= GATE_R_MIN)
    out["pass_etiv"] = bool(a["n"] >= 10 and a["pearson_r"] >= GATE_ETIV_R and abs(out["etiv"]["mean_diff_pct"]) < 100 * GATE_ETIV_DIFF)
    out["pass"] = bool(out["pass_ccc"] and out["pass_min_r"] and out["pass_etiv"])
    return out


def partial_r(y, x, Z):
    """Partial Pearson correlation of ``y`` and ``x`` given the columns of ``Z`` (constant columns dropped), with its
    Fisher-z 95 % CI and two-sided p."""
    from scipy import stats

    y, x, Z = np.asarray(y, float), np.asarray(x, float), np.asarray(Z, float).reshape(len(y), -1)
    Z = Z[:, Z.std(axis=0) > 0]
    D = np.column_stack([np.ones(len(y)), Z])
    res = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
    r = float(np.corrcoef(res(y), res(x))[0, 1])
    k, n = Z.shape[1], len(y)
    se = 1 / np.sqrt(n - 3 - k)
    t = r * np.sqrt((n - 2 - k) / (1 - r ** 2))
    return {"n": int(n), "covariates": int(k), "r": r, "ci": [float(np.tanh(np.arctanh(r) - 1.96 * se)), float(np.tanh(np.arctanh(r) + 1.96 * se))],
            "p": float(2 * stats.t.sf(abs(t), n - 2 - k))}


def _sum(d, pair):
    return pd.to_numeric(d[col(f"Left-{pair}")], errors="coerce") + pd.to_numeric(d[col(f"Right-{pair}")], errors="coerce")


def _usable(pooled):
    cols = ["age", "sex", "eTIV"] + [col(f"{s}-{p}") for p in set(AGE_SET) | set(GROUP_SET) for s in ("Left", "Right")]
    d = pooled[pooled["complete"] & pooled["group"].isin(["control", "PD"])]
    return d[np.isfinite(d[cols].astype(float)).all(axis=1)]


def gate3(pooled):
    """Age effects in the complete rows of both datasets: partial correlation of each bilateral volume with age, given
    sex, eTIV, the PD indicator and the dataset indicator."""
    d = _usable(pooled)
    out = {"n": int(len(d)), "by_dataset_n": d["dataset"].value_counts().to_dict(), "structures": {}, "by_dataset": {}, "controls_only": {}}
    if len(d) < 20:
        return {**out, "pass": False, "note": "fewer than 20 usable rows"}

    def run(t):
        Z = np.column_stack([t["sex"], t["eTIV"], t["group"].eq("PD"), t["dataset"].eq(sorted(DATASETS)[0])]).astype(float)
        return {p: partial_r(_sum(t, p), t["age"], Z) for p in AGE_SET}

    for p, v in run(d).items():
        ok = np.sign(v["r"]) == AGE_SET[p] and (v["ci"][0] > 0 or v["ci"][1] < 0)
        out["structures"][p] = {**v, "expected_sign": AGE_SET[p], "pass": bool(ok)}
    out["by_dataset"] = {ds: run(t) for ds, t in d.groupby("dataset") if len(t) >= 15}
    c = d[d["group"].eq("control")]
    out["controls_only"] = run(c) if len(c) >= 15 else {"n": int(len(c))}
    out["pass"] = bool(all(v["pass"] for v in out["structures"].values()))
    return out


def group_differences(pooled):
    """Reported, no gate: PD - control difference per dataset in residual-SD units (d), given age, sex and eTIV."""
    out = {}
    for ds, t in _usable(pooled).groupby("dataset"):
        if min((t["group"] == g).sum() for g in ("control", "PD")) < 5:
            continue
        X = np.column_stack([np.ones(len(t)), t["group"].eq("PD"), t["age"], t["sex"], t["eTIV"]]).astype(float)
        out[ds] = {"n_control": int(t["group"].eq("control").sum()), "n_pd": int(t["group"].eq("PD").sum())}
        for p in GROUP_SET:
            y = _sum(t, p).to_numpy(float)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            sd = np.sqrt(((y - X @ beta) ** 2).sum() / (len(y) - X.shape[1]))
            out[ds][p] = float(beta[1] / sd)
    return out


def normative_context(pooled, ppmi):
    """Reported, no gate: the external controls' z-scores under a normative model fitted on PPMI's controls (age,
    age squared, sex, eTIV), per dataset, beside the spread of PPMI's own acquisition batches under the same model."""
    from pie.imaging import normative

    feats = [col(s) for s in STRUCTURES]
    hc = ppmi[ppmi["dx"].eq("HC")].reset_index(drop=True)
    model = normative.fit(hc, feats, ["age", "sex", "eTIV"], reference=np.ones(len(hc), bool))
    zb = normative.zscores(hc, model).groupby(hc["batch"].to_numpy()).mean()
    out = {"ppmi_controls": int(len(hc)), "ppmi_batches": int(len(zb)), "ppmi_batch_mean_z_abs_median": float(np.median(zb.abs().to_numpy())),
           "ppmi_batch_mean_z_abs_max": float(zb.abs().to_numpy().max()), "datasets": {}}
    for ds, t in _usable(pooled).groupby("dataset"):
        c = t[t["group"].eq("control")]
        if len(c) < 5:
            continue
        z = normative.zscores(c, model)
        mean, sd = z.mean(), z.std(ddof=1)
        out["datasets"][ds] = {"n_controls": int(len(c)), "mean_z": {s: float(mean["z_" + col(s)]) for s in STRUCTURES},
                               "sd_z": {s: float(sd["z_" + col(s)]) for s in STRUCTURES}, "mean_z_abs_median": float(mean.abs().median()),
                               "mean_z_abs_max": float(mean.abs().max()), "structures_beyond_half_sd": int((mean.abs() > 0.5).sum())}
    return out


def analyse(frames, ref, versions=(), ppmi=None, boot=BOOT):
    pooled = pd.concat(list(frames.values()), ignore_index=True)
    res = {"gate1": gate1(frames), "gate2": {**gate2(frames[REFERENCE_DATASET], ref, boot=boot), "reference_freesurfer_versions": list(versions)},
           "gate3": gate3(pooled), "reported": {"pd_minus_control_d": group_differences(pooled)}}
    if ppmi is not None:
        res["reported"]["normative_against_ppmi_controls"] = normative_context(pooled, ppmi)
    res["validated"] = bool(res["gate1"]["pass"] and res["gate2"]["pass"] and res["gate3"]["pass"])
    return res


# ---------------------------------------------------------------------------------------------------- dry run
def synthetic(seed=1, n=(45, 55), noise=0.25, age_effect=0.07, lost=(1, 1)):
    """Fully synthetic frames and reference (no real value, label or identifier): two fake datasets with age, sex and
    eTIV effects, a fake reference that reads each volume with noise and an offset, and ``lost`` incomplete rows each."""
    rng = np.random.default_rng(seed)
    names, frames = STRUCTURES + EXTRA, {}
    for k, (ds, m) in enumerate(zip(DATASETS, n)):
        age = np.clip(rng.normal(66 + 3 * k, 7, m), 50, 95)
        sex = rng.integers(0, 2, m).astype(float)
        etiv = rng.normal(1.5e6, 1.3e5, m) + 1e5 * sex
        pd_ = rng.random(m) < 0.6
        vent = np.array(["Vent" in s for s in names])
        z = (np.where(vent, 1, -1) * age_effect * (age[:, None] - 66) + 0.3 * sex[:, None] + (etiv[:, None] - 1.5e6) / 2e5
             - 0.1 * pd_[:, None] + rng.normal(size=(m, len(names))))
        d = pd.DataFrame(1000 * (6 + z) * (1 + 0.1 * k), columns=[col(s) for s in names])
        d = d.assign(dataset=ds, sub=[f"sub-S{k}{i:03d}" for i in range(m)], age=age, sex=sex, group=np.where(pd_, "PD", "control"), eTIV=etiv,
                     qc_pass=True, t1_outlier=False)
        d.loc[d.index[:lost[k]], ["qc_pass", "eTIV"]] = [False, np.nan]
        d["complete"] = d["qc_pass"] & np.isfinite(d["eTIV"])
        frames[ds] = d
    r = frames[REFERENCE_DATASET]
    ref = pd.DataFrame({"sub": r["sub"], "ref_eTIV": r["eTIV"].fillna(1.5e6) * (1 + rng.normal(0, 0.01, len(r))) * 1.01})
    for s in names:
        ref["ref_" + s] = r[col(s)] * 0.97 + rng.normal(0, 1000 * noise, len(r))
    return frames, ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--data")
    a.add_argument("--work")
    a.add_argument("--out", required=True)
    a.add_argument("--ppmi-derived")
    a.add_argument("--ppmi")
    a.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        man = fetch(args.out)
        print(man.groupby("dataset").agg(files=("path", "size"), bytes=("bytes", "sum")).to_string())
        return man
    out = Path(args.out)
    name = "synthetic_result.json" if args.synthetic else "bids_public_result.json"
    if (out / name).exists() and not args.synthetic:
        raise SystemExit(f"{out / name} exists: this analysis runs once (a second run is a new, dated pre-registration)")
    out.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        frames, ref = synthetic()
        res = {"synthetic": True, **analyse(frames, ref)}
    else:
        loaded = {ds: load_dataset(ds, args.data, args.work) for ds in DATASETS}
        ref, versions = reference(args.data)
        ppmi = None
        if args.ppmi_derived:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from analyse_harmonisation_ppmi import load          # the frozen harmonisation test's own baseline sample
            ppmi = load(Path(args.ppmi_derived), args.ppmi)[0]
        res = {"flow": {ds: fl for ds, (_, fl) in loaded.items()}, "reference_files": int(len(ref)),
               **analyse({ds: d for ds, (d, _) in loaded.items()}, ref, versions, ppmi)}
    (out / name).write_text(json.dumps(res, indent=1, default=float))
    g1, g2, g3 = res["gate1"], res["gate2"], res["gate3"]
    print("gate 1 (end to end):", {ds: f"{v['complete']}/{v['with_t1w']}" for ds, v in g1.items() if ds != "pass"}, "PASS" if g1["pass"] else "FAIL")
    if "median_ccc" in g2:
        print(f"gate 2 (agreement, n {g2['n']}): median CCC {g2['median_ccc']:.3f} [{g2['median_ccc_ci'][0]:.3f}, {g2['median_ccc_ci'][1]:.3f}] against {GATE_CCC}; "
              f"lowest r {g2['min_r']:.3f} ({g2['min_r_structure']}) against {GATE_R_MIN}; eTIV r {g2['etiv']['pearson_r']:.3f}, "
              f"{g2['etiv']['mean_diff_pct']:+.1f} %:", "PASS" if g2["pass"] else "FAIL")
    else:
        print("gate 2 (agreement):", g2.get("note"), "FAIL")
    print(f"gate 3 (age, n {g3['n']}):", {p: f"{v['r']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for p, v in g3["structures"].items()},
          "PASS" if g3["pass"] else "FAIL")
    print("VALIDATED" if res["validated"] else "NOT VALIDATED", "->", out / name)
    return res


if __name__ == "__main__":
    main()
