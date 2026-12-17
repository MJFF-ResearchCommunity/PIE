"""Pre-registered travelling-subject test of PIE's T1 volumes (documentation/preregistration_travelling_onharmony.md).

Data: ON-Harmony (OpenNeuro ds004712, CC0). 20 healthy adults, each scanned on six of eight 3 T scanners (three
vendors, five sites, two phases of ten participants); nine also have five repeat sessions on one of their scanners.
Reads the table PIE writes for the dataset and the authors' own table of measurements (FreeSurfer and FSL FIRST on
the same sessions); processes no image.

Gates:
  1. sessions       the same person on the same scanner, months apart (nine participants, six sessions each). Both:
                    a. against FreeSurfer on the same sessions: PIE's spread is no more than 1.25 times FreeSurfer's.
                       The 95 % CI of the median ratio over six structures ends at or below 1.25
                    b. against the published error: the error between two sessions, as a mean absolute % difference
                       per hemisphere, is no larger than published for FreeSurfer's cross-sectional stream. The
                       95 % CI of the ratio ends at or below 1 for the median over the six grey structures and
                       for the hippocampus
  2. scanners       the same person on six scanners (20 participants): PIE's spread across scanners is no more than
                    1.25 times FreeSurfer's on the same sessions. The 95 % CI of the median ratio over six
                    structures ends at or below 1.25, and the ratio is at or below 1.25 in each phase (the authors'
                    FreeSurfer version is documented for phase A only)
  3. harmonisation  ComBat fitted on the other participants of a phase and applied to the one left out: that
                    person's spread across scanners after harmonisation, over the same after a sham harmonisation
                    (the training sessions' scanner labels shuffled within participant), median over seven
                    structures. CI below 1: reduces; CI including 1: no reduction shown; CI above 1: increases

The lateral ventricles have a line of their own and do not decide the outcome. The authors' table has none, so the
only yardstick is the published error: within it when the 95 % CI of the ratio ends at or below 1.

    PYTHONPATH=. python scripts/analyse_travelling_onharmony.py --data <data> --work <work> --out <dir>   # once: refuses a second result
    PYTHONPATH=. python scripts/analyse_travelling_onharmony.py --synthetic --out <dir>                    # dry run: every value fake
    PYTHONPATH=. python scripts/analyse_travelling_onharmony.py --calibrate 200 --out <dir>                # synthetic scenarios
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))
from pie.imaging.harmonize import combat, combat_apply  # noqa: E402


def _frozen(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _frozen("analyse_t1_change_pervisit")       # the frozen change test: structures, published error, constants
hp = _frozen("analyse_harmonisation_ppmi")       # the frozen harmonisation test: the 91 volumes, the protected covariates

SEED, B = 20261216, 2000
DATASET = "ds004712"
PHASES = {"A": ["NOT1ACH", "NOT2ING", "NOT3GEM", "OXF1PRI", "OXF2PRI", "OXF3TRI"],       # the six scanners of each phase
          "B": ["NOT1ACH", "NOT2ING", "NOT4GEP", "OXF1PRI", "OXF2PRI", "OXF4GEP"]}
VENDOR = {"NOT1ACH": "Philips", "NOT2ING": "Philips", "NOT3GEM": "GE", "NOT4GEP": "GE", "OXF1PRI": "Siemens",
          "OXF2PRI": "Siemens", "OXF3TRI": "Siemens", "OXF4GEP": "GE"}
REPEAT_SCANNERS = {"A": ["NOT1ACH", "OXF1PRI", "OXF2PRI", "OXF3TRI"],                    # one participant with repeats on each
                   "B": ["NOT2ING", "NOT4GEP", "OXF1PRI", "OXF2PRI", "OXF4GEP"]}        # (the synthetic design copies this)
STRUCT, KEYS, BILATERAL = cp.STRUCT, cp.KEYS, cp.BILATERAL       # seven structures; their 14 volumes + brainstem; seven + brainstem
GREY = [s for s in STRUCT if s != "Lateral_Ventricle"]           # the six structures the authors' table has from both tools
REF_KEYS = [f"vol_{s}_{r}" for r in GREY for s in ("Left", "Right")] + ["vol_Brain_Stem"]
PUBLISHED_ERROR, ABS = cp.PUBLISHED_ERROR, cp.ABS                # Jovicich 2013, Table 4; mean |difference| per unit of noise SD
ALONE = ["Hippocampus", "Lateral_Ventricle"]     # judged one by one against the published error: the hippocampus in gate
                                                 # 1b, the lateral ventricles on a line of their own (not in the outcome)
# Reported, no gate: the same error in young adults (Jovicich 2009, Table 2: five adults of mean age 34, 1.5 T, two
# averaged scans, FreeSurfer 4.0, sessions within a week; left and right averaged here)
YOUNG_ERROR = {k: (a + b) / 2 for k, (a, b) in {"Hippocampus": (2.34, 1.27), "Amygdala": (6.17, 8.08), "Caudate": (0.55, 1.22),
                                                "Putamen": (1.93, 1.97), "Pallidum": (3.31, 1.72), "Thalamus": (1.69, 2.04),
                                                "Lateral_Ventricle": (1.16, 1.80)}.items()}
MARGIN = 1.25                                    # gates 1a and 2: PIE's spread against FreeSurfer's on the same sessions
SCOPE = ("healthy adults aged 19 to 50; eight 3 T scanners of three vendors; defaced T1 images; putamen, caudate, thalamus, "
         "pallidum, hippocampus and amygdala. The lateral ventricles have a line of their own")
MIN_SESSIONS = 4                                 # of a participant's six sessions; fewer: the participant is left out
MIN_REPEAT, MIN_TRAVEL = 7, 16                   # fewer participants than this: the gate cannot be judged, the script stops
FEATURES, COVARS = hp.FEATURES, hp.COVARS        # gate 3: the 91 volumes; age, sex, eTIV protected (age linear here)
SHAMS = 10                                       # gate 3: sham harmonisations per participant left out
RESULT = "travelling_result.json"


# ---------------------------------------------------------------------------------------------------- inputs

def session_label(text):
    """``NOT1ACH003`` (also inside ``9999-01-01_ses-NOT1ACH003``) -> (``NOT1ACH``, 3)."""
    m = re.search(r"([A-Z]{3}\d[A-Z]{3})(\d{3})(?!\d)", str(text))
    return (m.group(1), int(m.group(2))) if m else (None, np.nan)


def load(data, work):
    """One row per T1w image of the dataset: ``sub``, ``label``, ``scanner``, ``rep`` (1 = the first session on that
    scanner), ``phase``, ``age``, ``sex`` (1 = male), PIE's volumes and eTIV (NaN where PIE produced none), ``qc_pass``
    (PIE's own rule) and ``usable`` (QC pass, an eTIV, all 15 volumes above 0); and the flow, as counts."""
    from pie.imaging.manifest import QC, t1_outliers

    root, w = Path(data) / DATASET, Path(work) / DATASET
    images = sorted(root.glob("sub-*/ses-*/anat/*_T1w.nii.gz"))
    d = pd.DataFrame({"sub": [p.name.split("_")[0][4:] for p in images], "label": [p.name.split("_")[1][4:] for p in images]})
    d["scanner"], d["rep"] = zip(*[session_label(x) for x in d["label"]]) if len(d) else ((), ())
    t = pd.read_csv(root / "participants.tsv", sep="\t", dtype=str)
    part = pd.DataFrame({"sub": t["participant_id"].str.replace("sub-", "", regex=False), "phase": t["phase"].str.strip(),
                         "age": pd.to_numeric(t["age"], errors="coerce"),
                         "sex": t["sex"].str.upper().str[0].map({"M": 1.0, "F": 0.0})})
    d = d.merge(part, on="sub", how="left")
    flow = {"t1w_images": int(len(d)), "participants": int(d["sub"].nunique()), "participants_tsv": int(len(part)),
            "no_age_sex_or_phase": int(d[["age", "sex", "phase"]].isna().any(axis=1).sum()),
            "unread_session_labels": int(d["scanner"].isna().sum())}
    sess = pd.read_csv(w / "sessions.csv", dtype={"image_id": str, "participant_id": str})
    where = sess["member_prefix"] if "member_prefix" in sess else sess["session"]      # the image's path in the dataset, else the session key
    sess["label"] = where.astype(str).str.extract(r"ses-([A-Za-z0-9]+)")[0]
    flow["indexed"] = int(len(sess))
    p = w / "fastsurfer_idps.csv"
    idps = pd.read_csv(p, dtype={"IMAGEID": str}, low_memory=False) if p.exists() and p.stat().st_size > 2 else pd.DataFrame(columns=["IMAGEID"])
    flow["segmented"] = int(len(idps))
    f = w / "failures.csv"
    flow["failure_lines"] = len([ln for ln in f.read_text().splitlines() if ln.strip()]) if f.exists() else 0
    cols = [c for c in dict.fromkeys([*KEYS, *FEATURES, "eTIV"])]
    if len(idps):
        idps = idps.join(t1_outliers(idps)).copy()
        idps["qc_pass"] = QC["t1"](idps).astype(bool)
        idps = idps.merge(sess[["image_id", "participant_id", "label"]], left_on="IMAGEID", right_on="image_id", how="left")
        idps = idps.rename(columns={"participant_id": "sub"}).drop_duplicates(["sub", "label"])
        have = [c for c in cols if c in idps]
        d = d.merge(idps[["sub", "label", "qc_pass", "t1_outlier", *have]], on=["sub", "label"], how="left")
    for c in ["qc_pass", "t1_outlier"]:
        d[c] = d[c].fillna(False).astype(bool) if c in d else False
    d = d.reindex(columns=[*d.columns, *[c for c in cols if c not in d]])
    d[cols] = d[cols].apply(pd.to_numeric, errors="coerce")
    d["usable"] = d["qc_pass"] & np.isfinite(d["eTIV"]) & (d[KEYS] > 0).all(axis=1) & d[["age", "sex", "phase", "scanner"]].notna().all(axis=1)
    flow.update(qc_pass=int(d["qc_pass"].sum()), with_etiv=int(np.isfinite(d["eTIV"]).sum()),
                with_all_15_volumes_above_0=int((d[KEYS] > 0).all(axis=1).sum()), usable=int(d["usable"].sum()),
                robust_z_outliers=int(d["t1_outlier"].sum()),
                usable_first_sessions=int((d["usable"] & (d["rep"] == 1)).sum()),
                usable_repeat_sessions=int((d["usable"] & (d["rep"] > 1)).sum()),
                usable_per_scanner={k: int(v) for k, v in d[d["usable"]].groupby("scanner").size().items()})
    return d, flow


def load_reference(data):
    """The authors' table (``all_idps.csv``): per session, FreeSurfer's (``fs_``) and FSL FIRST's (``first_``) volumes of
    the six grey structures, both sides, and the brainstem (FIRST's includes the fourth ventricle)."""
    t = pd.read_csv(Path(data) / DATASET / "all_idps.csv", low_memory=False, dtype={"session": str})
    key = t["session"].astype(str).str.extract(r"(\d+)_([A-Z0-9]+)$")
    out = pd.DataFrame({"sub": key[0], "label": key[1]})

    def first_of(names):
        v = pd.Series(np.nan, index=t.index)
        for n in names:
            if n in t:
                v = v.where(v.notna(), pd.to_numeric(t[n], errors="coerce"))
        return v

    for k in REF_KEYS:
        if k == "vol_Brain_Stem":
            fs, first = ["freesurfer_aseg_Volume_mm3_Brain-Stem"], ["T1_FIRST_brain_stem+4th_ventricle"]
        else:
            _, side, st = k.split("_", 2)
            fs = [f"freesurfer_aseg_Volume_mm3_{side}-{st}", f"freesurfer_aseg_Volume_mm3_{side}-{st}-Proper"]     # Thalamus-Proper: the name before FreeSurfer 7
            first = [f"T1_FIRST_{side.lower()}_{st.lower()}"]
        out[f"fs_{k}"], out[f"first_{k}"] = first_of(fs), first_of(first)
    return out.dropna(subset=["sub", "label"]).drop_duplicates(["sub", "label"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------- synthetic

def _design():
    """The planned sample's shape: (sub, phase, scanner, rep) for 165 sessions. Participant labels are made up."""
    rows = []
    for j, (ph, scanners) in enumerate(PHASES.items()):
        for i in range(10):
            sub = f"9{j}{i:03d}"
            rows += [(sub, ph, s, 1) for s in scanners]
            if i < len(REPEAT_SCANNERS[ph]):
                rows += [(sub, ph, REPEAT_SCANNERS[ph][i], r) for r in range(2, 7)]
    return rows


def synthetic(seed=1, noise_ratio=0.8, scanner_ratio=0.8, scanner_sd=1.5, inter_sd=0.5, lost=0, noise_scale=0.6, fs_b=1.0,
              vent_noise=1.0):
    """Fake tables in the form ``load`` and ``load_reference`` return; every value is generated.

    Each tool measures a participant's true volume times (1 + scanner offset + participant-by-scanner term + session
    noise). The reference tools' session noise is ``noise_scale`` of the published across-session error (other
    volumes: 2 %, the brainstem 1 %); their scanner offsets have SD ``scanner_sd`` %. PIE's session noise is
    ``noise_ratio`` times the reference's and its scanner offsets ``scanner_ratio`` times the reference's (the same
    offsets: both tools read the same images). The participant-by-scanner term (SD ``inter_sd`` %) is each tool's
    own. ``lost`` sessions are made unusable. ``fs_b`` multiplies FreeSurfer's noise and offsets in phase B (another
    FreeSurfer version there); ``vent_noise`` multiplies PIE's session noise of the lateral ventricles alone."""
    rng = np.random.default_rng(seed)
    design = _design()
    subs = sorted({r[0] for r in design})
    feats = list(dict.fromkeys([*KEYS, *FEATURES]))
    sd = {f: 2.0 for f in feats}
    sd.update({f"vol_{s}_{st}": noise_scale * PUBLISHED_ERROR[st] / ABS for st in STRUCT for s in ("Left", "Right")})
    sd["vol_Brain_Stem"] = 1.0
    noise = np.array([sd[f] for f in feats])
    vent = np.array([vent_noise if f in ("vol_Left_Lateral_Ventricle", "vol_Right_Lateral_Ventricle") else 1.0 for f in feats])
    between = np.array([0.35 if "Ventricle" in f or "Inf_Lat_Vent" in f else 0.09 for f in feats])
    base = rng.uniform(1500, 9000, len(feats))
    true = {s: base * np.exp(rng.normal(0, between)) for s in subs}
    tiv = {s: 1.5e6 * np.exp(rng.normal(0, 0.08)) for s in subs}
    age = {s: float(rng.integers(19, 51)) for s in subs}
    sex = {s: float(i % 2) for i, s in enumerate(subs)}
    scanners = sorted(VENDOR)
    offset = {s: rng.normal(0, scanner_sd, len(feats)) for s in scanners}
    tiv_offset = {s: rng.normal(0, 0.5) for s in scanners}
    inter = {tool: {(p, s): rng.normal(0, inter_sd, len(feats)) for p in subs for s in scanners} for tool in ("pie", "fs", "first")}
    rows, ref = [], []
    at = {f: i for i, f in enumerate(feats)}
    for sub, ph, s, rep in design:
        k_fs = fs_b if ph == "B" else 1.0
        scale = {"pie": (scanner_ratio, noise_ratio * vent), "fs": (k_fs, k_fs), "first": (1.0, 1.2)}
        v = {tool: true[sub] * (1 + (k_scan * offset[s] + inter[tool][(sub, s)] + k_noise * rng.normal(0, noise)) / 100)
             for tool, (k_scan, k_noise) in scale.items()}
        label = f"{s}{rep:03d}"
        row = {"sub": sub, "label": label, "scanner": s, "rep": rep, "phase": ph, "age": age[sub], "sex": sex[sub],
               "qc_pass": True, "t1_outlier": False, "eTIV": tiv[sub] * (1 + (tiv_offset[s] + rng.normal(0, 0.7)) / 100)}
        row.update(dict(zip(feats, v["pie"])))
        rows.append(row)
        ref.append({"sub": sub, "label": label, **{f"fs_{k}": v["fs"][at[k]] for k in REF_KEYS},
                    **{f"first_{k}": v["first"][at[k]] for k in REF_KEYS}})
    d, ref = pd.DataFrame(rows), pd.DataFrame(ref)
    for i in rng.choice(len(d), size=lost, replace=False):
        d.loc[i, "vol_Left_Putamen"] = 0.0        # an empty label: PIE's QC fails the session
        d.loc[i, "qc_pass"] = False
    d["usable"] = d["qc_pass"] & np.isfinite(d["eTIV"]) & (d[KEYS] > 0).all(axis=1)
    return d, ref


def write_inputs(d, ref, data, work):
    """The synthetic tables as files in the layout ``load`` and ``load_reference`` read, for a dry run of the whole
    script: empty image files (only their names are read), ``participants.tsv``, ``all_idps.csv``, PIE's two tables."""
    root, w = Path(data) / DATASET, Path(work) / DATASET
    w.mkdir(parents=True, exist_ok=True)
    for sub, label in zip(d["sub"], d["label"]):
        p = root / f"sub-{sub}" / f"ses-{label}" / "anat" / f"sub-{sub}_ses-{label}_T1w.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    one = d.drop_duplicates("sub")
    pd.DataFrame({"participant_id": "sub-" + one["sub"], "sex": one["sex"].map({1.0: "M", 0.0: "F"}), "age": one["age"].astype(int),
                  "phase": one["phase"]}).to_csv(root / "participants.tsv", sep="\t", index=False)
    t = pd.DataFrame({"session": ref["sub"] + "_" + ref["label"]})
    for k in REF_KEYS:
        if k == "vol_Brain_Stem":
            t["freesurfer_aseg_Volume_mm3_Brain-Stem"], t["T1_FIRST_brain_stem+4th_ventricle"] = ref[f"fs_{k}"], ref[f"first_{k}"]
        else:
            _, side, st = k.split("_", 2)
            proper = "-Proper" if st == "Thalamus" else ""                    # half the rows under the FreeSurfer 6 name
            old = ref["sub"].str[1] == "0"
            t[f"freesurfer_aseg_Volume_mm3_{side}-{st}"] = ref[f"fs_{k}"].where(~old) if proper else ref[f"fs_{k}"]
            if proper:
                t[f"freesurfer_aseg_Volume_mm3_{side}-{st}{proper}"] = ref[f"fs_{k}"].where(old)
            t[f"T1_FIRST_{side.lower()}_{st.lower()}"] = ref[f"first_{k}"]
    t.to_csv(root / "all_idps.csv")
    ids = [f"B{i:010d}" for i in range(len(d))]
    pd.DataFrame({"image_id": ids, "participant_id": d["sub"], "patno": np.arange(len(d)) + 10 ** 15,
                  "session": "9999-01-01_ses-" + d["label"],
                  "member_prefix": "sub-" + d["sub"] + "/ses-" + d["label"] + "/anat/sub-" + d["sub"] + "_ses-" + d["label"] + "_T1w.nii.gz"}
                 ).to_csv(w / "sessions.csv", index=False)
    feats = [c for c in dict.fromkeys([*KEYS, *FEATURES])]
    table = d[feats + ["eTIV"]].copy()
    table.insert(0, "IMAGEID", ids)
    table["BrainSegVol"] = 1.1e6
    table.to_csv(w / "fastsurfer_idps.csv", index=False)


# ---------------------------------------------------------------------------------------------------- statistics

def _ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def _spread(rows, cols, minimum=None):
    """Per participant with at least ``minimum`` rows (MIN_SESSIONS unless given): the variance of each column over the
    rows as a fraction of the squared mean, the degrees of freedom (rows - 1), the phase and the participant."""
    g = rows.groupby("sub", sort=True)
    n = g.size()
    keep = n.index[n >= (MIN_SESSIONS if minimum is None else minimum)]
    v = (g[cols].var(ddof=1) / g[cols].mean() ** 2).loc[keep].to_numpy(float)
    return v, (n.loc[keep] - 1).to_numpy(float), g["phase"].first().loc[keep].to_numpy(), keep.to_numpy()


def _pooled(v, df, idx=None):
    """The pooled spread within participants, % of the volume: sqrt(sum(df x cv^2) / sum(df)). With ``idx`` (bootstrap
    draws of participants), one row per draw."""
    if idx is None:
        return 100 * np.sqrt((v * df[:, None]).sum(0) / df.sum())
    return 100 * np.sqrt((v[idx] * df[idx][:, :, None]).sum(1) / df[idx].sum(1)[:, None])


def _boot(phase, b, rng):
    """Bootstrap draws of participants, within phase."""
    idx = np.empty((b, len(phase)), dtype=int)
    for ph in np.unique(phase):
        where = np.flatnonzero(phase == ph)
        idx[:, where] = rng.choice(where, size=(b, len(where)))
    return idx


def _by_structure(s, cols, structures):
    """Left and right averaged (the brainstem as it is); ``s`` is (..., columns in the order of ``cols``)."""
    at = {c: i for i, c in enumerate(cols)}
    return {st: s[..., at["vol_Brain_Stem"]] if st == "Brain_Stem" else (s[..., at[f"vol_Left_{st}"]] + s[..., at[f"vol_Right_{st}"]]) / 2
            for st in structures}


def _paired(rows, tool, minimum=None):
    """PIE's and a reference tool's spreads on the sessions where the tool has all 13 volumes."""
    tcols = [f"{tool}_{k}" for k in REF_KEYS]
    pr = rows[(rows[tcols] > 0).all(axis=1)]
    vp, df, phase, _ = _spread(pr, REF_KEYS, minimum)
    return vp, _spread(pr, tcols, minimum)[0], df, phase, len(pr)


def _median_ratio(vp, vt, df, idx=None):
    """The median over the six grey structures of PIE's pooled spread over a reference tool's (one value per
    bootstrap draw with ``idx``)."""
    p, t = _by_structure(_pooled(vp, df, idx), REF_KEYS, GREY), _by_structure(_pooled(vt, df, idx), REF_KEYS, GREY)
    return np.median(np.stack([p[k] / t[k] for k in GREY], axis=-1), axis=-1)


def stability(rows, b, rng, minimum, what):
    """PIE's spread within participants over ``rows`` (sessions on one scanner, or first sessions on six scanners),
    per structure, and the same for the authors' two tools on the sessions both have (complete pairs): pooled, in
    each phase, and with each participant left out in turn."""
    cols = KEYS + ["eTIV"]
    v, df, phase, _ = _spread(rows, cols)
    if len(df) < minimum:
        raise SystemExit(f"{what}: {len(df)} participants with {MIN_SESSIONS} or more usable sessions, fewer than {minimum}: "
                         "the gate cannot be judged. Nothing was computed.")
    s, sb = _pooled(v, df), _pooled(v, df, _boot(phase, b, rng))
    st, stb = _by_structure(s, cols, BILATERAL), _by_structure(sb, cols, BILATERAL)
    out = {"participants": int(len(df)), "sessions": int(df.sum() + len(df)), "degrees_of_freedom": int(df.sum()),
           "per_structure": {k: {"sd_pct": float(st[k]), "sd_ci95": _ci(stb[k])} for k in BILATERAL},
           "per_measure": {c: {"sd_one_session_pct": float(s[i]), "mdc95_pct": float(1.96 * np.sqrt(2) * s[i])} for i, c in enumerate(cols)}}
    for tool, name in (("fs", "freesurfer"), ("first", "first")):
        vp, vt, dfp, php, n_rows = _paired(rows, tool)
        idx = _boot(php, b, rng)
        both = GREY + ["Brain_Stem"]
        p, pb = _by_structure(_pooled(vp, dfp), REF_KEYS, both), _by_structure(_pooled(vp, dfp, idx), REF_KEYS, both)
        t, tb = _by_structure(_pooled(vt, dfp), REF_KEYS, both), _by_structure(_pooled(vt, dfp, idx), REF_KEYS, both)
        for k in both:
            out["per_structure"][k].update({f"pie_sd_pct_on_{name}_sessions": float(p[k]), f"{name}_sd_pct": float(t[k]),
                                            f"ratio_to_{name}": float(p[k] / t[k]), f"ratio_to_{name}_ci95": _ci(pb[k] / tb[k])})
        out[f"median_ratio_to_{name}"] = float(_median_ratio(vp, vt, dfp))
        out[f"median_ratio_to_{name}_ci95"] = _ci(_median_ratio(vp, vt, dfp, idx))
        out[f"paired_with_{name}"] = {"participants": int(len(dfp)), "sessions": int(n_rows)}
        phases = {}
        for ph in np.unique(php):
            m = np.flatnonzero(php == ph)
            draws = rng.choice(len(m), size=(b, len(m)))
            phases[str(ph)] = {"participants": int(len(m)), "ratio": float(_median_ratio(vp[m], vt[m], dfp[m])),
                               "ci95": _ci(_median_ratio(vp[m], vt[m], dfp[m], draws)) if len(m) > 1 else None}
        out[f"median_ratio_to_{name}_by_phase"] = phases
        loo = [float(_median_ratio(np.delete(vp, i, 0), np.delete(vt, i, 0), np.delete(dfp, i))) for i in range(len(dfp))]
        out[f"median_ratio_to_{name}_leaving_one_participant_out"] = [min(loo), max(loo)]
    return out, st, stb, (v, df, cols)


def within_scanner(d, b, rng):
    """Gate 1: the participants with repeats, their sessions on the scanner of the repeats."""
    home = d[d["rep"] > 1].groupby("sub")["scanner"].agg(lambda x: x.mode().iloc[0])
    rows = d[d["usable"] & (d["sub"].map(home) == d["scanner"])]
    out, st, stb, (v, df, cols) = stability(rows, b, rng, MIN_REPEAT, "Gate 1 (sessions)")
    for k in STRUCT:
        out["per_structure"][k].update({"error_abs_pct": float(ABS * st[k]), "error_abs_ci95": _ci(ABS * stb[k]),
                                        "published": PUBLISHED_ERROR[k], "ratio_to_published": float(ABS * st[k] / PUBLISHED_ERROR[k]),
                                        "ratio_to_published_ci95": _ci(ABS * stb[k] / PUBLISHED_ERROR[k]),
                                        "published_young_adults": float(YOUNG_ERROR[k]),
                                        "ratio_to_published_young_adults": float(ABS * st[k] / YOUNG_ERROR[k])})
    for name, group in (("_six_grey", GREY), ("", STRUCT)):      # gate 1b: the six grey structures; all seven: reported
        out[f"median_ratio_to_published{name}"] = float(np.median([ABS * st[k] / PUBLISHED_ERROR[k] for k in group]))
        out[f"median_ratio_to_published{name}_ci95"] = _ci(np.median(np.stack([ABS * stb[k] / PUBLISHED_ERROR[k] for k in group], axis=1), axis=1))
    loo = []
    for i in range(len(df)):
        one = _by_structure(_pooled(np.delete(v, i, 0), np.delete(df, i)), cols, STRUCT)
        loo.append({k: float(ABS * one[k] / PUBLISHED_ERROR[k]) for k in STRUCT})
    six, seven = [float(np.median([x[k] for k in GREY])) for x in loo], [float(np.median(list(x.values()))) for x in loo]
    out["ratio_to_published_leaving_one_participant_out"] = {"median_of_six_grey": [min(six), max(six)],
                                                             "median_of_seven": [min(seven), max(seven)],
                                                             **{k: [min(x[k] for x in loo), max(x[k] for x in loo)] for k in ALONE}}
    out["sessions_per_scanner"] = {k: int(v) for k, v in rows.groupby("scanner").size().items()}
    return out


def vendor_groups(rows, b, rng):
    """Reported: PIE against FreeSurfer across the scanners of one group only. Philips and GE corrected gradient
    distortion on the scanner. The shared Siemens images are not corrected; the authors corrected them offline before
    their own measurements, so on those scanners the two tools did not read the same image."""
    out = {}
    for name, siemens in (("philips_and_ge", False), ("siemens", True)):
        part = rows[(rows["scanner"].map(VENDOR) == "Siemens") == siemens]
        vp, vt, df, phase, _ = _paired(part, "fs", minimum=2)
        if len(df) < 2:
            continue
        p, t = _by_structure(_pooled(vp, df), REF_KEYS, GREY), _by_structure(_pooled(vt, df), REF_KEYS, GREY)
        out[name] = {"participants": int(len(df)), "sessions": int(df.sum() + len(df)),
                     "pie_median_sd_pct": float(np.median([p[k] for k in GREY])),
                     "freesurfer_median_sd_pct": float(np.median([t[k] for k in GREY])),
                     "median_ratio_to_freesurfer": float(_median_ratio(vp, vt, df)),
                     "median_ratio_to_freesurfer_ci95": _ci(_median_ratio(vp, vt, df, _boot(phase, b, rng)))}
    return out


def age_groups(rows):
    """Reported: PIE's spread across scanners in the participants under 30 and in those of 30 or more."""
    v, df, _, subs = _spread(rows, KEYS)
    age = rows.groupby("sub")["age"].first().reindex(subs).to_numpy(float)
    out = {}
    for name, m in (("under_30", age < 30), ("30_or_over", age >= 30)):
        if m.sum() >= 2:
            s = _by_structure(_pooled(v[m], df[m]), KEYS, BILATERAL)
            out[name] = {"participants": int(m.sum()), "median_of_seven_sd_pct": float(np.median([s[k] for k in STRUCT])),
                         **{k: float(s[k]) for k in BILATERAL}}
    return out


def across_scanners(d, b, rng):
    """Gate 2: every participant's first sessions, one per scanner."""
    rows = d[d["usable"] & (d["rep"] == 1)]
    out = stability(rows, b, rng, MIN_TRAVEL, "Gate 2 (scanners)")[0]
    out["by_vendor_group"] = vendor_groups(rows, b, rng)
    out["by_age"] = age_groups(rows)
    return out


def icc_a1(m):
    """ICC(A,1): absolute agreement of single measurements; ``m`` is participants x scanners, complete."""
    n, k = m.shape
    grand = m.mean()
    msr = k * ((m.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def agreement(d):
    """Reported: ICC(A,1) across the six scanners of a phase (participants with all six), mean of the two phases and of
    left and right; and each scanner's mean offset from a participant's own mean over their scanners, in %."""
    first = d[d["usable"] & (d["rep"] == 1)]
    icc, off = {}, {}
    for tool, cols in (("pie", KEYS), ("freesurfer", [f"fs_{k}" for k in REF_KEYS])):
        names = KEYS if tool == "pie" else REF_KEYS
        structures = BILATERAL if tool == "pie" else GREY + ["Brain_Stem"]
        per, rel_all = [], []
        for ph, scanners in PHASES.items():
            block = first[(first["phase"] == ph) & first["scanner"].isin(scanners) & (first[cols] > 0).all(axis=1)]
            full = block.groupby("sub").size()
            block = block[block["sub"].isin(full.index[full == len(scanners)])]
            if block["sub"].nunique() < 3:
                continue
            per.append([icc_a1(block.pivot(index="sub", columns="scanner", values=c).to_numpy(float)) for c in cols])
            rel = block[cols] / block.groupby("sub")[cols].transform("mean") - 1
            rel_all.append(pd.DataFrame(_by_structure(100 * rel.to_numpy(float), names, structures)).assign(scanner=block["scanner"].to_numpy()))
        if not per:
            continue
        icc[tool] = {k: float(v) for k, v in _by_structure(np.mean(per, axis=0), names, structures).items()}
        g = pd.concat(rel_all).groupby("scanner")
        off[tool] = {s: {"participants": int(len(x)), **{k: {"mean_pct": float(x[k].mean()), "se_pct": float(x[k].sem())} for k in structures}}
                     for s, x in g}
    return {"icc_across_scanners": icc, "scanner_offsets": off}


def _fit_apply(train, test, feats):
    """ComBat fitted on ``train`` (scanner as batch; age, sex and eTIV protected, age linear) and applied to ``test``."""
    cov = [c for c in COVARS if train[c].nunique() > 1]          # a covariate constant in the training rows cannot be fitted
    _, model = combat(train, feats, "scanner", cov, nonlinear=())
    return combat_apply(model, test), set(COVARS) - set(cov)


def pairwise(d):
    """Reported: the mean absolute % difference between two scanners' volumes of one participant (first sessions),
    for pairs of scanners of one vendor and of two vendors."""
    first = d[d["usable"] & (d["rep"] == 1)]
    out = {}
    for tool, cols, names, structures in (("pie", KEYS, KEYS, BILATERAL),
                                          ("freesurfer", [f"fs_{k}" for k in REF_KEYS], REF_KEYS, GREY + ["Brain_Stem"])):
        rows = first[(first[cols] > 0).all(axis=1)]
        diffs = {"same_vendor": [], "different_vendor": []}
        for _, g in rows.groupby("sub"):
            v, s = g[cols].to_numpy(float), g["scanner"].to_numpy()
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    kind = "same_vendor" if VENDOR[s[i]] == VENDOR[s[j]] else "different_vendor"
                    diffs[kind].append(200 * np.abs(v[i] - v[j]) / (v[i] + v[j]))
        out[tool] = {kind: {"pairs": len(x), **{k: float(val) for k, val in _by_structure(np.mean(x, axis=0), names, structures).items()}}
                     for kind, x in diffs.items() if x}
    return out


def harmonisation(d, b, rng):
    """Gate 3: within a phase, ComBat fitted on the other participants' first sessions and applied to the participant
    left out. On samples this small ComBat pulls every value a little towards its covariate model, scanner effect or
    not, so the comparison is with a sham: the same fit with the training sessions' scanner labels shuffled within
    participant (SHAMS times), applied to the same left-out sessions."""
    first = d[d["usable"] & (d["rep"] == 1)].reset_index(drop=True)
    n = first.groupby("sub").size()
    first = first[first["sub"].map(n) >= MIN_SESSIONS].reset_index(drop=True)
    feats = [f for f in FEATURES if np.isfinite(first[f]).all() and (first[f] > 0).all()]
    missing = [k for k in KEYS if k not in feats]
    if missing:
        raise SystemExit(f"Gate 3: volumes of the test are not among the harmonised features: {missing}")
    done, sham, dropped, fits = [], [[] for _ in range(SHAMS)], set(), 0
    for ph, scanners in PHASES.items():
        block = first[(first["phase"] == ph) & first["scanner"].isin(scanners)]
        for sub in sorted(block["sub"].unique()):
            train, test = block[block["sub"] != sub], block[block["sub"] == sub]
            test = test[test["scanner"].isin(train["scanner"].unique())]
            out, gone = _fit_apply(train, test, feats)
            done.append(out)
            dropped |= gone
            fits += 1
            for j in range(SHAMS):
                shuffled = train.groupby("sub")["scanner"].transform(lambda x: rng.permutation(x.to_numpy()))
                sham[j].append(_fit_apply(train.assign(scanner=shuffled), test, feats)[0])
    after = pd.concat(done).sort_index()
    before = first.loc[after.index]
    va, df, phase, _ = _spread(after, KEYS)
    vb = _spread(before, KEYS)[0]
    vs = np.mean([_spread(pd.concat(rows).sort_index(), KEYS)[0] for rows in sham], axis=0)
    idx = _boot(phase, b, rng)
    a, ab = _by_structure(_pooled(va, df), KEYS, BILATERAL), _by_structure(_pooled(va, df, idx), KEYS, BILATERAL)
    u, ub = _by_structure(_pooled(vb, df), KEYS, BILATERAL), _by_structure(_pooled(vb, df, idx), KEYS, BILATERAL)
    z, zb = _by_structure(_pooled(vs, df), KEYS, BILATERAL), _by_structure(_pooled(vs, df, idx), KEYS, BILATERAL)
    people = _by_structure((after.groupby("sub")[KEYS].mean().std(ddof=1) / before.groupby("sub")[KEYS].mean().std(ddof=1)).to_numpy(float),
                           KEYS, BILATERAL)
    return {"participants": int(len(df)), "sessions": int(len(after)), "fits": fits, "sham_fits": fits * SHAMS, "features": len(feats),
            "features_left_out": [f for f in FEATURES if f not in feats], "covariates_dropped_in_a_fit": sorted(dropped),
            "per_structure": {k: {"before_sd_pct": float(u[k]), "after_sd_pct": float(a[k]), "sham_sd_pct": float(z[k]),
                                  "ratio": float(a[k] / z[k]), "ratio_ci95": _ci(ab[k] / zb[k]),
                                  "after_over_before": float(a[k] / u[k]), "sham_over_before": float(z[k] / u[k]),
                                  "between_people_sd_after_over_before": float(people[k])} for k in BILATERAL},
            "median_ratio": float(np.median([a[k] / z[k] for k in STRUCT])),
            "median_ratio_ci95": _ci(np.median(np.stack([ab[k] / zb[k] for k in STRUCT], axis=1), axis=1)),
            "median_after_over_before": float(np.median([a[k] / u[k] for k in STRUCT])),
            "median_sham_over_before": float(np.median([z[k] / u[k] for k in STRUCT]))}


def reading(res):
    w, a, h = res["within_scanner"], res["across_scanners"], res["harmonisation"]
    g1a = bool(w["median_ratio_to_freesurfer_ci95"][1] <= MARGIN)
    g1b = bool(w["median_ratio_to_published_six_grey_ci95"][1] <= 1
               and w["per_structure"]["Hippocampus"]["ratio_to_published_ci95"][1] <= 1)
    vent = bool(w["per_structure"]["Lateral_Ventricle"]["ratio_to_published_ci95"][1] <= 1)
    g2a = bool(a["median_ratio_to_freesurfer_ci95"][1] <= MARGIN)
    g2b = bool(all(x["ratio"] <= MARGIN for x in a["median_ratio_to_freesurfer_by_phase"].values()))
    lo, hi = h["median_ratio_ci95"]
    g3 = "reduces" if hi < 1 else "increases" if lo > 1 else "no reduction shown"
    g1, g2 = g1a and g1b, g2a and g2b
    return {"gate1a_against_freesurfer": g1a, "gate1b_against_published_error": g1b, "gate1_sessions": g1,
            "gate2a_pooled": g2a, "gate2b_each_phase": g2b, "gate2_scanners": g2, "gate3_harmonisation": g3,
            "lateral_ventricles": "within the published error" if vent else "not within the published error",
            "outcome": "validated" if g1 and g2 else "not validated", "scope": SCOPE}


def analyse(d, ref, flow, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    m = d.merge(ref, on=["sub", "label"], how="left")
    flow = dict(flow, with_reference_row=int(m[f"fs_{REF_KEYS[0]}"].notna().sum()),
                with_all_freesurfer_volumes=int((m[[f"fs_{k}" for k in REF_KEYS]] > 0).all(axis=1).sum()),
                with_all_first_volumes=int((m[[f"first_{k}" for k in REF_KEYS]] > 0).all(axis=1).sum()))
    res = {"flow": flow, "within_scanner": within_scanner(m, b, rng), "across_scanners": across_scanners(m, b, rng),
           "harmonisation": harmonisation(m, b, rng), **agreement(m), "difference_between_two_scanners": pairwise(m)}
    w, a = res["within_scanner"]["per_structure"], res["across_scanners"]["per_structure"]
    res["across_over_within"] = {k: {"pie": float(a[k]["sd_pct"] / w[k]["sd_pct"]),
                                     "freesurfer": float(a[k]["freesurfer_sd_pct"] / w[k]["freesurfer_sd_pct"]) if "freesurfer_sd_pct" in a[k] else None}
                                 for k in BILATERAL}
    res["reading"] = reading(res)
    return res


# ---------------------------------------------------------------------------------------------------- calibration

SCENARIOS = {
    "as expected (PIE 0.8 of the reference)": {},
    "equal to the reference": {"noise_ratio": 1.0, "scanner_ratio": 1.0},
    "PIE better (0.6)": {"noise_ratio": 0.6, "scanner_ratio": 0.6},
    "session noise x 1.25": {"noise_ratio": 1.25, "scanner_ratio": 1.0},
    "session noise x 1.67 (at the published error)": {"noise_ratio": 1 / 0.6, "scanner_ratio": 1.0},
    "session noise x 2": {"noise_ratio": 2.0, "scanner_ratio": 1.0},
    "scanner offsets x 1.25": {"noise_ratio": 1.0, "scanner_ratio": 1.25},
    "scanner offsets x 1.5": {"noise_ratio": 1.0, "scanner_ratio": 1.5},
    "scanner offsets x 2": {"noise_ratio": 1.0, "scanner_ratio": 2.0},
    "noise and offsets x 1.25": {"noise_ratio": 1.25, "scanner_ratio": 1.25},
    "noise and offsets x 1.5": {"noise_ratio": 1.5, "scanner_ratio": 1.5},
    "no scanner offsets": {"scanner_sd": 0.0},
    "small scanner offsets (0.5 %)": {"scanner_sd": 0.5},
    "large scanner offsets (3 %)": {"scanner_sd": 3.0},
    "offsets differ by person (no common offset)": {"scanner_sd": 0.0, "inter_sd": 2.0},
    "eight sessions lost": {"lost": 8},
    "lateral ventricles alone noisy (PIE 1.2 of the published error there)": {"vent_noise": 2.5},
    "phase B's FreeSurfer 1.5 x noisier; PIE equal to phase A's": {"noise_ratio": 1.0, "scanner_ratio": 1.0, "fs_b": 1.5},
    "phase B's FreeSurfer 1.5 x noisier; PIE 1.35 x phase A's": {"noise_ratio": 1.35, "scanner_ratio": 1.35, "fs_b": 1.5},
    "sizes as published for phase A (2.1 % within, 3.5 % across); PIE equal": {"noise_ratio": 1.0, "scanner_ratio": 1.0,
                                                                              "noise_scale": 0.48, "scanner_sd": 2.75},
    "sizes as published for phase A; PIE 25 % worse": {"noise_ratio": 1.25, "scanner_ratio": 1.25, "noise_scale": 0.48,
                                                       "scanner_sd": 2.75},
}
PARTS = ["gate1a_against_freesurfer", "gate1b_against_published_error", "gate1_sessions", "gate2a_pooled", "gate2b_each_phase",
         "gate2_scanners"]


def _one_set(task):
    name, i, b = task
    d, ref = synthetic(seed=1000 + i, **SCENARIOS[name])
    try:
        r = analyse(d, ref, {}, b=b, seed=SEED + i)
    except SystemExit:
        return None
    return (r["reading"], r["within_scanner"]["median_ratio_to_published_six_grey"], r["within_scanner"]["median_ratio_to_freesurfer"],
            r["across_scanners"]["median_ratio_to_freesurfer"], r["harmonisation"]["median_ratio"])


def calibrate(n, out, b=300, workers=1):
    from concurrent.futures import ProcessPoolExecutor

    rows = []
    for name in SCENARIOS:
        tasks = [(name, i, b) for i in range(n)]
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                got = list(ex.map(_one_set, tasks))
        else:
            got = [_one_set(t) for t in tasks]
        ok = [g for g in got if g is not None]
        g3 = [g[0]["gate3_harmonisation"] for g in ok]
        rows.append({"scenario": name, "sets": n, "stopped": n - len(ok),
                     **{k: sum(bool(g[0][k]) for g in ok) for k in PARTS},
                     "validated": sum(g[0]["outcome"] == "validated" for g in ok),
                     "ventricles_within": sum(g[0]["lateral_ventricles"] == "within the published error" for g in ok),
                     "gate3_reduces": g3.count("reduces"), "gate3_no_reduction": g3.count("no reduction shown"), "gate3_increases": g3.count("increases"),
                     "median_gate1b_ratio": float(np.median([g[1] for g in ok])), "median_gate1a_ratio": float(np.median([g[2] for g in ok])),
                     "median_gate2_ratio": float(np.median([g[3] for g in ok])), "median_gate3_ratio": float(np.median([g[4] for g in ok]))})
        print(json.dumps(rows[-1]), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "travelling_calibration.json").write_text(json.dumps(rows, indent=1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", help="folder holding the ds004712 dataset folder")
    ap.add_argument("--work", help="folder holding PIE's work dir for it (<work>/ds004712)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true", help="dry run of the whole script on generated tables")
    ap.add_argument("--calibrate", type=int, metavar="N", help="N synthetic sets per scenario")
    ap.add_argument("--boot", type=int, default=B)
    ap.add_argument("--seed", type=int, default=1, help="seed of the synthetic set")
    ap.add_argument("--workers", type=int, default=1, help="processes for --calibrate")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.calibrate:
        calibrate(a.calibrate, out, b=min(a.boot, 300), workers=a.workers)
        return
    if a.synthetic:
        d, ref = synthetic(seed=a.seed)
        write_inputs(d, ref, out / "fake_inputs" / "data", out / "fake_inputs" / "work")
        data, work, name = out / "fake_inputs" / "data", out / "fake_inputs" / "work", "travelling_synthetic.json"
    else:
        if not (a.data and a.work):
            ap.error("--data and --work are needed (or --synthetic / --calibrate)")
        if (out / RESULT).exists():
            raise SystemExit(f"{out / RESULT} exists: this test runs once. A rerun is a new, dated pre-registration.")
        data, work, name = a.data, a.work, RESULT
    d, flow = load(data, work)
    res = analyse(d, load_reference(data), flow, b=a.boot)
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(res, indent=1))
    print(json.dumps({"flow": res["flow"], "reading": res["reading"]}, indent=1))


if __name__ == "__main__":
    main()
