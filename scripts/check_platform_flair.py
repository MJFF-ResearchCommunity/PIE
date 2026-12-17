#!/usr/bin/env python
"""Platform check 3: does PIE's FLAIR white-matter-hyperintensity path (TrUE-Net ``mwsc``, FastSurfer preparation) on
this machine reproduce the reference machine's values for the same PPMI FLAIRs?

The frozen rule is in documentation/preregistration_platform_arm64.md (check 3). Three commands:

    select    draw the scans (fixed seed) from the reference machine's FLAIR table; write the archive members and
              zip series to extract
    run       process them here with pie.imaging.flair.process_subject, as the reference run did, twice (runs a, b)
    compare   WMH volume against the reference table; verdict; aggregates only printed

    python scripts/check_platform_flair.py select --features R/flair_features.csv --index R/flair_index.csv --work W
    python scripts/check_platform_flair.py run --work W --zips Z --fastsurfer F
    python scripts/check_platform_flair.py compare --work W --features R/flair_features.csv

The reference values are the laptop's ``flair_truenet_fs/flair_features.csv`` (11 Nov 2026). Its inputs are used as
they were: the PPMI FLAIR series from the same zips, and the laptop's own FastSurfer files for the T1 (so FastSurfer is
not part of this check; check 1 covers it). Nothing here reads a clinical or outcome variable. The tables in the work
folder hold participant numbers and image IDs and are never committed; the printed summary and the result JSON hold
aggregates only.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SEED = 20261217
VENDORS = ("Siemens", "GE", "Philips")
DIMS = (True, False)                     # 3D, 2D
N_PER_CELL, SPARES_PER_CELL = 2, 1       # 12 scans; one spare per cell, used only if a drawn scan's inputs are missing
MIN_WMH_MM3 = 100.0                      # eligibility: reference WMH volume (three in four of the reference table)
REL_BAR = 0.02                           # |here - reference| <= max(REL_BAR * reference, VOXEL_FLOOR voxels), every scan
VOXEL_FLOOR = 5
FS_FILES = ("mri/orig.mgz", "mri/mask.mgz", "mri/orig_nu.mgz", "mri/aparc.DKTatlas+aseg.deep.mgz")
ARCHIVE_ROOT = "Imaging/derived/fastsurfer"   # member prefix in the laptop's imaging_derived_fastsurfer.tar
RUNS = ("a", "b")
REPORTED = ("wm_mm3", "wmh_n_lesions", "wmh_pv_mm3", "wmh_deep_mm3", "reg_flair_t1_mi", "flair_wm_median")
RESULT = "flair_platform_result.json"


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().map({"true": True, "false": False})


def eligible(features: pd.DataFrame) -> pd.DataFrame:
    """Reference rows that can be drawn: no error, a WMH volume of at least ``MIN_WMH_MM3``, one of the three main
    manufacturers, a known 2D/3D flag."""
    t = features.copy()
    err = t["error"].fillna("").astype(str).str.strip() if "error" in t else pd.Series("", index=t.index)
    t["wmh_ref"] = pd.to_numeric(t["wmh_mm3"], errors="coerce")
    t["is_3d"] = _bool(t["flair_3d"])
    t = t[(err == "") & (t["wmh_ref"] >= MIN_WMH_MM3) & t["manufacturer"].isin(VENDORS) & t["is_3d"].notna()]
    t = t.assign(patno=t["patno"].astype(int)).sort_values("patno").drop_duplicates("patno")
    return t.reset_index(drop=True)


def select(features: pd.DataFrame, seed=SEED) -> pd.DataFrame:
    """Per manufacturer x 2D/3D cell, in a fixed order, ``N_PER_CELL + SPARES_PER_CELL`` scans in draw order (the first
    ``N_PER_CELL`` are drawn scans, the rest spares)."""
    t = eligible(features)
    rng = np.random.default_rng(seed)
    out = []
    for v in VENDORS:
        for d in DIMS:
            pool = t[(t["manufacturer"] == v) & (t["is_3d"] == d)].reset_index(drop=True)
            order = rng.permutation(len(pool))[: N_PER_CELL + SPARES_PER_CELL]
            for rank, i in enumerate(order):
                r = pool.iloc[i]
                out.append({"cell": f"{v}|{'3D' if d else '2D'}", "rank": rank, "role": "drawn" if rank < N_PER_CELL else "spare",
                            "patno": int(r["patno"]), "fs_image_id": str(r["fs_image_id"]), "manufacturer": v, "flair_3d": bool(d),
                            "acquisition_date": str(r["acquisition_date"]), "n_series": int(float(r["n_series"])),
                            "wmh_ref": float(r["wmh_ref"])})
    return pd.DataFrame(out)


def series_of(selection: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """The series rows each reference job received: the index's selected FLAIR rows of that participant on the
    acquisition date the reference row records (``batch.session_rows`` returns every row of one date), with the 3D flag
    PIE computes (``flair.flag_flair_3d``). ``n_series`` of the reference row must equal their number (checked)."""
    from pie.imaging.flair import flag_flair_3d

    idx = index.copy()
    idx["n_files"] = pd.to_numeric(idx["n_files"])          # flag_flair_3d compares it with 100, as on the index PIE reads
    idx["flair_3d"] = flag_flair_3d(idx)
    idx = idx[_bool(idx["selected"]).fillna(False)]
    idx = idx.assign(patno=idx["patno"].astype(int), date=idx["date"].astype(str), zip_name=idx["zip"].astype(str).str.rsplit("/", n=1).str[-1])
    rows = []
    for s in selection.itertuples():
        g = idx[(idx["patno"] == s.patno) & (idx["date"] == s.acquisition_date)]
        rows.append(g.assign(n_series_ref=s.n_series))
    return pd.concat(rows, ignore_index=True)[["patno", "zip_name", "prefix", "desc", "date", "n_files", "flair_3d", "n_series_ref"]]


def members(selection: pd.DataFrame) -> list[str]:
    return [f"{ARCHIVE_ROOT}/{sid}/{f}" for sid in selection["fs_image_id"] for f in FS_FILES]


def inputs_complete(s, series: pd.DataFrame, zips: Path, fastsurfer: Path) -> bool:
    if not all((fastsurfer / s.fs_image_id / f).exists() for f in FS_FILES):
        return False
    rows = series[series["patno"] == s.patno]
    if rows.empty or len(rows) != s.n_series:
        return False
    for zn, g in rows.groupby("zip_name"):
        if not (zips / zn).exists():
            return False
        names = zipfile.ZipFile(zips / zn).namelist()
        if not all(any(n.startswith(p) and n.endswith(".dcm") for n in names) for p in g["prefix"]):
            return False
    return True


def choose(selection: pd.DataFrame, complete) -> pd.DataFrame:
    """Per cell, the first ``N_PER_CELL`` scans in draw order whose inputs are complete (``complete(row) -> bool``)."""
    keep = []
    for _, g in selection.sort_values(["cell", "rank"]).groupby("cell", sort=False):
        ok = [r for r in g.itertuples() if complete(r)]
        keep += [r.Index for r in ok[:N_PER_CELL]]
    return selection.loc[sorted(keep)]


def process_one(s, series: pd.DataFrame, zips: Path, fastsurfer: Path, work: Path, fn=None) -> dict:
    """``flair.process_subject`` as the reference run called it (``--method truenet --truenet-prep fastsurfer``), with the
    zip paths pointed at the copies here. Never raises: failures go to ``error``, as in ``flair._job``."""
    if fn is None:
        from pie.imaging.flair import process_subject as fn
    rows = [{"zip": str(zips / r.zip_name), "prefix": r.prefix, "desc": r.desc, "date": r.date, "n_files": int(r.n_files),
             "flair_3d": bool(r.flair_3d)} for r in series[series["patno"] == s.patno].itertuples()]
    t0 = time.time()
    try:
        out = fn(int(s.patno), rows, str(fastsurfer / s.fs_image_id), str(work), keep_nifti=False, method="truenet", prep="fastsurfer")
        out["error"] = ""
    except Exception as e:  # noqa: BLE001 (a failure is a result here)
        out = {"patno": int(s.patno), "error": f"{type(e).__name__}: {str(e)[:200]}"}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _err(x) -> str:
    """The error cell as text; an empty cell reads back from CSV as NaN."""
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x).strip()


def voxel_mm3(v) -> float:
    try:
        return float(np.prod([float(x) for x in str(v).split("x")]))
    except ValueError:
        return float("nan")


def compare(used: pd.DataFrame, reference: pd.DataFrame, here: dict) -> tuple[pd.DataFrame, dict]:
    """Per scan: reference and new WMH volume, the bound, and the reported measures; then the verdict. ``here`` maps a
    run label to its table."""
    ref = reference.assign(patno=reference["patno"].astype(int)).set_index("patno")
    if ref.index.duplicated().any():
        raise ValueError("the reference table has more than one row for a participant")
    runs = {k: v.assign(patno=v["patno"].astype(int)).set_index("patno") for k, v in here.items()}
    rows = []
    for s in used.itertuples():
        r = ref.loc[s.patno]
        a = runs["a"].loc[s.patno] if s.patno in runs["a"].index else None
        row = {"cell": s.cell, "patno": s.patno, "wmh_ref": float(r["wmh_mm3"]), "error_a": "" if a is None else _err(a.get("error"))}
        if a is None or row["error_a"]:
            row.update(processed=False)
            rows.append(row)
            continue
        vox = voxel_mm3(r["voxel_mm"])
        new = float(a["wmh_mm3"])
        bound = max(REL_BAR * row["wmh_ref"], VOXEL_FLOOR * vox)
        row.update(processed=True, wmh_new=new, diff=new - row["wmh_ref"], rel=abs(new - row["wmh_ref"]) / row["wmh_ref"],
                   voxel_mm3=vox, bound=bound, within=abs(new - row["wmh_ref"]) <= bound,
                   same_series=str(a.get("series_desc")) == str(r["series_desc"]), same_grid=(str(a.get("shape")) == str(r["shape"]) and
                                                                                         str(a.get("voxel_mm")) == str(r["voxel_mm"])))
        for m in REPORTED:
            x, y = pd.to_numeric(r.get(m), errors="coerce"), pd.to_numeric(a.get(m), errors="coerce")
            row[f"{m}_ref"], row[f"{m}_new"] = x, y
        b = runs.get("b")
        if b is not None and s.patno in b.index and not _err(b.loc[s.patno].get("error")):
            row["wmh_b"] = float(b.loc[s.patno]["wmh_mm3"])
        rows.append(row)
    t = pd.DataFrame(rows)
    cells = {f"{v}|{'3D' if d else '2D'}" for v in VENDORS for d in DIMS}
    complete = len(t) == len(cells) * N_PER_CELL and set(t["cell"]) == cells
    processed = bool(t["processed"].all()) if len(t) else False
    within = bool(t["within"].fillna(False).all()) if processed else False
    verdict = "pass" if complete and processed and within else ("incomplete" if not complete else "fail")
    return t, {"verdict": verdict, "scans": int(len(t)), "complete": bool(complete), "all_processed": processed,
               "all_within": within, "bar": f"|here - reference| <= max({REL_BAR:.0%} of reference, {VOXEL_FLOOR} voxels)"}


def summary(t: pd.DataFrame, v: dict) -> dict:
    """Aggregates only (no participant number or image ID)."""
    p = t[t["processed"]] if "processed" in t else t.iloc[0:0]
    out = dict(v)
    if len(p):
        out.update(largest_rel_diff=float(p["rel"].max()), median_rel_diff=float(p["rel"].median()),
                   identical_wmh=int((p["diff"] == 0).sum()), within_bar=int(p["within"].sum()),
                   bound_set_by_voxel_floor=int((p["bound"] > REL_BAR * p["wmh_ref"]).sum()),
                   same_series=int(p["same_series"].sum()), same_grid=int(p["same_grid"].sum()),
                   ref_wmh_range=[float(p["wmh_ref"].min()), float(p["wmh_ref"].max())],
                   by_cell={c: sorted(round(float(x), 5) for x in g["rel"]) for c, g in p.groupby("cell")})
        rep = {}
        for m in REPORTED:
            x, y = p[f"{m}_ref"].astype(float), p[f"{m}_new"].astype(float)
            d = (y - x).abs()
            rep[m] = {"identical": int((d == 0).sum()), "largest_abs_diff": float(d.max()),
                      "largest_rel_diff": float((d / x.abs().replace(0, np.nan)).max()) if m != "wmh_n_lesions" else None}
        out["reported"] = rep
        if "wmh_b" in p:
            ab = (p["wmh_b"] - p["wmh_new"]).abs()
            out["run_b_vs_a"] = {"compared": int(ab.notna().sum()), "identical": int((ab == 0).sum()),
                                 "largest_rel_diff": float((ab / p["wmh_new"]).max())}
    return out


# ------------------------------------------------------------------------------------------------------------ commands
def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def cmd_select(a):
    w = Path(a.work)
    w.mkdir(parents=True, exist_ok=True)
    if (w / "selection.csv").exists():
        raise SystemExit("selection.csv exists: the selection is drawn once")
    feats, idx = _read(a.features), _read(a.index)
    sel = select(feats)
    ser = series_of(sel, idx)
    sel.to_csv(w / "selection.csv", index=False)
    ser.to_csv(w / "series.csv", index=False)
    (w / "members_fastsurfer.txt").write_text("\n".join(members(sel)) + "\n")
    ser[["zip_name", "prefix"]].drop_duplicates().to_csv(w / "zip_prefixes.csv", index=False)
    n_rows = ser.groupby("patno").size()
    mism = int(sum(n_rows.get(s.patno, 0) != s.n_series for s in sel.itertuples()))
    print(f"eligible {len(eligible(feats))} of {len(feats)}; drawn {int((sel['role'] == 'drawn').sum())}, spares {int((sel['role'] == 'spare').sum())}; "
          f"cells {sel.groupby('cell').size().to_dict()}; series rows {len(ser)} in {ser['zip_name'].nunique()} zips; "
          f"scans whose series count differs from the reference row: {mism}")


def cmd_run(a):
    import subprocess

    import torch

    from pie.imaging.convert import DCM2NIIX
    from pie.imaging.flair import truenet_env

    truenet_env()                                     # FSL, TrUE-Net and its weights: fail before any scan, not per scan
    dcm = subprocess.run([DCM2NIIX, "-v"], capture_output=True, text=True)
    w, zips, fs = Path(a.work), Path(a.zips), Path(a.fastsurfer)
    sel, ser = _read(w / "selection.csv"), _read(w / "series.csv")
    sel = sel.assign(patno=sel["patno"].astype(int), rank=sel["rank"].astype(int), n_series=sel["n_series"].astype(int))
    ser = ser.assign(patno=ser["patno"].astype(int), flair_3d=_bool(ser["flair_3d"]))
    used = choose(sel, lambda s: inputs_complete(s, ser, zips, fs))
    used.to_csv(w / "used.csv", index=False)
    info = {"machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__,
            "cuda": bool(torch.cuda.is_available()), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dcm2niix": next((ln.strip() for ln in (dcm.stdout + dcm.stderr).splitlines() if "version" in ln.lower()), ""),
            "used": int(len(used)), "spares_used": int((used["role"] == "spare").sum()), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(json.dumps(info), flush=True)
    for run in RUNS:
        out = w / f"here_{run}.csv"
        if out.exists():
            raise SystemExit(f"{out} exists: each run is made once")
        rows = []
        for s in used.itertuples():
            rows.append(process_one(s, ser, zips, fs, w / f"run_{run}"))
            print(f"run {run}: {len(rows)} of {len(used)} done, {sum(bool(r['error']) for r in rows)} errors, last {rows[-1]['seconds']} s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    info["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (w / "run_info.json").write_text(json.dumps(info, indent=1))


def cmd_compare(a):
    w = Path(a.work)
    if (w / RESULT).exists():
        raise SystemExit(f"{RESULT} exists: the comparison is made once")
    used = _read(w / "used.csv")
    used = used.assign(patno=used["patno"].astype(int))
    here = {r: _read(w / f"here_{r}.csv") for r in RUNS if (w / f"here_{r}.csv").exists()}
    t, v = compare(used, _read(a.features), here)
    t.to_csv(w / "comparison.csv", index=False)
    s = summary(t, v)
    (w / RESULT).write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--features", required=True); s.add_argument("--index", required=True); s.add_argument("--work", required=True)
    r = sub.add_parser("run")
    r.add_argument("--work", required=True); r.add_argument("--zips", required=True); r.add_argument("--fastsurfer", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--work", required=True); c.add_argument("--features", required=True)
    a = ap.parse_args(argv)
    {"select": cmd_select, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
