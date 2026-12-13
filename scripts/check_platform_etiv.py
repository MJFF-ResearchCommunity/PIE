"""Platform check for the eTIV step (documentation/preregistration_platform_arm64.md, check 2), and the eTIV fill a
pass allows: FreeSurfer's talairach registration as PIE runs it (``fastsurfer.talairach_etiv``, the function
``run --etiv`` calls) on a second machine, against the eTIV the first machine wrote to ``fastsurfer_idps.csv`` for
the same scans.

    run      eTIV for the listed subject folders on this machine -> a table, one row per scan
    compare  that table against the reference fastsurfer_idps.csv -> verdict (gate: every scan within REL_TOL)
    fill     write the eTIV of a run table into a copy of fastsurfer_idps.csv, only where the cell is empty

A subject folder needs mri/orig.mgz, mri/orig_nu.mgz and mri/aparc.DKTatlas+aseg.deep.mgz. FreeSurfer is found
through PIE_FREESURFER_HOME and PIE_FS_LICENSE. Tables hold image IDs and stay in the work folder; only aggregates
are printed.

    PYTHONPATH=. python scripts/check_platform_etiv.py run --subjects S --sids sids.txt --out etiv_run.csv
    PYTHONPATH=. python scripts/check_platform_etiv.py compare --run etiv_run.csv --table fastsurfer_idps.csv --out DIR
    PYTHONPATH=. python scripts/check_platform_etiv.py fill --run etiv_run.csv --table fastsurfer_idps.csv --out new.csv
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REL_TOL = 0.001                 # gate: |eTIV here - eTIV reference| / eTIV reference <= 0.1 % in every compared scan
NEEDED = ("mri/orig.mgz", "mri/orig_nu.mgz", "mri/aparc.DKTatlas+aseg.deep.mgz")
COLUMNS = ["IMAGEID", "eTIV", "afd", "seconds", "error"]


def _one(args):
    """eTIV for one subject folder, exactly as ``run --etiv`` computes it; an error is kept, not raised."""
    subjects, sid = args
    from pie.imaging.fastsurfer import talairach_etiv

    t0 = time.monotonic()
    row = {"IMAGEID": sid, "eTIV": float("nan"), "afd": "", "error": ""}
    try:
        missing = [f for f in NEEDED if not (Path(subjects) / sid / f).exists()]
        if missing:
            raise FileNotFoundError("missing " + ", ".join(missing))
        row["eTIV"] = talairach_etiv(subjects, sid)
        row["afd"] = (Path(subjects) / sid / "mri" / "transforms" / "talairach.afd").read_text().strip()
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def run(subjects, sids, out, workers=1):
    """One row per scan in ``out``; scans already there without an error are kept (the step itself reuses a finished
    registration). The table is rewritten after every scan."""
    out = Path(out)
    rows = pd.read_csv(out, dtype={"IMAGEID": str}).fillna({"error": "", "afd": ""}).to_dict("records") if out.exists() else []
    rows = [r for r in rows if not r["error"]]
    done = {r["IMAGEID"] for r in rows}
    todo = [s for s in sids if s not in done]
    print(f"{len(todo)} scans to run ({len(done)} done)", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for k, row in enumerate(ex.map(_one, [(str(subjects), s) for s in todo]), 1):
            rows.append(row)
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False)
            if row["error"] or k % 20 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} {'ERROR ' + row['error'] if row['error'] else 'ok'}", flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def xfm_values(path):
    """The 12 numbers of a talairach.xfm's linear transform."""
    values = Path(path).read_text().split("Linear_Transform =", 1)[1].replace(";", " ").split()
    return np.array([float(v) for v in values[:12]])


def compare(run_table, reference, rel_tol=REL_TOL):
    """Verdict from two tables with ``IMAGEID`` and ``eTIV``: the run on this machine and the reference
    fastsurfer_idps.csv. Compared: the run's scans that have a reference eTIV. Pass: at least one such scan, every one
    has an eTIV here (registration done and accepted by talairach_afd), and every relative difference is within
    ``rel_tol``."""
    ref = reference[["IMAGEID", "eTIV"]].drop_duplicates("IMAGEID").rename(columns={"eTIV": "eTIV_ref"})
    m = run_table.merge(ref, on="IMAGEID", how="left")
    c = m[m["eTIV_ref"].notna()]
    rel = (c["eTIV"] - c["eTIV_ref"]).abs() / c["eTIV_ref"]
    missing = c["eTIV"].isna()
    res = {"n_run": int(len(m)), "n_without_reference": int(m["eTIV_ref"].isna().sum()), "n_compared": int(len(c)),
           "n_without_etiv_here": int(missing.sum()), "n_errors": int(c["error"].fillna("").astype(str).str.len().gt(0).sum()),
           "n_identical": int((c["eTIV"] == c["eTIV_ref"]).sum()), "rel_tol": rel_tol,
           "rel_diff_max": float(rel.max()) if rel.notna().any() else None,
           "rel_diff_median": float(rel.median()) if rel.notna().any() else None,
           "n_over_tol": int((rel > rel_tol).sum()),
           "seconds_median": float(pd.to_numeric(c["seconds"], errors="coerce").median()) if "seconds" in c and len(c) else None}
    res["pass"] = bool(len(c) > 0 and not missing.any() and (rel <= rel_tol).all())
    return res, c.assign(rel_diff=rel)


def compare_xfm(sids, subjects, ref_subjects):
    """Reported, not gated: the registration itself against the reference machine's file, where that file exists."""
    same, diffs, n = 0, [], 0
    for s in sids:
        a, b = (Path(d) / s / "mri" / "transforms" / "talairach.xfm" for d in (subjects, ref_subjects))
        if not (a.exists() and b.exists()):
            continue
        n += 1
        same += a.read_text() == b.read_text()
        diffs.append(float(np.abs(xfm_values(a) - xfm_values(b)).max()))
    return {"n_with_reference_xfm": n, "n_identical_xfm": int(same), "max_abs_element_diff": max(diffs) if diffs else None}


def fill(table, run_table):
    """A copy of ``table`` (every cell read as text) with eTIV written from ``run_table`` where the cell is empty and
    the run has a value. A cell that already holds an eTIV is left alone. Nothing else changes."""
    t = table.copy()
    v = run_table.dropna(subset=["eTIV"]).drop_duplicates("IMAGEID").set_index("IMAGEID")["eTIV"]
    target = t["IMAGEID"].isin(v.index)
    empty = t["eTIV"].astype(str).str.strip().isin(("", "nan"))
    todo = target & empty
    t.loc[todo, "eTIV"] = t.loc[todo, "IMAGEID"].map(v).map(lambda x: repr(float(x)))
    info = {"rows": int(len(t)), "rows_filled": int(todo.sum()), "rows_already_set_left_alone": int((target & ~empty).sum()),
            "run_values_without_a_row": int((~v.index.isin(t["IMAGEID"])).sum()),
            "rows_with_etiv_before": int((~empty).sum()), "rows_with_etiv_after": int((~empty).sum() + todo.sum())}
    other = [c for c in t.columns if c != "eTIV"]
    assert t[other].equals(table[other]) and t.loc[~todo, "eTIV"].equals(table.loc[~todo, "eTIV"])
    return t, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--subjects", required=True, help="folder of FastSurfer subject folders")
    r.add_argument("--sids", required=True, help="text file, one image ID (folder name) per line")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("--run", required=True)
    c.add_argument("--table", required=True, help="the reference machine's fastsurfer_idps.csv")
    c.add_argument("--subjects", help="this machine's subject folders (for the transform comparison)")
    c.add_argument("--ref-subjects", help="folders holding the reference machine's mri/transforms/talairach.xfm")
    c.add_argument("--out", required=True)
    f = sub.add_parser("fill")
    f.add_argument("--run", required=True)
    f.add_argument("--table", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.mode == "run":
        from pie.imaging import freesurfer
        try:                                           # one message instead of the same error for every scan
            freesurfer.fs_env()
        except RuntimeError as e:
            raise SystemExit(str(e))
        if not Path("/bin/tcsh").exists():
            raise SystemExit("FreeSurfer's talairach_avi needs /bin/tcsh: sudo apt install tcsh")
        sids = [s.strip() for s in Path(a.sids).read_text().split() if s.strip()]
        t = run(Path(a.subjects), sids, a.out, a.workers)
        print(f"{len(t)} scans; with eTIV {int(t['eTIV'].notna().sum())}; errors {int(t['error'].fillna('').astype(str).str.len().gt(0).sum())}; "
              f"rejected by talairach_afd {int(t['afd'].eq('fail').sum())}; median {pd.to_numeric(t['seconds']).median():.0f} s a scan")
        return t
    run_table = pd.read_csv(a.run, dtype={"IMAGEID": str})
    if a.mode == "compare":
        res, pairs = compare(run_table, pd.read_csv(a.table, usecols=["IMAGEID", "eTIV"], dtype={"IMAGEID": str}))
        if a.subjects and a.ref_subjects:
            res["transform"] = compare_xfm(list(pairs["IMAGEID"]), a.subjects, a.ref_subjects)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(out / "etiv_pairs.csv", index=False)
        (out / "etiv_verdict.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        print("PASS" if res["pass"] else "FAIL")
        return res
    table = pd.read_csv(a.table, dtype=str, keep_default_na=False)
    new, info = fill(table, run_table)
    new.to_csv(a.out, index=False)
    print(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    main()
