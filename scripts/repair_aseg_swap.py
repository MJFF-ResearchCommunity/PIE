"""Repair FastSurfer subjects whose aseg.auto_noCCseg.mgz belongs to another scan (found 11 Nov 2026).

Cause: FastSurfer's multi-subject ``run_prediction.py`` (pinned d0d7d39) reassigns ``aseg_name`` inside its subject
loop, so after the first subject of a batch every aseg is saved into that first subject's folder: it ends up with the
batch's last aseg, the others get none (``fastsurfer.complete_segmentation`` derived those, correctly). N4
(``orig_nu.mgz``) ran on the wrong aseg, and the stats and the talairach/eTIV follow from ``orig_nu``.

  census   every subject's mask.mgz and aseg.auto_noCCseg.mgz against the derivation from its own segmentation
  repair   per affected subject, recompute aseg, orig_nu, stats and talairach/eTIV in a scratch copy with PIE's own
           functions; back the old files up; install the new ones, aseg last (until it is replaced the surface
           stream's alignment check refuses the subject, so no run reads a half-repaired subject)
  impact   old vs new volumes and eTIV (aggregates only)
  idps     rebuild fastsurfer_idps.csv; flair / embed  drop the rows built on a repaired subject (backed up first)

Identifiers stay in --out, outside the repository.
"""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

FS = Path("Imaging/derived/fastsurfer").resolve()
OLD = ("mri/aseg.auto_noCCseg.mgz", "mri/orig_nu.mgz", "stats/aseg+DKT.stats")
STALE = ("mri/nu.mgz", "mri/transforms/orig_nu_to_MNI152NLin2009cAsym_affine_v2.tfm")   # built from the old orig_nu


def _census_one(sid):
    import nibabel as nib
    import numpy as np
    from pie.imaging.fastsurfer import derive_mask_aseg

    mri = FS / sid / "mri"
    try:
        seg = nib.load(mri / "aparc.DKTatlas+aseg.deep.mgz")
        mask, aseg = derive_mask_aseg(seg)
        ok = {}
        for name, arr in (("mask", mask), ("aseg", aseg)):
            f = nib.load(mri / ("mask.mgz" if name == "mask" else "aseg.auto_noCCseg.mgz"))
            ok[f"{name}_ok"] = bool(np.allclose(f.affine, seg.affine) and np.array_equal(np.asarray(f.dataobj), arr))
        return {"fs_image_id": sid, **ok, "error": ""}
    except Exception as e:
        return {"fs_image_id": sid, "mask_ok": None, "aseg_ok": None, "error": f"{type(e).__name__}: {e}"[:200]}


def census(out, workers):
    sids = sorted(p.parent.parent.name for p in FS.glob("*/mri/aparc.DKTatlas+aseg.deep.mgz"))
    with ProcessPoolExecutor(workers) as ex:
        c = pd.DataFrame(ex.map(_census_one, sids, chunksize=8))
    c.to_csv(out / "census.csv", index=False)
    print(f"subjects {len(c)}; aseg differs {(c.aseg_ok == False).sum()}; mask differs {(c.mask_ok == False).sum()}; "
          f"unreadable {(c.error != '').sum()}")


def _repair_one(job):
    from pie.imaging.fastsurfer import complete_segmentation, finish_stats, talairach_etiv

    sid, out, threads = job
    live, scratch, backup = FS / sid, out / "scratch" / sid, out / "backup" / sid
    try:
        shutil.rmtree(scratch, ignore_errors=True)
        (scratch / "mri").mkdir(parents=True)
        for f in ("orig.mgz", "aparc.DKTatlas+aseg.deep.mgz", "mask.mgz"):
            shutil.copy2(live / "mri" / f, scratch / "mri" / f)
        complete_segmentation(scratch.parent, sid)                  # aseg from this subject's own segmentation
        finish_stats(scratch.parent, sid, threads=threads)          # N4 -> orig_nu, then the stats
        etiv = talairach_etiv(scratch.parent, sid)                  # as run --etiv (three_t False)
        new = ["mri/orig_nu.mgz", "stats/aseg+DKT.stats"]
        new += [str(p.relative_to(scratch)) for p in sorted((scratch / "mri" / "transforms").iterdir())]
        for rel in set(OLD) | set(new) | set(STALE):                # back up before anything changes, never over a backup
            src, dst = live / rel, backup / rel
            if (src.exists() or src.is_symlink()) and not (dst.exists() or dst.is_symlink()):
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, backup / rel, follow_symlinks=False)
        for rel in STALE:
            (live / rel).unlink(missing_ok=True)
        for rel in new + ["mri/aseg.auto_noCCseg.mgz"]:             # aseg last; each file replaced atomically
            tmp = (live / rel).with_name(f".repair.{Path(rel).name}")
            tmp.parent.mkdir(parents=True, exist_ok=True)               # no transforms/ in subjects never run --etiv
            tmp.unlink(missing_ok=True)
            shutil.copy2(scratch / rel, tmp, follow_symlinks=False)
            os.replace(tmp, live / rel)
        return {"fs_image_id": sid, "etiv_new": etiv, "error": ""}
    except Exception as e:
        return {"fs_image_id": sid, "etiv_new": None, "error": f"{type(e).__name__}: {e}"[:300]}


def repair(out, workers, threads):
    c = pd.read_csv(out / "census.csv")
    todo = c.loc[(c.aseg_ok == False) | (c.mask_ok == False), "fs_image_id"].tolist()
    prev = pd.read_csv(out / "repair.csv").fillna({"error": ""}) if (out / "repair.csv").exists() else None
    rows = prev[prev.error == ""].to_dict("records") if prev is not None else []      # resume: errors are retried
    done = {r["fs_image_id"] for r in rows}
    todo = [s for s in todo if s not in done]
    print(f"to repair {len(todo)} (already done {len(done)})", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(_repair_one, [(s, out, threads) for s in todo]), start=1):
            rows.append(r)
            pd.DataFrame(rows).to_csv(out / "repair.csv", index=False)
            print(f"{k}/{len(todo)} {'ok' if not r['error'] else 'ERROR ' + r['error']}", flush=True)


def impact(out):
    import numpy as np
    from pie.imaging.fastsurfer import etiv_from_xfm, parse_stats

    r = pd.read_csv(out / "repair.csv").fillna({"error": ""})
    rows = []
    for sid in r.loc[r.error == "", "fs_image_id"]:
        b, n = out / "backup" / sid, FS / sid
        old, new = parse_stats(b / "stats/aseg+DKT.stats"), parse_stats(n / "stats/aseg+DKT.stats")
        t = "mri/transforms/talairach"                                # absent before: segmented after the eTIV run
        rows.append({**{f"old|{k}": v for k, v in old.items()}, **{f"new|{k}": v for k, v in new.items()},
                     **{f"{w}|eTIV": etiv_from_xfm(d / f"{t}.xfm") if (d / f"{t}.xfm").exists() else np.nan
                        for w, d in (("old", b), ("new", n))},
                     **{f"{w}|afd": (d / f"{t}.afd").read_text().strip() if (d / f"{t}.afd").exists() else "none"
                        for w, d in (("old", b), ("new", n))}})
    d = pd.DataFrame(rows)
    keys = [k[4:] for k in d if k.startswith("new|") and k != "new|afd" and f"old|{k[4:]}" in d]
    res = []
    for k in keys:
        o, n = pd.to_numeric(d[f"old|{k}"], errors="coerce"), pd.to_numeric(d[f"new|{k}"], errors="coerce")
        ok = o.notna() & n.notna() & (o.abs() > 0)
        if ok.sum() < 3:
            continue
        pct = (100 * (n[ok] - o[ok]) / o[ok]).abs()
        res.append({"measure": k, "n": int(ok.sum()), "r": np.corrcoef(o[ok], n[ok])[0, 1],
                    "median_abs_pct": pct.median(), "p95_abs_pct": pct.quantile(.95), "max_abs_pct": pct.max()})
    res = pd.DataFrame(res).sort_values("median_abs_pct")
    res.to_csv(out / "impact.csv", index=False)
    print(f"subjects {len(d)}; afd pass->fail {((d['old|afd'] == 'pass') & (d['new|afd'] == 'fail')).sum()}, "
          f"fail->pass {((d['old|afd'] == 'fail') & (d['new|afd'] == 'pass')).sum()}")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(res.round(4).to_string(index=False))


def _repaired(out):
    r = pd.read_csv(out / "repair.csv").fillna({"error": ""})
    return set(r.loc[r.error == "", "fs_image_id"])


def idps(out):
    """Rebuild fastsurfer_idps.csv as ``run --features-only`` does with the cached sessions.csv (no zips needed), after
    backing the old table up; report which rows changed (only repaired subjects should)."""
    from pie.imaging.features import build_idp_table
    from pie.imaging.run import _with_metadata

    work = FS.parent
    old_csv = work / "fastsurfer_idps.csv"
    backup = work / "fastsurfer_idps.pre_20261111.csv"
    if not backup.exists():
        shutil.copy2(old_csv, backup)
    old = pd.read_csv(backup, low_memory=False)
    sessions = pd.read_csv(work / "sessions.csv", dtype={"image_id": str}, parse_dates=["session_date"])
    new = build_idp_table(_with_metadata(sessions, work), FS)
    tmp = work / "fastsurfer_idps.csv.partial"
    new.to_csv(tmp, index=False)
    new = pd.read_csv(tmp, low_memory=False)                    # compare as read back, like every consumer
    tmp.replace(old_csv)
    key = "IMAGEID" if "IMAGEID" in new else "image_id"
    cols = [c for c in old if c in new and c != key]
    a, b = old.set_index(key)[cols], new.set_index(key)[cols]
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    diff = ~((a == b) | (a.isna() & b.isna()) | (a.apply(pd.to_numeric, errors="coerce").sub(
        b.apply(pd.to_numeric, errors="coerce")).abs() < 1e-9))
    changed = diff.any(axis=1)
    rep = _repaired(out)
    print(f"rows old {len(old)}, new {len(new)}; changed {int(changed.sum())} "
          f"(repaired {int(changed[changed.index.isin(rep)].sum())} of {len(rep)}; others {int(changed[~changed.index.isin(rep)].sum())}); "
          f"columns only in old {sorted(set(old) - set(new))}, only in new {sorted(set(new) - set(old))}")
    print("columns changed outside the repaired rows:", sorted(diff.loc[~diff.index.isin(rep)].any()[lambda s: s].index)[:20])


def flair(out):
    """Drop TrUE-Net rows built on a repaired subject (their orig_nu changed), so the frozen FLAIR command redoes them."""
    f = FS.parent / "flair_truenet_fs" / "flair_features.csv"
    backup = f.with_name("flair_features.pre_20261111.csv")
    if backup.exists():                                         # a second pass would drop the rows already redone
        print(f"flair: {backup.name} exists, rows already dropped once; nothing done", flush=True)
        return
    shutil.copy2(f, backup)
    t = pd.read_csv(f, low_memory=False)
    drop = t["fs_image_id"].astype(str).isin(_repaired(out))
    t[~drop].to_csv(f.with_name(".flair_features.partial.csv"), index=False)
    os.replace(f.with_name(".flair_features.partial.csv"), f)
    print(f"flair rows {len(t)}; dropped {int(drop.sum())} built on a repaired subject", flush=True)


def embed(out):
    """Drop embedding rows of repaired subjects (built on the old orig_nu): ``embed run`` skips ids already present."""
    rep = _repaired(out)
    for f in sorted(f for f in FS.parent.glob("embeddings*.csv") if ".pre_" not in f.name):
        backup = f.with_name(f"{f.stem}.pre_20261111.csv")
        if backup.exists():
            print(f"{f.name}: backup exists, rows already dropped once; nothing done", flush=True)
            continue
        shutil.copy2(f, backup)
        t = pd.read_csv(f, dtype={"IMAGEID": str}, low_memory=False)
        drop = t["IMAGEID"].isin(rep)
        t[~drop].to_csv(f.with_name(f".{f.name}.partial"), index=False)
        os.replace(f.with_name(f".{f.name}.partial"), f)
        print(f"{f.name}: rows {len(t)}; dropped {int(drop.sum())} built on a repaired subject", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["census", "repair", "impact", "idps", "flair", "embed"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"census": lambda: census(a.out, a.workers), "repair": lambda: repair(a.out, a.workers, a.threads),
     "impact": lambda: impact(a.out), "idps": lambda: idps(a.out), "flair": lambda: flair(a.out),
     "embed": lambda: embed(a.out)}[a.step]()
