#!/usr/bin/env python
"""Platform check: does FastSurfer segmentation on this machine match the reference machine's output for the same scans?

The frozen rule is in documentation/preregistration_platform_arm64.md. Three commands:

    select    draw the scans (fixed seed) from the reference machine's IDP table, outside a frozen sample
    run       segment them here with the functions pie.imaging.run uses
    compare   label overlap and volumes against the reference machine's FastSurfer folders; table and verdict

    python scripts/check_platform_segmentation.py select --idps fastsurfer_idps.csv --frozen sids.csv \
        --nifti-listing nifti_listing.txt --out W/selection.csv
    python scripts/check_platform_segmentation.py run --selection W/selection.csv --nifti-root R/nifti --work W
    python scripts/check_platform_segmentation.py compare --selection W/selection.csv --reference R/fastsurfer \
        --work W --out W/comparison.csv

Nothing here reads a clinical or outcome variable. The selection and comparison tables hold image IDs: they stay in
the work folder and are never committed. The printed summary is aggregates only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SEG, STATS = "mri/aparc.DKTatlas+aseg.deep.mgz", "stats/aseg+DKT.stats"

# The gate: the structures whose repeatability documentation/validation.md reports (T1 structural).
GATE = {4: "Left-Lateral-Ventricle", 43: "Right-Lateral-Ventricle", 10: "Left-Thalamus", 49: "Right-Thalamus",
        11: "Left-Caudate", 50: "Right-Caudate", 12: "Left-Putamen", 51: "Right-Putamen",
        17: "Left-Hippocampus", 53: "Right-Hippocampus", 18: "Left-Amygdala", 54: "Right-Amygdala", 16: "Brain-Stem"}
DICE_BAR = 0.99          # every gate structure, every scan
VOLUME_BAR = 0.01        # |new - reference| / reference, every gate structure, every scan
N_SCANS, SEED = 10, 20261212
QUOTA = (("siemens", 4), ("ge", 3), ("philips", 3))


def vendor(name) -> str:
    text = str(name).lower()
    return next((v for v in ("siemens", "philips") if v in text), "ge" if text.startswith("ge") else "other")


def select(idps: pd.DataFrame, frozen_patnos, available_ids, n=N_SCANS, seed=SEED, quota=QUOTA) -> pd.DataFrame:
    """The scans to compare: one per participant (lowest image ID), outside the frozen sample's participants, with an
    input file available; ``quota`` per manufacturer, drawn with a fixed seed, topped up from the rest if a
    manufacturer has too few."""
    t = idps[["PATNO", "IMAGEID", "Manufacturer"]].copy()
    t = t[t["IMAGEID"].isin(set(available_ids)) & ~t["PATNO"].isin(set(frozen_patnos))]
    t = t.sort_values("IMAGEID").drop_duplicates("PATNO").reset_index(drop=True)
    t["vendor"] = t["Manufacturer"].map(vendor)
    rng = np.random.default_rng(seed)

    def draw(pool, k):
        return pool.iloc[np.sort(rng.choice(len(pool), size=min(k, len(pool)), replace=False))]

    picked = pd.concat([draw(t[t["vendor"] == name], k) for name, k in quota])
    if len(picked) < n:
        picked = pd.concat([picked, draw(t[~t["IMAGEID"].isin(picked["IMAGEID"])], n - len(picked))])
    return picked[["PATNO", "IMAGEID", "vendor"]].reset_index(drop=True)


def volumes_by_id(stats_path) -> dict:
    """{segmentation id: (structure name, volume mm3)} from a FastSurfer/FreeSurfer .stats table."""
    out = {}
    for line in Path(stats_path).read_text().splitlines():
        if line and not line.startswith("#"):
            c = line.split()
            out[int(c[1])] = (c[4], float(c[3]))
    return out


def dice_by_label(a: np.ndarray, b: np.ndarray) -> dict:
    """{label: Dice} for every non-zero label in either map. A label absent from one map has Dice 0."""
    a, b = a.ravel().astype(np.int64), b.ravel().astype(np.int64)
    size = int(max(a.max(), b.max())) + 1
    na, nb = np.bincount(a, minlength=size), np.bincount(b, minlength=size)
    both = np.bincount(a[a == b], minlength=size)
    return {int(l): float(2.0 * both[l] / (na[l] + nb[l])) for l in np.flatnonzero(na + nb) if l != 0}


def compare_scan(reference: Path, new: Path) -> tuple[list, dict]:
    """(one row per label, scan summary) for one scan's two FastSurfer folders."""
    import nibabel as nib

    ref, got = nib.load(reference / SEG), nib.load(new / SEG)
    summary = {"same_grid": ref.shape == got.shape and np.allclose(ref.affine, got.affine, atol=1e-4)}
    if not summary["same_grid"]:
        return [], summary
    a, b = np.asarray(ref.dataobj), np.asarray(got.dataobj)
    labelled = (a != 0) | (b != 0)
    summary["labelled_voxels"] = int(labelled.sum())
    summary["differing_voxels"] = int((a != b).sum())
    for name in ("orig.mgz", "orig_nu.mgz"):
        if (reference / "mri" / name).is_file() and (new / "mri" / name).is_file():
            x = np.asarray(nib.load(reference / "mri" / name).dataobj).astype(np.float64)
            y = np.asarray(nib.load(new / "mri" / name).dataobj).astype(np.float64)
            summary[f"{name}_max_abs_diff"] = float(np.abs(x - y).max()) if x.shape == y.shape else float("nan")
    dice = dice_by_label(a, b)
    vr, vn = volumes_by_id(reference / STATS), volumes_by_id(new / STATS)
    rows = []
    for label in sorted(set(dice) | set(vr) | set(vn)):
        r, g = vr.get(label, (None, np.nan)), vn.get(label, (None, np.nan))
        rel = abs(g[1] - r[1]) / r[1] if r[1] and r[1] > 0 else np.nan
        rows.append({"label": label, "name": r[0] or g[0] or GATE.get(label, ""), "gate": label in GATE,
                     "dice": dice.get(label, np.nan), "vol_reference": r[1], "vol_new": g[1], "rel_diff": rel})
    return rows, summary


def verdict(table: pd.DataFrame, n_selected: int) -> dict:
    """Pass needs every selected scan compared on the same grid, and every gate structure of every scan at
    Dice >= DICE_BAR and relative volume difference <= VOLUME_BAR."""
    gate = table[table["gate"]]
    complete = table["IMAGEID"].nunique() == n_selected and len(gate) == n_selected * len(GATE)
    by = gate.groupby("label").agg(min_dice=("dice", "min"), max_rel_diff=("rel_diff", "max"))
    rest = table[~table["gate"]]
    ok = (complete and bool(gate["dice"].notna().all() and gate["rel_diff"].notna().all())
          and float(gate["dice"].min()) >= DICE_BAR and float(gate["rel_diff"].max()) <= VOLUME_BAR)
    return {"scans_selected": n_selected, "scans_compared": int(table["IMAGEID"].nunique()), "complete": bool(complete),
            "gate_min_dice": float(gate["dice"].min()) if len(gate) else None,
            "gate_max_rel_volume_diff": float(gate["rel_diff"].max()) if len(gate) else None,
            "gate_by_structure": {GATE[int(l)]: {"min_dice": round(float(r.min_dice), 5),
                                                 "max_rel_diff": round(float(r.max_rel_diff), 5)}
                                  for l, r in by.iterrows()},
            "other_labels": int(rest["label"].nunique()),
            "other_min_dice": float(rest["dice"].min()) if len(rest) else None,
            "other_median_dice": float(rest["dice"].median()) if len(rest) else None,
            "other_max_rel_volume_diff": float(rest["rel_diff"].max()) if len(rest) else None,
            "dice_bar": DICE_BAR, "volume_bar": VOLUME_BAR, "passed": bool(ok)}


# ---------------------------------------------------------------- commands

def cmd_select(a):
    idps = pd.read_csv(a.idps, usecols=["PATNO", "IMAGEID", "Manufacturer"], low_memory=False)
    frozen = pd.read_csv(a.frozen)["PATNO"]
    names = [l.strip() for l in Path(a.nifti_listing).read_text().splitlines() if l.strip().endswith("_T1w.nii.gz")]
    available = {Path(n).name.removesuffix("_T1w.nii.gz") for n in names}
    picked = select(idps, frozen, available)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(a.out, index=False)
    print(f"selected {len(picked)} scans, {picked['PATNO'].nunique()} participants; by manufacturer "
          f"{picked['vendor'].value_counts().to_dict()}; in the frozen sample: "
          f"{int(picked['PATNO'].isin(set(frozen)).sum())}; written to {a.out}")


def cmd_run(a):
    sys.path.insert(0, str(REPO))
    from pie.imaging import fastsurfer as fsf

    picked = pd.read_csv(a.selection)
    work = Path(a.work).resolve()
    sd = work / "fastsurfer"
    niftis = [Path(a.nifti_root) / str(r.PATNO) / f"{r.IMAGEID}_T1w.nii.gz" for r in picked.itertuples()]
    missing = [n for n in niftis if not n.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} input files are missing under {a.nifti_root}")
    t0 = time.monotonic()
    fsf.segment_batch(niftis, sd, threads=a.threads, device=a.device)       # as pie.imaging.run: one GPU process
    t1 = time.monotonic()
    done = 0
    for n, r in zip(niftis, picked.itertuples()):
        if not (sd / r.IMAGEID / SEG).exists():                              # the batch skipped it: single-scan path
            fsf.segment(n, sd, r.IMAGEID, threads=a.threads, device=a.device)
        if not fsf.complete_segmentation(sd, r.IMAGEID):
            raise SystemExit("a segmentation could not be completed")
        fsf.finish_stats(sd, r.IMAGEID, threads=a.threads)
        done += 1
    print(f"segmented and measured {done} of {len(picked)} scans on {a.device}: inference {t1 - t0:.0f} s, "
          f"stats {time.monotonic() - t1:.0f} s")


def cmd_compare(a):
    picked = pd.read_csv(a.selection)
    rows, scans = [], []
    for r in picked.itertuples():
        ref, new = Path(a.reference) / r.IMAGEID, Path(a.work) / "fastsurfer" / r.IMAGEID
        if not ((ref / SEG).is_file() and (ref / STATS).is_file() and (new / SEG).is_file() and (new / STATS).is_file()):
            scans.append({"IMAGEID": r.IMAGEID, "compared": False})
            continue
        scan_rows, summary = compare_scan(ref, new)
        rows += [{"IMAGEID": r.IMAGEID, "vendor": r.vendor, **x} for x in scan_rows]
        scans.append({"IMAGEID": r.IMAGEID, "compared": bool(scan_rows), **summary})
    table = pd.DataFrame(rows, columns=["IMAGEID", "vendor", "label", "name", "gate", "dice", "vol_reference",
                                        "vol_new", "rel_diff"])
    out = Path(a.out)
    table.to_csv(out, index=False)
    per_scan = pd.DataFrame(scans)
    per_scan.to_csv(out.with_name(out.stem + "_scans.csv"), index=False)
    result = verdict(table, len(picked))
    if "differing_voxels" in per_scan:
        share = per_scan["differing_voxels"] / per_scan["labelled_voxels"]
        result["identical_label_maps"] = int((per_scan["differing_voxels"] == 0).sum())
        result["differing_voxel_share_max"] = float(share.max())
        result["differing_voxel_share_median"] = float(share.median())
    for name in ("orig.mgz", "orig_nu.mgz"):
        col = f"{name}_max_abs_diff"
        if col in per_scan:
            result[f"{name}_identical_scans"] = int((per_scan[col] == 0).sum())
            result[f"{name}_max_abs_diff"] = float(per_scan[col].max())
    out.with_name(out.stem + "_verdict.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--idps", required=True); s.add_argument("--frozen", required=True)
    s.add_argument("--nifti-listing", required=True); s.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--selection", required=True); r.add_argument("--nifti-root", required=True)
    r.add_argument("--work", required=True); r.add_argument("--device", default="cuda")
    r.add_argument("--threads", type=int, default=4)
    c = sub.add_parser("compare")
    c.add_argument("--selection", required=True); c.add_argument("--reference", required=True)
    c.add_argument("--work", required=True); c.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"select": cmd_select, "run": cmd_run, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
