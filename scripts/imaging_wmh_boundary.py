"""Exploratory WMH boundary recovery from archived native G1 masks. See imaging_followup_plan.md."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

import analyse_flair_wmh as score
from run_flair_wmh_g1 import test_subjects as challenge_subjects
from pie.stats.agreement import icc21

SEED = 20261217


def grow(flair, seed, spacing):
    """Return expanded mask and distance envelope. No label or fitted parameters enter."""
    seed = np.asarray(seed, bool)
    flair = np.asarray(flair, float)
    spacing = np.asarray(spacing, float)
    if seed.shape != flair.shape or seed.ndim != 3 or spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Required: one 3D grid and three positive voxel dimensions")
    if not seed.any():
        return seed.copy(), seed.copy()
    dist = ndimage.distance_transform_edt(~seed, sampling=spacing)
    near = dist <= 3
    ring = flair[(dist >= 4) & (dist <= 12) & (flair > 0) & np.isfinite(flair)]
    if len(ring) < 100:
        return seed.copy(), near
    median = np.median(ring)
    scale = 1.4826 * np.median(np.abs(ring - median))
    eligible = near & np.isfinite(flair) & (flair > median + 2.5 * scale)
    return ndimage.binary_propagation(seed, structure=np.ones((3, 3, 3)), mask=seed | eligible), near


def paired(baseline, revised, draws=2000):
    """Same participants in both arms. Retain scanner sizes in each bootstrap."""
    if not baseline.index.equals(revised.index) or not baseline["scanner"].equals(revised["scanner"]):
        raise ValueError("Unpaired observations")
    rng = np.random.default_rng(SEED)
    groups = baseline.groupby("scanner").indices.values()
    indices = np.column_stack([rng.choice(g, (draws, len(g))) for g in groups])

    def stats(frame):
        dice = frame["dice"].fillna(0).to_numpy()
        volumes = frame[["vol_ref_mm3", "vol_pred_mm3"]].to_numpy(float)
        def icc(rows):
            z = volumes[rows]
            keep = np.isfinite(z).all(1)
            return icc21(z[keep]) if keep.sum() >= 3 else np.nan
        return (np.array([np.median(dice), icc(slice(None))]),
                np.column_stack([np.median(dice[indices], axis=1), [icc(i) for i in indices]]))

    a, ab = stats(baseline)
    b, bb = stats(revised)
    return {key: {"difference": float((b - a)[i]), "ci95": np.nanpercentile((bb - ab)[:, i], [2.5, 97.5]).tolist()}
            for i, key in enumerate(("median_dice", "icc21"))}


def analyse(data, work):
    table = work / "wmh_g1_metrics.csv"
    saved = pd.read_csv(table).set_index("subject", verify_integrity=True)
    if len(saved) != 110 or saved.error.fillna("").ne("").any():
        raise ValueError("Expected the complete historical G1 run")
    original, candidate = [], []
    missed = reachable = recovered = extra = 0.0
    failures = 0
    digest = hashlib.sha256()
    for subject, scanner, folder in challenge_subjects(data):
        sid = re.sub(r"[^A-Za-z0-9_]", "", subject.replace("/", "_"))
        paths = [folder / "orig" / "FLAIR.nii.gz", work / "pred" / (sid + ".nii.gz"), folder / "wmh.nii.gz"]
        for p in paths:
            digest.update(hashlib.sha256(p.read_bytes()).digest())
        img, mask, ref = map(nib.load, paths)
        for other in (mask, ref):
            if img.shape != other.shape or not np.allclose(img.affine, other.affine, atol=1e-3):
                raise ValueError("Native grid mismatch")
        spacing = img.header.get_zooms()[:3]
        vox = float(np.prod(ref.header.get_zooms()[:3]))
        seed = np.asanyarray(mask.dataobj)
        if not np.isin(seed, [0, 1]).all():
            raise ValueError("Stored prediction must be binary")
        seed = seed.astype(bool)
        common = dict(subject=subject, scanner=scanner)
        try:
            pred, envelope = grow(np.asanyarray(img.dataobj), seed, spacing)
        except (ValueError, RuntimeError, FloatingPointError, MemoryError) as err:
            pred = None
            error = type(err).__name__
            failures += 1
        labels = np.asanyarray(ref.dataobj)
        old = score.mask_metrics(labels, seed, vox)
        if saved.loc[subject, "scanner"] != scanner or any(not np.isclose(saved.loc[subject, k], v) for k, v in old.items()):
            raise ValueError("Original mask and recorded metrics disagree")
        original.append(dict(**common, **old, error=""))
        missed += vox * ((labels == 1) & ~seed).sum()
        if pred is None:
            candidate.append(dict(**common, error=error, vol_ref_mm3=old["vol_ref_mm3"]))
            continue
        candidate.append(dict(**common, **score.mask_metrics(labels, pred, vox), error=""))
        reachable += vox * ((labels == 1) & ~seed & envelope).sum()
        recovered += vox * ((labels == 1) & ~seed & pred).sum()
        extra += vox * ((labels == 0) & ~seed & pred).sum()
    a, b = [pd.DataFrame(rows).set_index("subject", verify_integrity=True) for rows in (original, candidate)]
    diff = paired(a, b)
    new = score.g1(b)
    return {"design": "exploratory reuse of MICCAI 2017 test cases", "files_sha256_chain": digest.hexdigest(),
            "historical_metrics_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
            "old": score.g1(a), "candidate": new, "paired": diff, "growth_errors": failures,
            "pooled_missed_volume_reachable_fraction": float(reachable / missed) if missed else None,
            "pooled_missed_volume_recovered_fraction": float(recovered / missed) if missed else None,
            "precision_of_added_volume": float(recovered / (recovered + extra)) if recovered + extra else None,
            "advance": bool(new["pass"] and all(d["ci95"][0] > 0 for d in diff.values()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="G1 work directory with pred/ and wmh_g1_metrics.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists")
    result = analyse(args.data, args.work)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
