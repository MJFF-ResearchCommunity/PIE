"""Order comparisons and spatial noise reference checks in raw MASSIVE blocks."""
import argparse
from collections import Counter
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from human_acquisition_lock import save, study
from pie.imaging.coordinate_observations import rank_association
from pie.imaging.dwi_noise import noise_profiles
from pie.imaging.dwi_schedule import compare_schedules

SESSIONS = [f"S{i+1}" for i in range(8)] + [f"G{i+1}" for i in range(10)]
SETS = ("An", "Ap", "Pn", "Pp")


def read_table(z, block):
    return tuple(np.loadtxt(BytesIO(z.read(f"imposed/{block}.{ext}"))) for ext in ("bval", "bvec"))


def order_audit(tables):
    rows = []
    for a, b in combinations(SETS, 2):
        groups = [[tables[f"{s}-{key}"] for s in SESSIONS] for key in (a, b)]
        for session, first, second in zip(SESSIONS, *groups, strict=True):
            rows.append(dict(session=session, sets=[a, b], **compare_schedules(first, second)))
        pooled = [tuple(np.concatenate(items, axis=-1) for items in zip(*group, strict=True))
                  for group in groups]
        rows.append(dict(session="full", sets=[a, b], **compare_schedules(*pooled)))
    report = {}
    for name in ("blocks", "full"):
        sel = [r for r in rows if (r["session"] == "full") == (name == "full")]
        report[name] = dict(pairs=len(sel), status=dict(Counter(r["status"] for r in sel)),
                            ambiguous=sum(r["multiple_candidates"] is True for r in sel),
                            shifted_baselines=sum(not r["baselines_same"] for r in sel),
                            signs_reversed=sum(bool(r["reversed_at_index"]) for r in sel),
                            reordered_30=sum(r["status"] == "permuted" and r["diffusion_counts"][0] >= 30
                                             for r in sel))
    return rows, report


def compare_noise(reference, profiles):
    noise = np.asarray(reference)
    if noise.shape != (72, 27) or not np.isfinite(noise).all() or np.min(noise) <= 0:
        raise ValueError("Invalid reference")
    target = np.median(noise, axis=0)
    one, two = (np.median(noise[i::2], axis=0) for i in range(2))
    rho = rank_association(one, two)
    mad = float(np.median(2*np.abs(one-two)/(one+two)))
    valid = rho is not None and rho >= .8 and mad <= .1
    result = dict(reference=dict(maps=len(noise), patches=len(target), rho=rho,
                                 median_difference=mad, passed=valid))
    for method in ("spectral", "baseline"):
        complete = [p[method] for p in profiles if p[method] is not None]
        entry = dict(blocks=len(complete), passed=False)
        if complete:
            pred = np.median(complete, axis=0)
            if pred.shape != target.shape or not np.isfinite(pred).all():
                raise ValueError("Incomplete prediction")
            rho = rank_association(pred, target)
            err = pred/target-1.
            loss = float(np.median(np.abs(err)))
            entry.update(rho=rho, median_absolute_error=loss, median_error=float(np.median(err)),
                         passed=valid and len(complete) >= 60 and rho is not None and rho >= .7 and loss <= .2)
        result[method] = entry
    return result


def measure(z, block, table, shape, affine):
    img = nib.Nifti1Image.from_bytes(z.read(block+".nii"))
    b, _ = table
    if (img.shape != (*shape, len(b))
            or not np.allclose(img.affine, affine, atol=.01, rtol=0)):
        raise ValueError("Unmatched dimensions or affine")
    result = noise_profiles(img.dataobj, bvals=b)
    return {method: None if a is None else a.tolist() for method, a in result.items()}


def run(out, raw):
    hashes = study(out, raw, ("DTIraw.zip", "noise.zip", "bmatfiles-all.zip"))
    with ZipFile(raw/"bmatfiles-all.zip") as z:
        tables = {k: read_table(z, k) for s in SESSIONS for k in (s+"-"+i for i in SETS)}
    n = sum(len(b) for b, _ in tables.values())
    if n != 8000:
        raise ValueError("Incomplete schedule")
    rows, report = order_audit(tables)
    save(out, "order", hashes, rows, dict(volumes=n, **report))
    with ZipFile(raw/"noise.zip") as z:
        img = nib.Nifti1Image.from_bytes(z.read("noise-raw.nii"))
        shape, affine = img.shape[:3], img.affine.copy()
        ref = noise_profiles(img.dataobj, rf_off=True)["rayleigh"]
        del img
    profiles = []
    with ZipFile(raw/"DTIraw.zip") as z:
        if set(z.namelist()) != {k+".nii" for k in tables}:
            raise ValueError("Archive and gradient labels differ")
        for block, table in tables.items():
            try:
                row = measure(z, block, table, shape, affine)
            except ValueError as exc:
                row = dict(reason=str(exc), spectral=None, baseline=None)
            profiles.append(dict(block=block, **row))
            if len(profiles) % 8 == 0:
                print("Blocks processed", len(profiles), flush=True)
    report = compare_noise(ref, profiles)
    report["unavailable"] = dict(Counter(r["reason"] for r in profiles if "reason" in r))
    save(out, "noise", hashes, dict(reference=ref.tolist(), profiles=profiles), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    run(args.out, args.raw)
