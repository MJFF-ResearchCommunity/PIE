"""Explain missing anatomical support while holding T1 locations and tensor fits fixed."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.diffusion_repeats import signal_reader
from pie.imaging.dwi_support import contrast_support, coverage
from pie.imaging.nigral_agreement import _median
from pie.imaging.water_diagnostics import reference_level, regional_fit, signal_profile
from pie.imaging.water_pairs import compare_measurements, SEED
from prepare_nigral_support import checked, ORIGINAL, PLACEMENT
from prepare_paired_dwi import signature
from validate_water_tensor import locked


def visit(image, source, labels, reference, old, fsl, scratch):
    b, grid = source["b"], source["affine"]
    if (not np.array_equal(image.affine, grid) or image.shape != (*labels.shape, len(b))):
        raise ValueError("A native scan changed")
    low = np.zeros(labels.shape, np.float32)
    for idx in np.flatnonzero(b == 500):
        low += np.asarray(image.dataobj[..., idx], np.float32)
    low /= int((b == 500).sum())
    base = nib.Nifti1Image(source["mean"], grid)
    masks, level = contrast_support(base, nib.Nifti1Image(low, grid), fsl, scratch=scratch, trace=True)
    masks["t1"] = reference
    trace = coverage(labels, masks)
    accept = {k: value[0] >= .95 for k, value in trace.items()}
    accept["confirmed"] = accept["vote"] and accept["t1"]
    if old["accepted"] != accept["original"] or old["inside"] != trace["original"][0]:
        raise ValueError("Original coverage changed")
    use = labels > 0
    scale = reference_level(source["refs"])
    y = signal_reader(image)(use)
    sides = labels[use] % 10
    fit, qc, _ = regional_fit(y, source["schedule"], np.flatnonzero(source["schedule"] != 250),
                              source["v"], sides, source["refs"], hold=1000)
    if accept["original"] and (fit["mean"] is None or abs(old["mean"]-fit["mean"]) > 1.e-10):
        raise ValueError("Frozen original estimate did not reproduce")
    signal = {}
    for key, values in (("proposed", y), ("atlas", source["atlas_y"]),
                        ("excluded", y[~masks["original"][use]])):
        if len(values):
            signal[key] = signal_profile(values, b, scale, low=500, high=1500)
    missing = use & ~masks["original"]
    excluded = {k: int((z & missing).sum()) for k, z in masks.items()}
    return dict(accept=accept, coverage=trace, sides=fit["total"], valid=fit["valid"], mean=fit["mean"],
                heldout=qc["withheld"], threshold=float(level/scale), signal=signal,
                excluded=excluded, missing=int(missing.sum()))


def report(rows):
    if len(rows) != 14:
        raise ValueError("Expected all scheduled visits")
    available = [r for r in rows if r]
    success, failed = [[r for r in available if r["accept"]["original"] is v] for v in (True, False)]
    if (len(success), len(failed)) != (5, 7):
        raise ValueError("Original failures changed")

    def means(arm):
        return np.array([r["mean"] if r and r["accept"][arm] else None for r in rows], float).reshape(-1, 2)

    def summary(group):
        med = lambda seq: float(np.median(seq))
        result = dict(scans=len(group), people=len({i//2 for i, r in enumerate(rows)
                                                    if any(r is entry for entry in group)}),
                      coverage={key: [med([r["coverage"][key][j] for r in group]) for j in range(3)]
                                for key in available[0]["coverage"]},
                      heldout=med([r["heldout"] for r in group if r["heldout"] is not None]),
                      threshold=med([r["threshold"] for r in group]), missing=sum(r["missing"] for r in group),
                      total=sum(sum(r["sides"]) for r in group), valid=sum(sum(r["valid"]) for r in group),
                      excluded={k: sum(r["excluded"][k] for r in group) for k in available[0]["coverage"]})
        result["signal"] = {}
        for name in ("proposed", "atlas", "excluded"):
            signals = [r["signal"][name] for r in group if name in r["signal"]]
            if signals:
                result["signal"][name] = {k: med([s[k] for s in signals]) if k not in ("total", "unusable")
                                          else sum(s[k] for s in signals) for k in signals[0]}
        return result

    output = dict(originally_failed=summary(failed), originally_accepted=summary(success), branches={})
    for key in available[0]["accept"]:
        gained = sum(r["accept"][key] for r in failed)
        lost = sum(not r["accept"][key] for r in success)
        rec = dict(accepted=len(success)+gained-lost, gained=gained, lost=lost)
        if key in ("original", "vote", "confirmed"):
            scores = [r["heldout"] if r and r["accept"][key] else None for r in rows]
            scores = np.array(scores, float).reshape(-1, 2)
            rec.update(repeat=compare_measurements(means(key), means("original")),
                       heldout_both=_median(scores.mean(1), SEED))
        output["branches"][key] = rec
    delta = np.array([r["coverage"]["vote"][0]-r["coverage"]["original"][0]
                      if r else None for r in rows], float).reshape(-1, 2).mean(1)
    output["paired_coverage_change_pp"] = _median(100*delta, SEED)
    r = output["branches"]["confirmed"]
    output["feasible"] = r["gained"] >= 4 and r["lost"] == 0
    return output


def run(out, previous, baseline, fsl):
    paths = json.loads((out / "support.json").read_bytes())
    prior = checked(previous / "placement_records.json", PLACEMENT)
    archives = checked(previous / "prepared_baseline.json", ORIGINAL)
    locks = locked(baseline / "rigid.json")
    rows = []
    for i, digest in enumerate(paths):
        if digest is None:
            rows.append(None)
            continue
        folder = baseline / "rigid" / str(i)
        image = folder / "processed.nii"
        meta = checked(folder / "record.json", locks[i])
        origin = previous / "baseline" / f"{i}.npz"
        coords = out / "support" / f"{i}.npz"
        if (signature(image) != meta["image"] or signature(origin) != archives[i]["digest"]
                or signature(coords) != digest):
            raise ValueError("Unrecognized input")
        with np.load(origin, allow_pickle=False) as a, np.load(coords, allow_pickle=False) as c:
            row = visit(nib.load(image), a, c["labels"], c["reference"], prior[i]["original"], fsl, out)
        seal(out / "support" / f"{i}.json", row)
        rows.append(row)
    seal(out / "support_records.json", rows)
    seal(out / "placement.json", report(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "baseline", "fsl"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
