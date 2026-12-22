"""Validate occupancy on held-out manual anatomy and fitting on known signals."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from freewater_scanner_inputs import scanner_pairs
from measure_diffusion_repeats import gradients
from nigral_transfer_inputs import panel
from pie.imaging.freewater_scanners import baseline_cv
from pie.imaging.nigral_agreement import _median
from pie.imaging.nigral_sampling import sampling_control
from pie.imaging.repeat_diffusion import repeat_gradients
from pie.imaging.robust_water import fit_regularized_water, fit_robust_water
from validate_individual_nigra import cases, digest, read

SEED = 20261221
MASKS = "3c107834db88601f21fea534c1a93fcda8f7942fbeea9266f8b2d8aabfdececf"
REFERENCES = "1a21504a938161a4eaf07d00433e92754d2f185ef41a65556d0c37e97dba6ca7"


def geometry(source, validation):
    path, results = source / "student-predictions.npz", source / "reference-results.json"
    if digest(path) != MASKS or digest(results) != REFERENCES:
        raise ValueError("Unexpected anatomical study")
    previous = json.loads(results.read_bytes())["geometry"]["individual"]
    records = cases(validation, "val")
    with np.load(path, allow_pickle=False) as data:
        if len(records) != 100 or data["keys"].tolist() != [k for _, k in records]:
            raise ValueError("Unexpected manual reference set")
        masks = data["masks"]
    with ZipFile(records[0][0]) as archive:
        rows = [sampling_control(masks[j], read(archive, k, "QSM_mask"), compare_interior=True)
                for j, (_, k) in enumerate(records)]
    summary = {}
    for side in ("left", "right"):
        full, core, n, kept = (np.array([r[side][key] for r in rows], float)
                               for key in ("containment", "interior", "total", "retained"))
        if abs(np.median(full) - previous[side]["containment"]["median"]) > 1e-10:
            raise ValueError("Original manual containment did not reproduce")
        gain = _median(core - full, SEED)
        summary[side] = dict(full=_median(full, SEED), interior=_median(core, SEED), gain=gain,
                             retention=_median(kept / n, SEED), sufficient=int((kept >= 3).sum()),
                             minimum=int(kept.min()), passed=bool(np.all(kept >= 3)
                             and np.median(core) >= .75 and gain["ci"][0] > 0))
    summary["passed"] = all(item["passed"] for item in summary.values())
    return summary


def block(b, v, rng, snr):
    # Independent forward calculation, including the symmetric signal weighting.
    size = 1 if snr == 0 else 32
    signal, truth = [], []
    for eigen in ((.6, .8, 1.2), (.4, .5, 1.5)):
        tissue = np.exp(-b * (np.array(eigen) @ (v ** 2)) / 1000.)
        for f in (.10, .30, .50):
            s = 1000 * ((1 - f) * tissue + f * np.exp(-.003 * b))
            y = np.tile(s, (size, 1))
            if snr:
                real, imag = rng.normal(scale=1000 / snr, size=(2, *y.shape))
                y = np.hypot(y + real, imag)
            signal.extend(y)
            truth.extend([f] * size)
    y = np.stack(signal)
    cv = float(np.median(baseline_cv(y, b)))
    control = fit_robust_water(y, b, v, loss="linear")
    candidate = fit_regularized_water(y, b, v, baseline_cv=cv)
    return np.column_stack((control["f"], candidate["f"])) - np.array(truth)[:, None], cv


def error_summary(errors, snr):
    common = np.isfinite(errors).all(1)
    selected = errors[common]
    valid = np.isfinite(errors).sum(0)
    out = dict(total=len(errors), common=int(common.sum()), passed=False)
    for j, name in enumerate(("linear", "penalized")):
        e = selected[:, j]
        out[name] = dict(valid=int(valid[j]), bias=float(e.mean()) if len(e) else None,
                         mae=float(np.abs(e).mean()) if len(e) else None,
                         maximum=float(np.abs(e).max()) if len(e) else None)
    if snr == 0:
        out["passed"] = bool(common.all() and np.abs(errors).max() <= .001)
    elif common.mean() >= .9 and np.min(valid) >= .9 * len(errors):
        tolerance = {40: .005, 15: .010}[snr]
        out["passed"] = out["penalized"]["mae"] <= out["linear"]["mae"] + tolerance
    return out


def simulation(root, source, earlier):
    rng = np.random.default_rng(SEED)
    tables = {}
    for scans in (panel(source, earlier), scanner_pairs(root)):
        for _, _, ap, _, _ in sorted(scans, key=lambda r: r[2].parts[-4:]):
            tables.setdefault(ap.parts[-3], ap)
    if len(tables) != 4:
        raise ValueError("Missing scanner protocol")
    errors = {0: [], 40: [], 15: []}
    results = {}
    for scanner, path in tables.items():
        b, v = gradients(path.with_suffix(""))
        if not np.array_equal(np.unique(b), [0., 1000., 2000.]):
            raise ValueError("Expected two shells and true b0")
        b, v, _ = repeat_gradients(nib.load(path.with_suffix(".nii.gz")).shape, b, v, nominal=True)
        v[:, b > 0] /= np.linalg.norm(v[:, b > 0], axis=0)
        results[scanner] = {}
        for snr, values in errors.items():
            diff, cv = block(b, v, rng, snr)
            values.append(diff)
            results[scanner][str(snr)] = dict(error_summary(diff, snr), cv=cv)
    pooled = {str(k): error_summary(np.vstack(v), k) for k, v in errors.items()}
    return dict(protocols=results, pooled=pooled, passed=all(s["passed"] for s in pooled.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "earlier", "validation"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    seal(args.root / "manual.json", geometry(args.source, args.validation))
    seal(args.root / "simulation.json", simulation(args.root, args.source, args.earlier))
