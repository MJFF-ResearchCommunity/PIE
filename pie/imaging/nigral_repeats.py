"""Prospective evaluation of fixed nigral samples on previously unseen scans."""
from collections import Counter

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from .diffusion_repeats import signal_reader
from .dwi import _b0_brain
from .dwi_support import coverage, dual_support, extract_brain, map_brain
from .nigral_agreement import _median
from .nigral_alignment import rigid_alignment
from .nigral_sampling import b0_to_source, project_posterior
from .water_diagnostics import reference_level, regional_fit, signal_profile
from .water_pairs import SEED, compare_measurements


def assess_support(labels, masks, profile):
    """Apply both eligibility decisions to exactly the same physical sample.

    Rejected original locations must stay in the denominator. Keep each side
    visible even when only whole-region coverage enters the decision.
    """
    required = ("original", "baseline", "structural")
    if set(masks) != set(required):
        raise ValueError("Require the original, baseline and structural masks")
    fractions = coverage(labels, masks)
    if profile["total"] != np.count_nonzero(labels):
        raise ValueError("Signal and anatomical denominators differ")
    original, baseline, structural = (fractions[k][0] for k in required)
    accepted = dual_support(baseline, structural, profile)
    reasons = [k for k, v in (("baseline", baseline), ("structural", structural)) if v < .95]
    if profile["unusable"]:
        reasons.append("missing_signal")
    return dict(coverage=fractions, original=original >= .95, dual=accepted, reasons=reasons)


def prepare_sample(image, schedule, indices, vectors, *, patch, reference, reference_to_t1,
                   anatomy, structural_mask, fsl_dir, scratch=None):
    """Return fixed posterior measurements and separate anatomical evidence.

    The image must be motion-corrected. Provide column indices into the
    original acquisition schedule and the corresponding rotated gradients.
    The brain masks never determine which proposed voxels are fitted.
    """
    from .diffusion_repeats import check_gradients

    b, idx = np.asarray(schedule, float), np.asarray(indices)
    if (b.ndim != 1 or not np.isfinite(b).all() or (b < 0).any() or idx.ndim != 1
            or idx.dtype.kind not in "iu" or (idx < 0).any() or (idx >= len(b)).any()
            or np.any(idx[1:] <= idx[:-1])
            or not np.array_equal(idx[b[idx] == 0], np.flatnonzero(b == 0))):
        raise ValueError("Expected ordered frame indices preserving every b0")
    selected, v = check_gradients(image.shape, b[idx], vectors)
    if image.header.get_xyzt_units()[0] != "mm" or anatomy.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Require physical MRI grids in mm")
    read = signal_reader(image)
    refs = read((Ellipsis, selected == 0))
    average = refs.mean(axis=3, dtype=np.float32)
    fixed = nib.Nifti1Image(average, image.affine)
    _, mapping = rigid_alignment(fixed, anatomy)
    labels, _ = project_posterior(patch, reference.affine, fixed.shape, fixed.affine,
                                  b0_to_source(reference_to_t1, mapping))
    roi = labels > 0
    original = _b0_brain(average)
    structural = map_brain(structural_mask, anatomy, fixed, mapping)
    baseline = extract_brain(fixed, fsl_dir, scratch=scratch)
    return dict(y=read(roi), refs=refs[binary_erosion(original, iterations=2)],
                labels=labels, idx=idx, schedule=b, vectors=v, mapping=mapping,
                affine=image.affine, original=original, baseline=baseline, structural=structural)


def score_sample(sample, *, low=500, high=1500, hold=1000):
    """Determine eligibility before fitting. Never use the held-out signal to qualify."""
    y, refs, labels = (sample[k] for k in ("y", "refs", "labels"))
    schedule, idx = sample["schedule"], sample["idx"]
    selected = schedule[idx]
    if hold in (low, high) or set(selected) != {0, low, hold, high}:
        raise ValueError("Expected two fitted shells and one distinct test shell")
    signal = signal_profile(y, selected, reference_level(refs), low=low, high=high)
    evidence = {k: sample[k] for k in ("original", "baseline", "structural")}
    record = assess_support(labels, evidence, signal)
    sides = labels[labels > 0] % 10
    region, fit, _ = regional_fit(y, schedule, idx, sample["vectors"], sides, refs, hold=hold)
    return dict(record, signal=signal, mean=region["mean"], valid=region["valid"],
                total=region["total"], heldout=fit["withheld"], issue="" if region["mean"] is not None else "fit")


def paired_support(rows, *, required_gains):
    """Compare visits in adjacent pairs, including all missing acquisitions.

    Rows must be in the locked order. A technical failure is represented
    by a row with both decisions false and an explicit issue.
    """
    if (len(rows) < 4 or len(rows) % 2 or type(required_gains) is not int
            or not 0 <= required_gains <= len(rows)):
        raise ValueError("Expected complete schedule and a feasible count target")
    if any(type(r[k]) is not bool for r in rows for k in ("original", "dual")):
        raise ValueError("Missing placement decision")
    output = dict(visits=len(rows), people=len(rows)//2,
                  issues=dict(Counter(r["issue"] for r in rows if r["issue"])),
                  dual_reasons=dict(Counter(k for r in rows for k in r["reasons"])))

    def eligible(key, outcome):
        return np.asarray([r[outcome] if r[key] else None for r in rows], float).reshape(-1, 2)

    for name in ("original", "dual"):
        measurements = eligible(name, "mean")
        change = compare_measurements(measurements, eligible("original", "mean"))
        scores = eligible(name, "heldout")
        scores[~np.isfinite(measurements)] = np.nan
        output[name] = dict(covered=sum(r[name] for r in rows),
                            measured=int(np.isfinite(measurements).sum()),
                            repeat=change, prediction=_median(scores.mean(1), SEED))
    gained = sum(r["dual"] and not r["original"] for r in rows)
    lost = sum(r["original"] and not r["dual"] for r in rows)
    score = output["dual"]["repeat"]
    ci = score["change_pp"]["ci"]
    output.update(gained=gained, lost=lost, coverage_target=bool(
        gained >= required_gains and lost == 0 and output["dual"]["covered"] == len(rows)),
        improved=bool(score["passed"] and ci and ci[1] < 0))
    return output
