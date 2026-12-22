"""Prespecified exploratory checks of initialization and independent measurement count."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import templates
from pie.imaging.diffusion_repeats import posterior_samples
from pie.imaging.robust_water import fit_profile_water, fit_robust_water, fit_single_reference_water
from pie.imaging.water_shells import arm_report, region_result
from prepare_native_water import acquisition, signature, visits


def budgets(b, v):
    if not np.array_equal(b, np.r_[0, np.repeat([500., 1500.], 15)]) or v.shape != (3, 31):
        raise ValueError("Expected the measured 31-volume gradient schedule")
    i = np.arange(4096)
    z = (i + .5) / len(i)
    phi = i * np.pi * (3 - np.sqrt(5))
    rad = np.sqrt(1. - z*z)
    candidates = np.stack([rad*np.cos(phi), rad*np.sin(phi), z])
    angles = v[:, 1:].copy()
    for _ in range(17):
        nearest = np.abs(angles.T @ candidates).max(0)
        angles = np.column_stack((angles, candidates[:, np.argmin(nearest)]))
    reference = np.zeros((3, 5))
    extra = angles[:, -17:]
    full = np.column_stack((v, reference, extra, extra))
    weights = np.r_[b, np.zeros(5), np.repeat([500., 1500.], 17)]
    return weights, full, dict(acquired=np.arange(31), more_b0=np.arange(36),
                               more_angles=np.r_[0:31, 36:70], both=np.arange(70),
                               profile=np.arange(31))


def estimate(key, y, b, v):
    if key == "profile":
        return fit_profile_water(y, b, v)
    if (b == 0).sum() == 1:
        return fit_single_reference_water(y, b, v, sigma=0.)
    return fit_robust_water(y, b, v, loss="linear")


def simulate(b, v, *, draws=100, seed=20261223):
    bb, vv, indices = budgets(b, v)
    rng = np.random.default_rng(seed)
    results = []
    for snr in (15, 40):
        for tissue in ((.8, .8, .8), (1.4, .6, .4)):
            for fraction in (.1, .3, .5):
                curve = (1 - fraction) * np.exp(-.001 * bb * (np.array(tissue) @ (vv*vv)))
                curve += fraction * np.exp(-.003 * bb)
                error = rng.normal(size=(2, draws, len(bb))) / snr
                signals = np.vstack((curve, np.hypot(curve + error[0], error[1])))
                errors = {}
                for key, keep in indices.items():
                    fit = estimate(key, signals[:, keep], bb[keep], vv[:, keep])
                    if not fit["physical"][0] or abs(fit["f"][0] - fraction) > .0001:
                        raise ValueError("Noiseless recovery failed")
                    errors[key] = 100 * (fit["f"][1:] - fraction)
                common = np.isfinite(np.stack(list(errors.values()))).all(0)
                stats = {}
                for key, err in errors.items():
                    stats[key] = dict(physical=int(np.isfinite(err).sum()),
                                      absolute=float(np.nansum(np.abs(err))),
                                      signed=float(np.nansum(err)), change=float(np.sum(
                                          np.abs(err[common]) - np.abs(errors["acquired"][common]))))
                results.append(dict(snr=snr, tissue=tissue, fraction=fraction, draws=draws,
                                    common=int(common.sum()), arms=stats))
    return results


def compare(task):
    root, refs, stage, i, path, prior = task
    image, _, b, v, *_ = acquisition(path)
    if stage == "joint":
        folder = root / "correction" / str(i)
        if signature(folder / "joint.json") != prior["joint_hash"]:
            raise ValueError("Joint reference changed")
        record = json.loads((folder / "joint.json").read_bytes())
        for key in ("eddy.nii.gz", "eddy.eddy_rotated_bvecs"):
            if signature(folder / key) != record["outputs"][key]:
                raise ValueError("Changed correction")
        image = nib.load(folder / "eddy.nii.gz")
        v = np.loadtxt(folder / "eddy.eddy_rotated_bvecs")
    qc, samples = posterior_samples(image, b, v, template=nib.load(refs / "T2w.nii.gz"),
                                    template_mask=nib.load(refs / "desc-brain_mask.nii.gz"))
    if qc["dice"] != prior["dice"] or (samples is None) != (prior["arms"][stage] is None):
        raise ValueError("Placement differs")
    if samples is None:
        return dict(fixed=None, profile=None), [], 0
    x, bb, vv, sides, _ = samples
    fixed = fit_single_reference_water(x, bb, vv, sigma=0.)
    if region_result(fixed, sides) != prior["arms"][stage]:
        raise ValueError("Unreproduced fixed-start control")
    profile = fit_profile_water(x, bb, vv)
    common = fixed["physical"] & profile["physical"]
    delta = 100 * np.abs(profile["f"][common] - fixed["f"][common])
    count = int((fixed["physical"] != profile["physical"]).sum())
    return dict(fixed=prior["arms"][stage], profile=region_result(profile, sides)), delta.tolist(), count


def run(root, refs, stage, jobs):
    paths = visits(root)
    if stage == "simulate":
        _, _, b, v, *_ = acquisition(paths[0])
        seal(root / "budgets.json", simulate(b, v))
        return
    templates(refs)
    data = json.loads((root / f"{stage}_visits.json").read_bytes())
    if len(data) != len(paths):
        raise ValueError("Missing visits")
    tasks = [(root, refs, stage, i, path, data[i]) for i, path in enumerate(paths)]
    rows, diffs, changes = [], [], 0
    with ProcessPoolExecutor(jobs) as pool:
        for row, delta, n in pool.map(compare, tasks):
            rows.append(row)
            diffs.extend(delta)
            changes += n
            print(stage, len(rows), flush=True)
    summary = arm_report(rows, ("fixed", "profile"), [("profile", "fixed")])
    summary.update(changed=changes, common=len(diffs), median_shift=float(np.median(diffs)) if diffs else None)
    seal(root / f"start_{stage}_visits.json", rows)
    seal(root / f"start_{stage}.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("stage", choices=("raw", "joint", "simulate"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.refs, args.stage, args.jobs)
