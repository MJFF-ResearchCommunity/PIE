"""Compare independent native denoising and overlap-scale sensitivities on fixed visits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import templates
from pie.imaging.diffusion_repeats import posterior_samples
from pie.imaging.robust_water import fit_single_reference_water
from pie.imaging.water_noise import overlapping_estimates, patch_noise
from pie.imaging.water_shells import arm_report, region_result
from prepare_native_water import acquisition, signature, visits


def _diagnostic(data, region):
    ranks = []
    for c in np.argwhere(region):
        box = tuple(slice(i-2, i+3) for i in c)
        try:
            _, rank = patch_noise(data[box].reshape(-1, data.shape[-1]))
        except ValueError:
            continue
        ranks.append(rank)
    return dict(patches=int(region.sum()), identified=len(ranks),
                median_rank=float(np.median(ranks)) if ranks else None)


def measure(task):
    root, refs, path, index, original, joint, sd = task
    image, _, b, v, *_ = acquisition(path)
    if joint is not None:
        folder = root / "correction" / str(index)
        if signature(folder / "joint.json") != joint["joint_hash"]:
            raise ValueError("Joint reference changed")
        record = json.loads((folder / "joint.json").read_bytes())
        for key in ("eddy.nii.gz", "eddy.eddy_rotated_bvecs"):
            if signature(folder / key) != record["outputs"][key]:
                raise ValueError("Changed joint output")
        image = nib.load(folder / "eddy.nii.gz")
        v = np.loadtxt(folder / "eddy.eddy_rotated_bvecs")
    qc, sample = posterior_samples(image, b, v, template=nib.load(refs / "T2w.nii.gz"),
                                   template_mask=nib.load(refs / "desc-brain_mask.nii.gz"))
    prior = original if joint is None else joint
    if qc["dice"] != prior["dice"]:
        raise ValueError("Prior placement was not reproduced")
    if sample is None:
        return {"combined": None} if joint else dict.fromkeys(("raw_noise", "denoised", "pooled", "smooth"))
    x, bb, vv, sides, region = sample

    def fit(signal, sigma):
        if signal is None or sigma is None:
            return None
        return region_result(fit_single_reference_water(signal, bb, vv, sigma=sigma), sides)

    if joint is not None:
        if fit(x, 0.) != joint["arms"]["joint"]:
            raise ValueError("Joint control was not reproduced")
        return {"combined": fit(x, sd)}
    strict = original.get("sigma")
    raw = fit(x, strict)
    if raw != original["arms"]["raw_noise"] or fit(x, 0.) != original["arms"]["raw"]:
        raise ValueError("Raw controls were not reproduced")
    data = np.asarray(image.dataobj)
    diagnostics = _diagnostic(data, region)
    try:
        denoised, sigmas = overlapping_estimates(data, region, native=True)
        scale = float(np.median(sigmas))
    except ValueError:
        denoised, scale = None, None
    return dict(raw_noise=raw, denoised=fit(denoised, strict), pooled=fit(x, scale),
                smooth=fit(denoised, scale), scale=scale, diagnostics=diagnostics,
                relative=scale / float(np.median(x[:, bb == 0])) if scale is not None else None)


def summarize(rows, extra):
    arms = ("raw_noise", "denoised", "pooled", "smooth")
    selected = [{a: r[a] for a in arms} for r in rows]
    contrasts = [("denoised", "raw_noise"), ("smooth", "pooled")]
    if extra is not None:
        for r, add in zip(selected, extra, strict=True):
            r.update(add)
        arms += ("combined",)
        contrasts.append(("combined", "pooled"))
    out = arm_report(selected, arms, contrasts)
    stats = [r["diagnostics"] for r in rows if "diagnostics" in r]
    lost = [d["patches"] - d["identified"] for d in stats]
    sd = [r["relative"] for r in rows if r.get("relative") is not None]
    ranks = [d["median_rank"] for d in stats if d["median_rank"] is not None]
    out.update(total_patches=sum(d["patches"] for d in stats), failed_patches=sum(lost),
               affected=sum(n > 0 for n in lost), max_failed=max(lost, default=None),
               median_rank=float(np.median(ranks)) if ranks else None,
               median_relative_sd=float(np.median(sd)) if sd else None)
    return out


def run(root, refs, stage, jobs):
    templates(refs)
    paths = visits(root)
    original = json.loads((root / "raw_visits.json").read_bytes())
    early, late = [{} for _ in paths], [None]*len(paths)
    if stage == "joint":
        early = json.loads((root / "overlap_raw_visits.json").read_bytes())
        late = json.loads((root / "joint_visits.json").read_bytes())
    tasks = [(root, refs, p, i, original[i], late[i], early[i].get("scale")) for i, p in enumerate(paths)]
    results = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(measure, tasks):
            results.append(row)
            print(stage, len(results), flush=True)
    seal(root / f"overlap_{stage}_visits.json", results)
    if stage == "raw":
        seal(root / "overlap_raw.json", summarize(results, None))
    else:
        seal(root / "overlap.json", summarize(early, results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("stage", choices=("raw", "joint"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.refs, args.stage, args.jobs)
