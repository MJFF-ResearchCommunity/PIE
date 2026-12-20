"""Acquire native posterior measurements for the locked paired mechanism study."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from external_imaging_inputs import inputs, multipart_fingerprint, fingerprint
from measure_diffusion_repeats import (antwerp, gradients, templates, uncompressed,
                                       valladolid, verify)
from pie.imaging.diffusion_panel import combined_design, local_signal, shell_tensor
from pie.imaging.diffusion_repeats import (
    bilateral_summary, freewater_summary, posterior_samples, signal_reader,
)


def corrected(root):
    selected = inputs(root, "ds008695", derivatives=True)
    for name, (size, digest) in inputs(root, "ds008695", references=True).items():
        if (root / name).stat().st_size != size or fingerprint(root / name) != digest:
            raise ValueError("Reference input mismatch")
    data = {}
    for name, (size, checksum) in selected.items():
        p = root / name
        if name.endswith("_dwi.nii.gz"):
            # Check these in each worker, immediately before decompression.
            continue
        if p.stat().st_size != size:
            raise ValueError("Truncated derivative")
        if fingerprint(p) != checksum:
            raise ValueError("Derivative checksum mismatch")
        if name.endswith("_dwi.bval"):
            sub = p.parents[1].name
            visit = p.name.removeprefix(sub + "_desc-").removesuffix("_dwi.bval")
            data[sub, visit] = p.with_suffix("")
    original = valladolid(root)
    if set(data) != {(s, k) for s, _ in original for k in ("test", "retest")}:
        raise ValueError("Unexpected derivative roster")
    tasks = {}
    for (sub, visit), p in data.items():
        blocks = [original[sub, "ses-0" + str(i)] for i in ((1, 2) if visit == "test" else (3, 4))]
        ordered = [gradients(src)[0] for src in blocks]
        b, v = gradients(p)
        if (list(map(len, ordered)) != [298, 261] or not np.array_equal(b, np.concatenate(ordered))
                or not np.array_equal(json.loads(p.with_suffix(".json").read_text())["DiffusionBValue"], b)
                or v.shape != (3, 559)):
            raise ValueError("Mismatched blocks, sidecar or geometry")
        if str(p.with_suffix(".nii.gz").relative_to(root)) not in selected:
            raise ValueError("Unregistered series")
        tasks[sub, visit] = (p, ordered)
    return tasks


def fsl_comparator(root, p, image, region, sides):
    sub = p.parents[1].name
    prefix = root / "ds008695/derivatives/measures" / sub / (p.name.removesuffix("_dwi") + "_dti-fsl_")
    vectors = []
    for key in ("FA", "L1", "L2", "L3"):
        scalar = nib.load(str(prefix) + key + ".nii.gz")
        if scalar.shape != region.shape or not np.allclose(scalar.affine, image.affine, rtol=0, atol=.001):
            return {"issue": "grid"}
        vectors.append(np.asarray(scalar.dataobj)[region])
    fa, md = vectors[0], np.mean(vectors[1:], axis=0)
    keep = np.isfinite(vectors).all(axis=0) & (np.min(vectors[1:], axis=0) >= -1e-12) & (md > 0)
    return {"fa": bilateral_summary(fa, keep, sides, upper=1.)["mean"],
            "md": bilateral_summary(md, keep, sides)["mean"]}


def one_block(root, p, img, b, v, block=None, *, spatial=False, ordered=None, nearest=False, anatomy=None):
    qc, sample = posterior_samples(img, b, v, template=nib.load(root / "T2w.nii.gz"),
                                   template_mask=nib.load(root / "desc-brain_mask.nii.gz"), block=block,
                                   anatomy=anatomy)
    if sample is None:
        return {"original": qc, "issue": "placement"}
    y, bb, vv, sides, region = sample
    if nearest:
        return {"dti": shell_tensor(y, bb, vv, sides),
                "nearest": shell_tensor(y, bb, vv, sides, selection="nearest")}
    output = {"dti": shell_tensor(y, bb, vv, sides),
              "original": freewater_summary(y, bb, vv, sides, qc=qc, diagnostics=True)}
    if ordered is not None:
        y, bb, vv = combined_design(signal_reader(img)(region), b, v, ordered)
        output["wide"] = freewater_summary(y, bb, vv, sides, diagnostics=True)
        output["fsl"] = fsl_comparator(root, p, img, region, sides)
    if spatial:
        xyz = nib.affines.apply_affine(img.affine, np.argwhere(region))
        smooth = local_signal(y, bb, xyz, sides)
        output["local"] = freewater_summary(smooth, bb, vv, sides, diagnostics=True)
    return output


def measure(task):
    root, entry, panel = task
    p, ordered = entry
    if panel == "corrected":
        src = p.with_suffix(".nii.gz")
        size, digest = inputs(root, "ds008695", derivatives=True)[str(src.relative_to(root))]
        # Confirmed independently with S3 partNumber=1 for all 22 objects.
        if (src.stat().st_size != size or multipart_fingerprint(src, 1073741568) != digest
                or nib.load(src).shape != (128, 128, 56, 559)):
            raise ValueError("Corrected acquisition mismatch")
    with uncompressed(root, p) as img:
        b, v = gradients(p)
        if panel != "corrected":
            return one_block(root, p, img, b, v, spatial=panel == "antwerp", nearest=panel == "nearest")
        split = len(ordered[0])
        prefix = p.name.removesuffix("_dwi")
        anatomy = tuple(nib.load(p.with_name(prefix + s)) for s in ("_dwi_b0_mean.nii.gz", "_brain_mask.nii.gz"))
        return {"lower": one_block(root, p, img, b, v, slice(0, split), anatomy=anatomy),
                "higher": one_block(root, p, img, b, v, slice(split, None), spatial=True,
                                    ordered=ordered, anatomy=anatomy)}


def run(root, panel, jobs, wait_seconds=0):
    templates(root)
    if panel == "corrected":
        roster = corrected(root)
    else:
        files = (valladolid if panel == "valladolid" else antwerp)(root)
        verify(files, "antwerp" if panel == "nearest" else panel)
        roster = {k: (p, None) for k, p in files.items()}
    print("Verified roster", len(roster), flush=True)
    output = {}
    remaining = dict(roster)
    deadline = time.monotonic() + wait_seconds
    with ProcessPoolExecutor(jobs) as pool:
        futures = {}
        while remaining:
            for key, entry in list(remaining.items()):
                if entry[0].with_suffix(".nii.gz").is_file():
                    futures[pool.submit(measure, (root, entry, panel))] = key
                    del remaining[key]
            for future in futures:
                if future.done():
                    future.result()
            if remaining:
                print("Ready", len(futures), "measured", sum(f.done() for f in futures), flush=True)
            if remaining:
                if time.monotonic() >= deadline:
                    raise FileNotFoundError("Incomplete image transfer")
                time.sleep(5)
        for i, future in enumerate(as_completed(futures)):
            person, visit = futures[future]
            row = future.result()
            output.setdefault(person, {})[visit] = row
            print(i + 1, "/", len(roster), flush=True)
    seal(root / (panel + "-panel.json"), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("panel", choices=["valladolid", "antwerp", "corrected", "nearest"])
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--wait-seconds", type=int, default=0, help="Allow ongoing, atomic image transfers")
    args = cli.parse_args()
    run(args.root, args.panel, args.jobs, args.wait_seconds)
