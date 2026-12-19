"""Apply the exploratory WMH boundary rule to a single raw FLAIR scan. Writes new files only.

Use a native G1-style seed mask or a FastSurfer subject folder for fresh TrUE-Net inference.
No manual reference image is used. Do not use a resampled T1-space QC mask.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from imaging_wmh_boundary import grow
from run_flair_wmh_g1 import to_label_grid


def native_seed(raw, seed):
    binary = to_label_grid(seed, raw)
    if not np.isin(binary, (0, 1)).all():
        raise ValueError("Expected a binary mask on the FLAIR grid")
    return binary.astype(bool)


def infer(path, raw, fastsurfer):
    from pie.imaging import flair
    if flair.TRUENET_MODEL != "mwsc" or flair.WMH_PROB != 0.5:
        raise ValueError("Expected mwsc at 0.5")
    t1 = nib.load(fastsurfer / "mri" / "orig.mgz")
    with TemporaryDirectory() as temp:
        work = Path(temp) / "truenet"
        prob = flair.run_truenet(path, t1, work, prep="fastsurfer", fastsurfer_dir=fastsurfer)
        check = to_label_grid(nib.load(work / "FLAIR.nii.gz"), raw)
        pixels = np.asarray(raw.dataobj, float)
        if not np.allclose(check, pixels, rtol=1e-4, atol=1e-4 * max(1, np.abs(pixels).max())):
            raise ValueError("Prepared FLAIR differs from the input")
        values = to_label_grid(prob, raw)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite probability")
        return values >= 0.5


def apply(path, out, seed=None, fastsurfer=None):
    if (seed is None) == (fastsurfer is None):
        raise ValueError("Specify exactly one seed source")
    if out.exists():
        raise FileExistsError(out)
    raw = nib.load(path)
    if raw.ndim != 3 or raw.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Expected 3D NIfTI with spatial units explicitly in mm")
    spacing = raw.header.get_zooms()[:3]
    basis = raw.affine[:3, :3] / np.asarray(spacing)
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-4):
        raise ValueError("Expected orthogonal FLAIR axes consistent with the voxel spacing")
    base = native_seed(raw, nib.load(seed)) if seed else infer(path, raw, fastsurfer)
    mask, _ = grow(np.asanyarray(raw.dataobj), base, spacing)
    vox = float(np.prod(spacing))
    summary = {"method": "exploratory_boundary_20261217", "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "seed_source": "binary_input" if seed else "truenet_mwsc_fastsurfer_0.5",
               "seed_sha256_uint8": hashlib.sha256(base.astype(np.uint8).tobytes()).hexdigest(),
               "seed_ml": float(base.sum() * vox / 1000), "candidate_ml": float(mask.sum() * vox / 1000)}
    out.mkdir(parents=True, exist_ok=False)
    for name, values in (("seed", base), ("candidate", mask)):
        img = nib.Nifti1Image(values.astype(np.uint8), raw.affine)
        img.header.set_xyzt_units("mm")
        nib.save(img, out / (name + ".nii.gz"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flair", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=Path)
    source.add_argument("--fastsurfer", type=Path)
    args = p.parse_args()
    apply(args.flair, args.out, args.seed, args.fastsurfer)
