"""Exploratory native-grid WMH recovery. The default FLAIR IDPs are unchanged.

Run python -m pie.imaging.wmh preflight for the x86-64 reference profile.
Prediction uses a binary seed or matching FastSurfer subject directory.
No manual reference enters either prediction.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy import ndimage


def grow_boundary(flair, seed, spacing):
    """Return the 17 Dec 2026 candidate and its 3 mm envelope as boolean arrays.

    Supply raw FLAIR intensities, a matching binary mask and voxel spacings
    in mm in array-axis order. No new lesion is seeded by this operation.
    """
    if not np.isin(seed, (0, 1)).all():
        raise ValueError("Expected a binary mask")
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


def native_grid(img, ref):
    """``img``'s array on ``ref``'s grid when the two grids differ only by axis permutations and flips (what
    fslreorient2std does): exact nearest-neighbour resampling. Raises otherwise."""
    from nibabel.orientations import apply_orientation, inv_ornt_aff, io_orientation, ornt_transform

    if img.ndim != 3 or ref.ndim != 3:
        raise ValueError("Expected two 3D images")
    t = ornt_transform(io_orientation(img.affine), io_orientation(ref.affine))
    arr = apply_orientation(np.asanyarray(img.dataobj), t)
    if arr.shape != ref.shape or not np.allclose(img.affine @ inv_ornt_aff(t, img.shape), ref.affine, rtol=0, atol=1e-3):
        raise ValueError("the grid is not an axis permutation of the label grid")
    return arr


def _native_seed(raw, seed):
    binary = native_grid(seed, raw)
    if not np.isin(binary, (0, 1)).all():
        raise ValueError("Expected a binary mask on the FLAIR grid")
    return binary.astype(bool)


def _infer(path, raw, fastsurfer):
    from pie.imaging import flair
    if flair.TRUENET_MODEL != "mwsc" or flair.WMH_PROB != 0.5:
        raise ValueError("Expected mwsc at 0.5")
    t1 = nib.load(fastsurfer / "mri" / "orig.mgz")
    with TemporaryDirectory() as temp:
        work = Path(temp) / "truenet"
        prob = flair.run_truenet(path, t1, work, prep="fastsurfer", fastsurfer_dir=fastsurfer)
        check = native_grid(nib.load(work / "FLAIR.nii.gz"), raw)
        pixels = np.asarray(raw.dataobj, float)
        if not np.allclose(check, pixels, rtol=1e-4, atol=1e-4 * max(1, np.abs(pixels).max())):
            raise ValueError("Prepared FLAIR differs from the input")
        values = native_grid(prob, raw)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite probability")
        return values >= 0.5


def predict(path, out, *, seed=None, fastsurfer_dir=None):
    """Write two native masks and a volume summary to a fresh output directory.

    Provide exactly one seed source. Never use a manual reference or a
    T1-space resampling as the seed. The output directory must not exist.
    """
    path, out = Path(path), Path(out)
    fastsurfer = Path(fastsurfer_dir) if fastsurfer_dir is not None else None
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
    base = _native_seed(raw, nib.load(seed)) if seed is not None else _infer(path, raw, fastsurfer)
    mask, _ = grow_boundary(np.asanyarray(raw.dataobj), base, spacing)
    vox = float(np.prod(spacing))
    summary = {"method": "exploratory_boundary_20261217", "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "seed_source": "binary_input" if seed is not None else "truenet_mwsc_fastsurfer_0.5",
               "seed_sha256_uint8": hashlib.sha256(base.astype(np.uint8).tobytes()).hexdigest(),
               "seed_ml": float(base.sum() * vox / 1000), "candidate_ml": float(mask.sum() * vox / 1000)}
    out.mkdir(parents=True, exist_ok=False)
    for name, values in (("seed", base), ("candidate", mask)):
        img = nib.Nifti1Image(values.astype(np.uint8), raw.affine)
        img.header.set_xyzt_units("mm")
        nib.save(img, out / (name + ".nii.gz"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("preflight", help="check the reference runtime without study images")
    segment = commands.add_parser("predict", help="exploratory native-grid masks")
    segment.add_argument("--flair", required=True, type=Path)
    segment.add_argument("--out", required=True, type=Path)
    inputs = segment.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--seed", type=Path)
    inputs.add_argument("--fastsurfer-dir", type=Path)
    args = p.parse_args(argv)
    if args.action == "preflight":
        from .wmh_runtime import preflight

        report = preflight()
        print(json.dumps(report, indent=2))
        return 0 if report["reference_match"] else 1
    result = predict(args.flair, args.out, seed=args.seed, fastsurfer_dir=args.fastsurfer_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
