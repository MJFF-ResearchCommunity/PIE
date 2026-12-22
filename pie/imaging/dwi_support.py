"""Alternative brain support for DWI. Keep anatomical references out of mask formation."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .nigral_alignment import _volume
from .nigral_sampling import _affine, _rigid


def extract_brain(image, fsl_dir, *, structural=False, scratch=None):
    """Run FSL BET on a 3D volume, checking the native grid and output labels."""
    root = Path(fsl_dir).resolve()
    data = _volume(image)
    env = dict(os.environ, FSLDIR=str(root), FSLOUTPUTTYPE="NIFTI",
               PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
    if structural and not shutil.which("dc", path=env["PATH"]):
        raise RuntimeError("FSL BET robust centering requires dc on PATH")
    with TemporaryDirectory(dir=scratch) as tmp:
        directory = Path(tmp)
        native = nib.Nifti1Image(data, image.affine)
        native.header.set_xyzt_units("mm")
        nib.save(native, directory / "input.nii")
        args = ["-R", "-f", "0.50"] if structural else ["-f", "0.30"]
        subprocess.run([str(root / "bin/bet"), "input", "brain", *args, "-m"],
                       env=env, cwd=directory, check=True, capture_output=True, timeout=360)
        result = nib.load(directory / "brain_mask.nii")
        mask = np.asarray(result.dataobj)
        if (mask.shape != data.shape or not np.allclose(result.affine, image.affine, atol=1.e-4, rtol=0)
                or not np.isin(mask, (0, 1)).all() or not mask.any() or mask.all()):
            raise ValueError("Invalid BET output or physical grid")
        return mask.astype(bool)


def map_brain(mask, source, target, target_to_source):
    """Project a separate structural mask by nearest neighbor without dilating it."""
    values = np.asarray(mask)
    if (values.dtype != bool or values.shape != source.shape or values.ndim != 3
            or len(target.shape) != 3 or not values.any() or values.all()):
        raise ValueError("Expected a binary mask on the source grid")
    mapping = np.linalg.solve(_affine(source.affine), _rigid(target_to_source) @ _affine(target.affine))
    moved = ndi.affine_transform(values.astype(np.uint8), mapping, output_shape=target.shape, order=0)
    if not moved.any():
        raise ValueError("No structural overlap")
    return moved.astype(bool)


def otsu_stages(image, *, radius=3):
    """Match PIE's diffusion brain mask, exposing each threshold and topology step."""
    from dipy.segment.mask import multi_median, otsu

    x = np.asarray(image)
    if (x.ndim != 3 or not np.isfinite(x).all() or np.ptp(x) <= 0
            or type(radius) is not int or radius < 1):
        raise ValueError("A nonconstant volume and positive integer radius are required")
    filtered = multi_median(x, radius, 2)
    if np.ptp(filtered) <= 0:
        raise ValueError("No intensity contrast after filtering")
    level = float(otsu(filtered))
    above = filtered > level
    dilated = ndi.binary_dilation(above, iterations=2)
    return dict(threshold=level, raw=x > level, filtered=above, dilated=dilated,
                mask=ndi.binary_fill_holes(dilated))


def vote_support(baseline, low, original, bet, diffusion):
    """Require two segmentation votes and actual positive signal in both contrasts.

    Inputs must be on the same native grid. The two b0 approaches share a
    contrast. This is a sensitivity analysis, not a probability of tissue.
    """
    x, y = np.asarray(baseline), np.asarray(low)
    masks = [np.asarray(a) for a in (original, bet, diffusion)]
    if (x.ndim != 3 or x.shape != y.shape or any(a.shape != x.shape or a.dtype != bool for a in masks)):
        raise ValueError("All contrasts and binary masks must have matching three-dimensional shapes")
    observed = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return observed & (np.sum(masks, axis=0, dtype=np.uint8) >= 2)


def contrast_support(baseline, low, fsl_dir, *, scratch=None, trace=False):
    """Build masks independently of any target coordinates or structural references."""
    if (baseline.shape != low.shape or len(low.shape) != 3
            or not np.allclose(baseline.affine, low.affine, rtol=0, atol=1.e-4)):
        raise ValueError("Unmatched b0 and low-shell grids")
    x, y = _volume(baseline), _volume(low)
    stages = otsu_stages(x)
    masks = dict(original=stages["mask"], bet=extract_brain(baseline, fsl_dir, scratch=scratch),
                 diffusion=otsu_stages(y)["mask"])
    masks["vote"] = vote_support(x, y, **masks)
    if trace:
        masks.update(small=otsu_stages(x, radius=1)["mask"], raw=stages["raw"],
                     filtered=stages["filtered"], dilated=stages["dilated"])
    return masks, stages["threshold"]


def coverage(labels, masks):
    """Count every originally proposed voxel in every denominator."""
    data = np.asarray(labels)
    if (data.ndim != 3 or not np.isin(data, (0, 101, 102)).all()
            or not all(np.any(data == k) for k in (101, 102))):
        raise ValueError("Require two nonempty predicted sides")
    scores = {}
    for key, binary in masks.items():
        z = np.asarray(binary)
        if z.shape != data.shape or z.dtype != bool:
            raise ValueError("Expected a binary spatial mask")
        scores[key] = [float(z[use].mean()) for use in (data > 0, data == 101, data == 102)]
    return scores


def brain_agreement(mask, reference, neighborhood):
    """Whole-brain overlap and precision plus local recall in a fixed neighborhood."""
    a, b, near = [np.asarray(v) for v in (mask, reference, neighborhood)]
    if (a.ndim != 3 or any(v.shape != a.shape or v.dtype != bool for v in (a, b, near))
            or not a.any() or not (near & b).any()):
        raise ValueError("Empty or inconsistent anatomical support")
    same = (a & b).sum()
    return dict(dice=float(2*same/(a.sum()+b.sum())), precision=float(same/a.sum()),
                recall=float(a[b & near].mean()))

def dual_support(baseline_coverage, structural_coverage, profile):
    """Exploratory eligibility with separate structural evidence and observed signal.

    Fractions refer to the entire unchanged posterior sample. The profile
    counts voxels missing any positive b0 or fitted-shell measurement.
    """
    values = np.asarray([baseline_coverage, structural_coverage], float)
    if (values.shape != (2,) or not np.isfinite(values).all() or (values < 0).any()
            or (values > 1).any() or type(profile["total"]) is not int or profile["total"] <= 0
            or type(profile["unusable"]) is not int or not 0 <= profile["unusable"] <= profile["total"]):
        raise ValueError("Invalid coverage or missing-signal counts")
    return bool(values.min() >= .95 and profile["unusable"] == 0)
