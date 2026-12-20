"""Strict susceptibility and motion correction for matched raw acquisitions."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from .dwi_acquisition import pe_row
from .dwi_correction import validate_corrected_geometry
from .repeat_diffusion import repeat_gradients


def validate_pair(forward, reverse, *, gradients, reverse_gradients, metadata, reverse_metadata):
    """Require opposite measured encodings on an identical grid, with real baselines."""
    rows = np.stack([pe_row(metadata), pe_row(reverse_metadata)])
    if not np.array_equal(rows[0, :3], -rows[1, :3]):
        raise ValueError("Phase directions must be opposite")
    if (forward.shape[:3] != reverse.shape[:3] or
            not np.allclose(forward.affine, reverse.affine, atol=1e-4, rtol=0)):
        raise ValueError("Reverse acquisition grid mismatch")
    for image in (forward, reverse):
        if len(image.shape) != 4 or min(image.shape) < 1:
            raise ValueError("Need two nonempty 4D acquisitions")
        axes = image.affine[:3, :3]
        axes = axes / np.linalg.norm(axes, axis=0)
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4):
            raise ValueError("Invalid or sheared acquisition grid")
    if any(np.any((np.asarray(b) > 0) & (np.asarray(b) <= 50))
           for b, _ in (gradients, reverse_gradients)):
        raise ValueError("Nonzero nominal baselines are unsupported")
    b, v, changed = repeat_gradients(forward.shape, *gradients, nominal=True)
    rb, _, _ = repeat_gradients(reverse.shape, *reverse_gradients, nominal=True)
    if np.any(rb != 0) or not np.any(b > 50):
        raise ValueError("Need forward diffusion and reverse baselines only")
    return b, v, rows, changed


def correct_reversed(forward, reverse, *, gradients, reverse_gradients, metadata,
                     reverse_metadata, raw, work_dir, fsl_dir, threads=1):
    """Unwarp with measured readout times, then align and rotate gradients once.

    Both images must be raw. No silent downgrade, cropping or double correction.
    The motion model is rigid and does not correct eddy currents.
    """
    from .dwi import preprocess

    if raw is not True or not isinstance(threads, int) or threads < 1:
        raise ValueError("Raw inputs and positive thread count required")
    b, v, rows, changed = validate_pair(
        forward, reverse, gradients=gradients, reverse_gradients=reverse_gradients,
        metadata=metadata, reverse_metadata=reverse_metadata)
    root = Path(fsl_dir).resolve()
    config = "b02b0_4.cnf" if all(n % 4 == 0 for n in forward.shape[:3]) else "b02b0_1.cnf"
    env = dict(os.environ, FSLDIR=str(root), FSLOUTPUTTYPE="NIFTI",
               OMP_NUM_THREADS=str(threads), PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
    with TemporaryDirectory(dir=work_dir) as tmp:
        def call(name, *args):
            result = subprocess.run([str(root / "bin" / name), *args], cwd=tmp, env=env,
                                    capture_output=True, text=True, timeout=3600)
            if result.returncode:
                raise RuntimeError(f"{name} failed " + (result.stderr or result.stdout)[-500:])

        y = np.asarray(forward.dataobj, np.float32)
        r = np.asarray(reverse.dataobj, np.float32)
        if not np.isfinite(y).all() or not np.isfinite(r).all():
            raise ValueError("Nonfinite raw signal")
        pair = np.stack([y[..., b == 0].mean(-1), r.mean(-1)], axis=-1)
        if np.any(np.ptp(pair, axis=(0, 1, 2)) <= 0):
            raise ValueError("Constant reference")
        np.savetxt(Path(tmp) / "pe.txt", rows, fmt="%.12g")
        nib.save(nib.Nifti1Image(y, forward.affine), Path(tmp) / "raw.nii")
        del y
        nib.save(nib.Nifti1Image(pair, forward.affine), Path(tmp) / "pair.nii")
        call("topup", "--imain=pair.nii", "--datain=pe.txt", "--out=estimate",
             f"--config={root / 'etc' / 'flirtsch' / config}", f"--nthr={threads}")
        call("applytopup", "--imain=raw.nii", "--datain=pe.txt", "--inindex=1",
             "--topup=estimate", "--method=jac", "--out=unwarped")
        image = nib.load(Path(tmp) / "unwarped.nii")
        validate_corrected_geometry(forward, image, b, v)
        data = np.asarray(image.dataobj, dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite unwarped signal")
        corrected = preprocess(dict(data=np.maximum(data, 0.), affine=forward.affine,
                                    bvals=b, bvecs=v), sampling_seed=20261220)
        del data, image
        validate_corrected_geometry(forward, nib.Nifti1Image(corrected["data"], forward.affine),
                                    b, corrected["bvecs"])
        if not np.isfinite(corrected["data"]).all():
            raise ValueError("Nonfinite motion-corrected signal")
    return dict(corrected, topup=True, eddy=False, topup_config=config,
                zero_direction_resets=changed)
