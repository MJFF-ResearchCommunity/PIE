"""Opt-in joint correction for raw acquisitions with a single reference and reverse EPI."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import nibabel as nib
import numpy as np

from .dwi_correction import build_eddy_command, validate_corrected_geometry
from .paired_dwi import validate_pair


def scaled_directions(bvals, bvecs, *, maximum):
    """Decode explicitly verified sqrt(b/b_max) scaling without changing b values.

    Only use for a full, verified acquisition. Never infer an encoding from
    one shell or normalize a damaged vector table into apparent validity.
    """
    b, v = np.asarray(bvals, float), np.asarray(bvecs, float)
    if (b.ndim != 1 or v.shape != (3, len(b)) or not np.isfinite(b).all()
            or not np.isfinite(v).all() or not np.isfinite(maximum) or maximum <= 0
            or not np.any(b == 0) or (b < 0).any() or b.max() != maximum
            or np.unique(b[b > 0]).size < 2):
        raise ValueError("Expected the full scaled multi-shell acquisition")
    norms = np.linalg.norm(v, axis=0)
    if (np.any(norms[b == 0] > 1.e-6) or np.any(norms[b > 0] == 0)
            or not np.allclose(norms, np.sqrt(b/maximum), atol=.002, rtol=0)):
        raise ValueError("Gradient lengths disagree with the supplied diffusion weighting")
    out = np.zeros_like(v)
    out[:, b > 0] = v[:, b > 0] / norms[b > 0]
    return out


def _digest(path):
    hasher = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _run(root, directory, name, args, threads):
    if type(threads) is not int or threads < 1:
        raise ValueError("Specify a positive integer thread count")
    env = dict(os.environ, FSLDIR=str(root), FSLOUTPUTTYPE="NIFTI_GZ",
               OMP_NUM_THREADS=str(threads), PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
    with (directory / f"{name}.log").open("w") as log:
        p = subprocess.run([str(root / "bin" / name), *args], cwd=directory, env=env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=5400)
    if p.returncode:
        raise RuntimeError(f"{name} failed, inspect the processing log")


def _cache(directory, name, metadata, files):
    path = directory / (name + ".json")
    if not path.exists():
        return False
    record = json.loads(path.read_bytes())
    if (record["inputs"] != metadata or record["outputs"] !=
            {f: _digest(directory / f) for f in files}):
        raise ValueError("Inconsistent correction cache")
    return True


def _record(directory, name, metadata, files):
    content = dict(inputs=metadata, outputs={f: _digest(directory / f) for f in files})
    with (directory / (name + ".json")).open("x") as out:
        json.dump(content, out, sort_keys=True, allow_nan=False)


def estimate_reverse_field(raw, reverse, bvals, bvecs, metadata, reverse_metadata, *,
                           directory, fsl_dir, raw_is_uncorrected, threads=1):
    """Use an intended, single opposite-phase EPI reference without adding a fit baseline."""
    if raw_is_uncorrected is not True or reverse.ndim != 3:
        raise ValueError("Require raw DWI and a single reverse EPI reference")
    if any(im.header.get_xyzt_units()[0] != "mm" for im in (raw, reverse)):
        raise ValueError("Expected physical grids in millimeters")
    rev = np.asarray(reverse.dataobj, np.float32)
    b, v, rows, changed = validate_pair(
        raw, nib.Nifti1Image(rev[..., None], reverse.affine), gradients=(bvals, bvecs),
        reverse_gradients=([0.], np.zeros((3, 1))), metadata=metadata, reverse_metadata=reverse_metadata)
    if changed or (b == 0).sum() != 1 or b[0] != 0:
        raise ValueError("Expected one initial forward reference")
    directory, root = Path(directory).resolve(), Path(fsl_dir).resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = root / "etc/flirtsch/b02b0_1.cnf"
    pair = np.stack([np.asarray(raw.dataobj[..., 0], np.float32), rev], -1)
    if not np.isfinite(pair).all() or np.any(np.ptp(pair, axis=(0, 1, 2)) <= 0):
        raise ValueError("Invalid unweighted reference")
    info = dict(pair=sha256(pair.tobytes()).hexdigest(), affine=raw.affine.tolist(),
                rows=rows.tolist(), b=b.tolist(), v=v.tolist(), config=_digest(config),
                version=(root / "etc/fslversion").read_text().strip())
    files = ("pair.nii.gz", "acqparams.txt", "topup_fieldcoef.nii.gz", "topup_movpar.txt",
             "unwarped.nii.gz")
    if _cache(directory, "field", info, files):
        return
    np.savetxt(directory / "acqparams.txt", rows, fmt="%.12g")
    nib.save(nib.Nifti1Image(pair, raw.affine), directory / "pair.nii.gz")
    _run(root, directory, "topup", ["--imain=pair.nii.gz", "--datain=acqparams.txt",
         "--out=topup", "--iout=unwarped", f"--config={config}", f"--nthr={threads}"], threads)
    out = nib.load(directory / "unwarped.nii.gz")
    if (out.shape != pair.shape or not np.allclose(out.affine, raw.affine, rtol=0, atol=1.e-4)
            or not np.isfinite(np.asarray(out.dataobj)).all()):
        raise ValueError("Invalid topup output")
    _record(directory, "field", info, files)


def joint_correction(raw, reverse, bvals, bvecs, metadata, reverse_metadata, *,
                     directory, fsl_dir, raw_is_uncorrected, threads=1):
    """Verify or estimate the field, then pass the original volumes once to CPU eddy.

    Returns the corrected image path and rotated FSL gradients. The caller
    must establish reverse-image linkage and supply a dedicated directory.
    """
    from .dwi import _b0_brain

    if type(threads) is not int or threads < 1:
        raise ValueError("Specify a positive integer thread count")
    directory, root = Path(directory).resolve(), Path(fsl_dir).resolve()
    estimate_reverse_field(raw, reverse, bvals, bvecs, metadata, reverse_metadata,
                           directory=directory, fsl_dir=root,
                           raw_is_uncorrected=raw_is_uncorrected)
    b, v = np.asarray(bvals, float), np.asarray(bvecs, float)
    data = np.asarray(raw.dataobj, np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite original acquisition")
    cmd, options = build_eddy_command(
        root / "bin", metadata, raw.shape[2], use_topup=True,
        raw_is_uncorrected=raw_is_uncorrected, cuda=False, nthr=threads,
        n_directions=int((b > 50).sum()))
    inputs = dict(field=_digest(directory / "field.json"), data=sha256(data.tobytes()).hexdigest(),
                  metadata=metadata, args=cmd[1:], options=options)
    files = ("raw.nii.gz", "eddy_mask.nii.gz", "metadata.json", "bvecs", "bvals", "index.txt",
             "eddy.nii.gz", "eddy.eddy_rotated_bvecs", "eddy.eddy_parameters",
             "eddy.eddy_outlier_map", "eddy.eddy_movement_rms")
    cached = _cache(directory, "joint", inputs, files)
    if not cached:
        field_pair = nib.load(directory / "unwarped.nii.gz")
        mask = _b0_brain(np.asarray(field_pair.dataobj).mean(-1))
        if not mask.any() or mask.all():
            raise ValueError("Empty or unbounded correction mask")
        nib.save(nib.Nifti1Image(data, raw.affine), directory / "raw.nii.gz")
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), raw.affine), directory / "eddy_mask.nii.gz")
        (directory / "metadata.json").write_text(json.dumps(metadata, allow_nan=False))
        np.savetxt(directory / "bvals", b[None])
        np.savetxt(directory / "bvecs", v)
        np.savetxt(directory / "index.txt", np.ones((1, len(b))), fmt="%d")
        _run(root, directory, "eddy_cpu", cmd[1:], threads)
    output = directory / "eddy.nii.gz"
    corrected = nib.load(output)
    rotated = np.loadtxt(directory / "eddy.eddy_rotated_bvecs")
    validate_corrected_geometry(raw, corrected, b, rotated)
    if not np.isfinite(np.asarray(corrected.dataobj)).all():
        raise ValueError("Invalid corrected intensities")
    if not cached:
        _record(directory, "joint", inputs, files)
    return output, rotated


def phase_agreement(original, unwarped, mask):
    """Fit-data Pearson correlations inside one common forward-reference mask."""
    x, y, roi = np.asarray(original), np.asarray(unwarped), np.asarray(mask)
    if (x.shape != y.shape or x.ndim != 4 or x.shape[-1] != 2
            or roi.shape != x.shape[:3] or roi.dtype != bool or roi.sum() < 3):
        raise ValueError("Expected matched pairs and one fixed binary mask")
    correlations = []
    for sample in (x[roi], y[roi]):
        if not np.isfinite(sample).all() or (np.ptp(sample, axis=0) == 0).any():
            raise ValueError("Invalid reference comparison")
        correlations.append(float(np.corrcoef(sample.T)[0, 1]))
    return dict(before=correlations[0], after=correlations[1])


def eddy_motion(directory, shape):
    """Validate one RMS pair per volume and a binary outlier flag per slice and volume."""
    root = Path(directory)
    rms = np.loadtxt(root / "eddy.eddy_movement_rms", ndmin=2)
    flags = np.loadtxt(root / "eddy.eddy_outlier_map", skiprows=1, ndmin=2)
    params = np.loadtxt(root / "eddy.eddy_parameters", ndmin=2)
    if (len(shape) != 4 or rms.shape != (shape[3], 2) or flags.shape != (shape[3], shape[2])
            or not np.isfinite(rms).all() or (rms < 0).any() or not np.isin(flags, (0, 1)).all()
            or params.shape[0] != shape[3] or params.shape[1] < 6 or not np.isfinite(params).all()):
        raise ValueError("Unexpected eddy motion or outlier report")
    return dict(mean_absolute_rms_mm=float(rms[:, 0].mean()), flagged=int(flags.sum()),
                slice_volumes=int(flags.size))
