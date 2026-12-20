"""Research-only direct b=0 atlas placement and native posterior nigral fitting.

No motion or distortion correction is implied. Run one optimizer per process.
"""
from collections import Counter
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from .freewater_qc import fit_multishell_checked


def check_gradients(shape, bvals, bvecs):
    """Require true zeros for spatial referencing independently of the fitter's threshold."""
    b, v = np.asarray(bvals, float), np.asarray(bvecs, float)
    if (len(shape) != 4 or b.shape != (shape[-1],) or v.shape != (3, len(b))
            or not np.isfinite(b).all() or not np.isfinite(v).all() or (b < 0).any()
            or not (b == 0).any() or np.any(np.abs(np.linalg.norm(v[:, b > 50], axis=0) - 1) > .01)
            or np.any(np.linalg.norm(v[:, b == 0], axis=0) > .01)):
        raise ValueError("Invalid gradient table or missing true b=0")
    return b, v


def bilateral_fraction(values, physical, sides):
    """Do not allow a larger side to hide failed fits or dominate the other side."""
    return bilateral_summary(values, physical, sides, upper=1.)


def bilateral_summary(values, physical, sides, *, upper=None):
    """Equal-weight region summaries for nonnegative measurements with optional upper bound."""
    f, keep, hemi = np.asarray(values, float), np.asarray(physical), np.asarray(sides)
    if (f.ndim != 1 or keep.dtype != bool or f.shape != keep.shape or hemi.shape != f.shape
            or not np.isin(hemi, (1, 2)).all()):
        raise ValueError("Expected one validity flag and hemisphere per fit")
    valid = keep & np.isfinite(f) & (f >= 0)
    if upper is not None:
        valid &= f <= upper
    sides = [f[valid & (hemi == s)] for s in (1, 2)]
    counts = [int((hemi == s).sum()) for s in (1, 2)]
    result = dict(total=counts, valid=list(map(len, sides)), mean=None, median=None)
    if upper == 1.:
        result["high"] = int((f[valid] >= .7).sum())
    if all(len(x) >= max(3, .8 * n) for x, n in zip(sides, counts)):
        for key, reduce in (("mean", np.mean), ("median", np.median)):
            result[key] = float(np.mean([reduce(x) for x in sides]))
    return result


def _placement(reference, mask, template, template_mask):
    import ants
    from .dwi import _to_ants, nigra_atlas_codes, pauli_atlas

    if (template.shape != template_mask.shape or
            not np.allclose(template.affine, template_mask.affine, atol=1e-4)):
        raise ValueError("Mismatched T2 reference grid")
    t2 = np.asarray(template.dataobj, np.float32) * (np.asarray(template_mask.dataobj) > 0)
    moving = _to_ants(nib.Nifti1Image(t2, template.affine))
    fixed = _to_ants(nib.Nifti1Image(np.asarray(reference.dataobj) * mask, reference.affine))
    with TemporaryDirectory() as tmp:
        tx = ants.registration(fixed, moving, type_of_transform="SyN", outprefix=tmp + "/align",
                               reg_iterations=(40, 20, 0), random_seed=20261219)

        def resample(image):
            return ants.apply_transforms(fixed, _to_ants(image), tx["fwdtransforms"],
                                         interpolator="nearestNeighbor").numpy()

        warped = resample(template_mask) > 0
        dice = 2 * (mask & warped).sum() / (mask.sum() + warped.sum())
        labels = resample(nigra_atlas_codes(pauli_atlas(), posterior=True)).astype(int)
    return labels, float(dice)


def pooled_fractions(signal, bvals, bvecs, sides):
    """Fit fractions of regional signals. These are different estimands from voxel averages."""
    y, b, hemi = np.asarray(signal), np.asarray(bvals), np.asarray(sides)
    if (y.ndim != 2 or hemi.shape != (len(y),) or not np.isin(hemi, (1, 2)).all()
            or y.shape[1:] != b.shape):
        raise ValueError("Expected native signals with hemisphere codes")
    check_gradients((1, 1, 1, len(b)), b, bvecs)
    retained = y[:, b <= 2050]
    usable = np.isfinite(retained).all(1) & (retained > 0).all(1)
    summary = {"signal_mean": None, "signal_median": None}
    groups = [y[usable & (hemi == side)] for side in (1, 2)]
    if any(len(group) < max(3, .8 * (hemi == side).sum()) for side, group in enumerate(groups, 1)):
        return summary
    averages = np.stack([fn(group, axis=0) for fn in (np.mean, np.median) for group in groups])
    pooled = fit_multishell_checked(averages, b, bvecs)
    for key, index in (("signal_mean", slice(0, 2)), ("signal_median", slice(2, 4))):
        if pooled["physical"][index].all():
            summary[key] = float(np.mean(pooled["f"][index]))
    return summary


def fit_counts(signal, bvals, fitted):
    """Count mutually exclusive reasons in order of signal, solver and physical validity."""
    from .dwi_acquisition import TENSOR_EIGENVALUE_TOLERANCE

    y = signal[:, bvals <= 2050]
    valid = np.isfinite(y).all(1) & (y > 0).all(1)
    counts = Counter()
    for good, ok, diag in zip(valid, fitted["physical"], fitted["diagnostics"], strict=True):
        if not good:
            reason = "input"
        elif ok:
            reason = "physical"
        elif diag["error"]:
            reason = "fit_error"
        elif diag["status"] == 0:
            reason = "no_solve"
        elif diag["status"] not in (1, 2, 3, 4):
            reason = "solver"
        elif diag["raw_tensor_min_eigenvalue"] < -TENSOR_EIGENVALUE_TOLERANCE:
            reason = "tensor"
        else:
            reason = "other"
        counts[reason] += 1
    return dict(counts)


def signal_reader(image):
    """Select only required samples and apply the stored NIfTI scale and offset."""
    # Apply NIfTI scaling to selected blocks. Materializing a scaled 4D image
    # can otherwise consume >2 GiB before any registration starts.
    proxy = image.dataobj
    if isinstance(proxy, nib.arrayproxy.ArrayProxy):
        raw = proxy.get_unscaled()

        def read(index):
            return nib.volumeutils.apply_read_scaling(raw[index], proxy.slope, proxy.inter)
    else:
        read = np.asanyarray(proxy).__getitem__
    return read


def reference_grid(image, reference, brain_mask):
    """Validate an anatomical b0 supplied alongside signal-normalized derivatives."""
    for other in (reference, brain_mask):
        if (other.shape != image.shape[:3] or not np.allclose(
                other.affine, image.affine, rtol=0., atol=1e-3)):
            raise ValueError("Reference does not match diffusion grid")
    ref = np.asarray(reference.dataobj, np.float32)
    mask = np.asarray(brain_mask.dataobj)
    if not np.isin(mask, [0, 1]).all() or not mask.any() or mask.all():
        raise ValueError("Expected a nonempty binary brain mask with background")
    mask = mask.astype(bool)
    if not np.isfinite(ref).all() or np.median(ref[mask]) <= 0 or np.ptp(ref[mask]) == 0:
        raise ValueError("Invalid anatomical b0 contrast")
    return ref, mask


def posterior_samples(image, bvals, bvecs, *, template, template_mask, block=None, anatomy=None):
    """Extract one acquisition from an optional aligned series. Use its own true b=0s."""
    from .dwi import _b0_brain
    b, v = check_gradients(image.shape, bvals, bvecs)
    positions = np.arange(len(b))
    if block is not None:
        if not isinstance(block, slice) or block.step not in (None, 1):
            raise ValueError("A run must be contiguous")
        positions = positions[block]
        b, v = check_gradients((*image.shape[:3], len(positions)), b[block], v[:, block])
    read = signal_reader(image)
    zeros = positions[b == 0]
    ref = read((Ellipsis, zeros)).mean(axis=-1, dtype=np.float32)
    if not np.isfinite(ref).all() or ref.max() <= 0:
        raise ValueError("Invalid reference")
    if anatomy is None:
        mask = _b0_brain(ref) if np.ptp(ref) > 0 else np.zeros_like(ref, dtype=bool)
        if not mask.any() and np.isclose(ref, 1., rtol=0., atol=1e-6).any():
            raise ValueError("Nearly constant unit baseline suggests normalized signals. "
                             "Supply the original aligned b0 and binary brain mask as anatomy.")
        spatial = ref
    else:
        spatial, mask = reference_grid(image, *anatomy)
    if not mask.any():
        raise ValueError("Empty brain mask")
    brain = ref[mask]
    low = read((Ellipsis, positions[b <= 50])).mean(axis=-1, dtype=np.float32)[mask]
    error = np.sqrt(np.sum((low - brain)**2) / np.sum(brain**2))
    start, end = (read((Ellipsis, index))[mask] for index in (zeros[0], zeros[-1]))
    corr = np.corrcoef(start, end)[0, 1] if np.ptp(start) > 0 and np.ptp(end) > 0 else np.nan
    labels, dice = _placement(nib.Nifti1Image(spatial, image.affine), mask, template, template_mask)
    region = labels >= 100
    sides = labels[region] % 10
    x = nib.affines.apply_affine(image.affine, np.argwhere(region))[:, 0]
    ordered = all((sides == i).any() for i in (1, 2)) and x[sides == 1].mean() < x[sides == 2].mean()
    output = dict(dice=dice, baseline_nrms=float(error), drift_r=float(corr) if np.isfinite(corr) else None,
                  mean=None, median=None, issue="")
    if anatomy is not None:
        output.update(zero_median=float(np.median(brain)), zero_iqr=float(np.ptp(np.percentile(brain, [25, 75]))),
                      supplied_median=float(np.median(spatial[mask])))
    if not ordered or dice < .8:
        return dict(output, issue="placement"), None
    return output, (read(region)[:, positions], b, v, sides, region)


def posterior_freewater(image, bvals, bvecs, *, template, template_mask, pooling=False, constrained=False,
                        anatomy=None):
    """Fit native voxels only. Pass MNI152NLin2009cAsym T2 and its binary mask.

    For signal-normalized series use anatomy=(aligned_b0_image, brain_mask).
    The pair drives placement only and never rescales the fitted signals.
    """
    if constrained and pooling:
        raise ValueError("Signal pooling and constrained fitting are separate experiments")
    output, sample = posterior_samples(image, bvals, bvecs, template=template, template_mask=template_mask,
                                       anatomy=anatomy)
    if sample is None:
        return output
    signal, b, v, sides, _ = sample
    return freewater_summary(signal, b, v, sides, pooling=pooling, constrained=constrained, qc=output)


def freewater_summary(signal, b, v, sides, *, pooling=False, constrained=False, qc=None, diagnostics=False):
    """Apply the same numerical and bilateral QC to native or experimental regional samples."""
    if constrained and pooling:
        raise ValueError("Signal pooling and constrained fitting are separate experiments")
    output = dict(qc or {})
    output.setdefault("issue", "")
    fit = fit_multishell_checked(signal, b, v, constrained=constrained)
    if pooling or constrained or diagnostics:
        output["counts"] = fit_counts(signal, b, fit)
    if constrained or diagnostics:
        interior = fit["physical"] & (fit["raw_min_eigenvalue"] > 1e-6)
        output["boundary"] = int(np.sum(fit["physical"] & ~interior))
        output["interior"] = bilateral_fraction(fit["f"], interior, sides)
    if pooling:
        output.update(pooled_fractions(signal, b, v, sides))
    output.update(bilateral_fraction(fit["f"], fit["physical"], sides))
    if output["mean"] is None:
        output["issue"] = "fit_coverage"
    return output
