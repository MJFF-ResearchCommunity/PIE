"""Signal-only assessment for linear diffusion shells stored in separate files."""
import nibabel as nib
import numpy as np

from .diffusion_repeats import check_gradients
from .dwi import _register_volume, _sitk_native, rotate_bvec
from .nigral_repeats import assess_support
from .water_protocol import protocol_support


def linear_protocol(baseline, high):
    """Validate one linear low-shell run and a separate linear high-shell run.

    Each input is an image, b table, gradient directions and acquisition
    metadata. Require an explicit linear encoding for both. Standardize
    arbitrary finite true-zero vectors only. Never infer extra references.
    """
    first, second = baseline[0], high[0]
    if (first.shape[:3] != second.shape[:3] or not np.allclose(
            first.affine[:3, :3], second.affine[:3, :3], atol=.0001, rtol=0)):
        raise ValueError("Incompatible directions or spacing across linear runs")
    encoding = []
    raw_tables = []
    plan = []
    cleared = 0
    for run, target in zip((baseline, high), (500, 1500), strict=True):
        image, weights, vectors, meta = run
        if image.header.get_xyzt_units()[0] != "mm" or meta.get("encoding") != "linear":
            raise ValueError("Require documented linear encoding in physical millimeters")
        times = [meta.get(k) for k in ("EchoTime", "RepetitionTime", "TotalReadoutTime")]
        pe = meta.get("PhaseEncodingDirection")
        if (pe not in ("i", "i-", "j", "j-", "k", "k-")
                or not all(isinstance(x, (int, float)) and np.isfinite(x) and x > 0 for x in times)):
            raise ValueError("Missing acquisition timing or phase direction")
        encoding.append((pe, *times))
        b, v = np.asarray(weights, float), np.array(vectors, float, copy=True)
        if (b.ndim != 1 or image.ndim != 4 or image.shape[3] != len(b)
                or v.shape != (3, len(b)) or not np.isfinite(v).all()
                or (b == 0).sum() != int(target == 500) or not (b == target).any()):
            raise ValueError("Unexpected gradient table or reference count")
        cleared += int((np.linalg.norm(v[:, b == 0], axis=0) > 0).sum())
        v[:, b == 0] = 0.
        raw_tables.append((b, v))
        use = np.flatnonzero((b == target) | (b == 0))
        plan.append((use, b[use], v[:, use]))
    if encoding[0] != encoding[1]:
        raise ValueError("Acquisition settings differ across linear runs")
    # A separate high-only run has no b0. Validate every original column,
    # including excluded contrasts, against the joint measured reference.
    raw_b = np.concatenate([weights for weights, _ in raw_tables])
    raw_v = np.column_stack([vectors for _, vectors in raw_tables])
    check_gradients((*first.shape[:3], len(raw_b)), raw_b, raw_v)
    b = np.concatenate([r[1] for r in plan])
    v = np.column_stack([r[2] for r in plan])
    support = protocol_support(b, v)
    return dict(b=b, v=v, frames=[r[0] for r in plan], cleared=cleared, support=support)


def align_linear_runs(baseline, high):
    """Pull each diffusion frame once onto the single reference, preserving b0.

    The two input origins may differ. The physical resampler handles the
    translation, while the checked orientation ensures a common vector basis.
    """
    import SimpleITK as sitk
    from .datscan import ITK_SEED

    plan = linear_protocol(baseline, high)
    ref = baseline[0]
    target = int(np.flatnonzero(np.asarray(baseline[1]) == 0)[0])
    raw = np.asarray(ref.dataobj[..., target], np.float32)
    if not np.isfinite(raw).all() or np.ptp(raw) <= 0:
        raise ValueError("Invalid single reference")
    fixed = _sitk_native(raw, ref.affine)
    data = np.empty((*ref.shape[:3], len(plan["b"])), np.float32, order="F")
    rotated = plan["v"].copy()
    j = 0
    for run, indices in zip((baseline, high), plan["frames"], strict=True):
        image = run[0]
        for index in indices:
            if plan["b"][j] == 0:
                data[..., j] = raw
            else:
                frame = np.asarray(image.dataobj[..., int(index)], np.float32)
                if not np.isfinite(frame).all() or np.ptp(frame) <= 0:
                    raise ValueError("Nonfinite or constant diffusion frame")
                moving = _sitk_native(frame, image.affine)
                tx = _register_volume(fixed, moving, sampling_seed=ITK_SEED)
                rotated[:, j] = rotate_bvec(rotated[:, j], ref.affine, tx.GetMatrix())
                warped = sitk.Resample(moving, fixed, tx, sitk.sitkLinear, 0.)
                data[..., j] = sitk.GetArrayFromImage(warped).T
            j += 1
    check_gradients(data.shape, plan["b"], rotated)
    result = nib.Nifti1Image(data, ref.affine)
    result.header.set_xyzt_units("mm")
    return result, dict(plan, rotated=rotated)


def sparse_signal(sample):
    """Quantify signed contrasts at the prescribed locations without fitting water.

    A single reference cannot support temporal drift or noise calibration.
    Keep failed samples in denominators. Never discard low-valued voxels
    and then report a mean for the remaining region.
    """
    b = np.asarray(sample["schedule"])[sample["idx"]]
    labels = np.asarray(sample["labels"])
    y = np.asarray(sample["y"], float)
    if (b.ndim != 1 or (b == 0).sum() != 1 or set(b) != {0, 500, 1500}
            or y.shape != (np.count_nonzero(labels), len(b))):
        raise ValueError("Expected the measured low and high runs and one true b0")
    observed = np.isfinite(y).all(1) & (y > 0).all(1)
    quality = dict(total=len(y), unusable=int((~observed).sum()))
    masks = {k: sample[k] for k in ("original", "baseline", "structural")}
    decision = assess_support(labels, masks, quality)
    side = labels[labels > 0]
    unit = abs(np.linalg.det(sample["affine"][:3, :3]))
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Invalid physical volume")
    volumes = [float(unit*(side == k).sum()) for k in (101, 102)]
    signal = dict(low=None, high=None, ratio=None)
    if observed.all():
        base, low, high = [y[:, b == k].mean(1) for k in (0, 500, 1500)]
        for key, value in (("low", low/base), ("high", high/base), ("ratio", high/low)):
            signal[key] = float(np.mean([np.median(value[side == k]) for k in (101, 102)]))
    return dict(decision, issue="", volumes=volumes, signal=signal, **quality)
