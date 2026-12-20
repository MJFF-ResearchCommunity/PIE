"""Anatomical guidance and spatial validation for posterior nigral diffusion samples."""
import nibabel as nib
import numpy as np

from .diffusion_repeats import _placement, bilateral_fraction, fit_counts
from .freewater_qc import fit_multishell_checked


def _volume(image):
    data = np.asarray(image.dataobj, np.float32)
    if (data.ndim != 3 or not np.isfinite(data).all() or np.ptp(data) == 0
            or not np.isfinite(image.affine).all()):
        raise ValueError("Invalid anatomical volume")
    axes = image.affine[:3, :3]
    directions = axes / np.linalg.norm(axes, axis=0)
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
        raise ValueError("Nonorthogonal image grid")
    return data


def rigid_alignment(fixed, moving):
    """Return moving contrast in fixed space and the fixed-to-moving RAS map.

    The map takes physical coordinates, never voxel indices. No atlas,
    segmentation or fraction estimate contributes to registration.
    """
    import SimpleITK as sitk
    from .dwi import _sitk_native

    base, other = [_sitk_native(_volume(im), im.affine) for im in (fixed, moving)]
    tx = sitk.CenteredTransformInitializer(base, other, sitk.Euler3DTransform(),
                                          sitk.CenteredTransformInitializerFilter.GEOMETRY)
    tx = sitk.Euler3DTransform(tx)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(.2, seed=20261220)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=.001,
                                                numberOfIterations=100, relaxationFactor=.6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(tx, inPlace=True)
    reg.Execute(base, other)
    aligned = sitk.GetArrayFromImage(sitk.Resample(other, base, tx, sitk.sitkLinear, 0.)).T
    if not np.isfinite(reg.GetMetricValue()) or np.ptp(aligned) == 0:
        raise ValueError("Registration did not produce overlap")
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(tx.GetMatrix()).reshape(3, 3)
    transform[:3, 3] = tx.TransformPoint((0., 0., 0.))
    flip = np.diag([-1., -1., 1., 1.])
    return nib.Nifti1Image(aligned, fixed.affine), flip @ transform @ flip


def centers(labels, affine):
    """Return posterior centroids in left, right order in physical RAS mm."""
    points = []
    for side in (1, 2):
        indices = np.argwhere((labels >= 100) & (labels % 10 == side))
        if not len(indices):
            raise ValueError("Missing posterior hemisphere")
        points.append(nib.affines.apply_affine(affine, indices.mean(axis=0)))
    if not np.isfinite(points).all() or points[0][0] >= points[1][0]:
        raise ValueError("Invalid anatomical order")
    return np.array(points)


def centroid_distances(first, second, fixed_to_moving):
    """Same-side residuals after mapping first-visit centers to visit two."""
    a, b, tx = [np.asarray(x, float) for x in (first, second, fixed_to_moving)]
    if (a.shape != (2, 3) or b.shape != a.shape or tx.shape != (4, 4)
            or not all(np.isfinite(x).all() for x in (a, b, tx))
            or not np.allclose(tx[3], [0., 0., 0., 1.])
            or not np.allclose(tx[:3, :3].T @ tx[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(tx[:3, :3]), 1.)):
        raise ValueError("Expected two paired centers and a proper rigid map")
    return np.linalg.norm(nib.affines.apply_affine(tx, a) - b, axis=1)


def project_nigra(reference, mask, template, template_mask, *, structural=None):
    """Project CIT168 directly or through same-visit structural contrast."""
    _volume(reference)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != reference.shape or not mask.any():
        raise ValueError("Invalid anatomical mask")
    anatomical = reference if structural is None else rigid_alignment(reference, structural)[0]
    labels, dice = _placement(anatomical, mask, template, template_mask)
    if not np.isfinite(dice) or dice < .80:
        raise ValueError("Brain overlap below 0.80")
    points = centers(labels, reference.affine)
    return labels, dict(dice=dice, centers=points.tolist())


def posterior_estimate(image, b, vectors, labels):
    """Fit the unchanged checked DIPY model, with strict bilateral coverage."""
    from .diffusion_repeats import check_gradients, signal_reader

    b, vectors = check_gradients(image.shape, b, vectors)
    if labels.shape != image.shape[:3]:
        raise ValueError("Label grid mismatch")
    centers(labels, image.affine)
    region = labels >= 100
    y = signal_reader(image)(region)
    result = fit_multishell_checked(y, b, vectors)
    pair = bilateral_fraction(result["f"], result["physical"], labels[region] % 10)
    return dict(value=pair["mean"], valid=pair["valid"], total=pair["total"],
                reasons=fit_counts(y, b, result))


def manual_overlap(predicted, reference, manual_ids):
    """Whole-nigra overlap and containment of the posterior subset."""
    if (reference.shape != predicted.shape or len(predicted.shape) != 3
            or not np.allclose(predicted.affine, reference.affine, atol=1e-4, rtol=0)
            or len(manual_ids) != 2 or len(set(manual_ids)) != 2 or min(manual_ids) <= 0):
        raise ValueError("Incompatible anatomical references")
    lab, ref = [np.asarray(im.dataobj) for im in (predicted, reference)]
    if (any(not np.isfinite(x).all() or not np.array_equal(x, np.rint(x)) for x in (lab, ref))
            or not np.isin(lab, [0, 71, 72, 91, 92, 171, 172, 191, 192]).all()):
        raise ValueError("Invalid reference or tissue codes")
    centers(lab, predicted.affine)
    summary = []
    for side, code in enumerate(manual_ids, start=1):
        mask = lab % 10 == side
        truth = ref == code
        if not truth.any():
            raise ValueError("Missing manual region")
        subset = mask & (lab >= 100)
        a, b = [nib.affines.apply_affine(reference.affine, np.argwhere(x).mean(axis=0))
                for x in (mask, truth)]
        dice = float(2 * (mask & truth).sum() / (mask.sum() + truth.sum()))
        distance = float(np.linalg.norm(a - b))
        inside = float(truth[subset].mean())
        summary.append(dict(dice=dice, distance_mm=distance, containment=inside,
                            passed=dice >= .6 and distance <= 2.5 and inside >= .75))
    return dict(left=summary[0], right=summary[1], passed=all(x["passed"] for x in summary))
