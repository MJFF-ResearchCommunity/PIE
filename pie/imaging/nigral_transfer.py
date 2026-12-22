"""Individual T1-only transfer from multimodal nigral segmentation."""
import numpy as np

from .individual_nigra import SHAPE, largest_sides, normalized_patch, require_grid, segmenter


def scaled_t1(image):
    """Normalize a complete structural volume before averaging or comparison."""
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError("Invalid T1 input")
    scale = np.percentile(data, 98)
    if scale <= 0:
        raise ValueError("No positive T1 reference intensity")
    return np.clip(data / scale, 0., 1.5).astype(np.float32)


def distillation_targets(teacher, images, labels):
    """Supervise T1 segmentation with manual boundaries and multimodal probabilities."""
    import torch
    if (images.ndim != 5 or images.shape[1] != 3 or labels.shape != images[:, :1].shape
            or len(images) == 0 or not ((labels == 0) | (labels == 1)).all()):
        raise ValueError("Need three co-registered channels and binary labels")
    with torch.no_grad():
        probability = torch.cat([teacher(x).sigmoid() for x in images.split(8)])
        if probability.shape != labels.shape or not torch.isfinite(probability).all():
            raise ValueError("Invalid teacher output")
        return .75 * labels.float() + .25 * probability


def student_predictions(model, t1):
    """Segment normalized T1 batches in z,y,x order and return x,y,z patches."""
    import torch
    if (t1.ndim != 5 or t1.shape[1] != 1 or len(t1) == 0 or not torch.isfinite(t1).all()):
        raise ValueError("Expected a finite T1-only batch")
    model.eval()
    with torch.inference_mode():
        probs = torch.cat([model(chunk).sigmoid().cpu() for chunk in t1.split(8)])
    return np.stack([largest_sides(x[0].numpy().T) for x in probs])


def study_student(state):
    """Load a trained single-channel model with the training-only reference."""
    import nibabel as nib
    model = segmenter(contrasts=1)
    model.load_state_dict(state["state"])
    ref = state["reference"].cpu().numpy()
    if ref.shape != SHAPE or not np.isfinite(ref).all() or np.ptp(ref) <= 0:
        raise ValueError("Invalid reference volume")
    image = nib.Nifti1Image(ref, state["affine"].cpu().numpy())
    require_grid(image)
    return model.eval(), image


def resample_registered_t1(reference, anatomical, ref_to_t1):
    """Reuse an already fitted reference-to-anatomical RAS map on the same two images."""
    import nibabel as nib
    import SimpleITK as sitk

    from .dwi import _sitk_native
    from .nigral_alignment import _volume
    from .nigral_sampling import _rigid

    fixed = _sitk_native(_volume(reference), reference.affine)
    moving = _sitk_native(_volume(anatomical), anatomical.affine)
    flip = np.diag([-1., -1., 1., 1.])
    lps = flip @ _rigid(ref_to_t1) @ flip
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(lps[:3, :3].ravel().tolist())
    transform.SetTranslation(lps[:3, 3].tolist())
    aligned = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.)
    return nib.Nifti1Image(sitk.GetArrayFromImage(aligned).T, reference.affine)


def aligned_prediction(model, reference, anatomical, *, ref_to_t1=None):
    """Fit a rigid T1 transform and segment on the training grid, using no DWI features."""
    import torch
    from .nigral_alignment import rigid_alignment

    require_grid(reference)
    if ref_to_t1 is None:
        aligned, ref_to_t1 = rigid_alignment(reference, anatomical)
    else:
        aligned = resample_registered_t1(reference, anatomical, ref_to_t1)
    central = np.s_[60:240, 60:240, 8:52]
    x = np.asarray(reference.dataobj)[central]
    y = scaled_t1(aligned)[central]
    similarity = float(np.corrcoef(x.flatten(), y.flatten())[0, 1])
    if not np.isfinite(similarity) or similarity < .40:
        raise ValueError("Poor central T1 agreement")
    patch = normalized_patch(aligned, reference.affine)
    tensor = torch.from_numpy(patch.T.copy())[None, None].to(next(model.parameters()).device)
    return student_predictions(model, tensor)[0], ref_to_t1, similarity
