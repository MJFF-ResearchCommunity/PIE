"""Subject-specific whole nigra segmentation on a fixed multimodal study grid.

Inputs must already be co-registered. This research module does not infer
orientation, register raw acquisitions, or provide a diagnostic score.
"""
import numpy as np
from scipy import ndimage

SHAPE = (300, 300, 70)
CROP = (slice(110, 190), slice(126, 174), slice(15, 31))
PATCH = tuple(s.stop - s.start for s in CROP)
# Native LAS indices increase toward the anatomical left.
SIDES = (("right", 11), ("left", 12))


def require_grid(image, like=None):
    import nibabel as nib

    a = image.affine
    if (image.shape != SHAPE or not np.isfinite(a).all()
            or nib.aff2axcodes(a) != ("L", "A", "S")
            or not np.allclose(a[:3, :3], np.diag([-2/3, 2/3, 2.]), rtol=0., atol=1e-3)
            or (like is not None and not np.allclose(a, like, rtol=0., atol=1e-4))):
        raise ValueError("Expected co-registered LAS challenge grid")


def normalized_patch(image, affine):
    """Normalize a single channel, independently per acquisition."""
    require_grid(image, affine)
    x = np.asarray(image.dataobj[CROP], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite image patch")
    low, center, high = np.percentile(x, [10, 50, 90])
    if not high > low:
        raise ValueError("No intensity contrast")
    return np.clip((x - center)/(high - low), -4., 4.).astype(np.float32)


def largest_sides(probability):
    """Keep one component per half on the cropped native grid."""
    p = np.asarray(probability)
    if p.shape != PATCH or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability patch")
    labels = np.zeros(PATCH, np.uint8)
    for half, (_, code) in zip(np.array_split(np.arange(PATCH[0]), 2), SIDES):
        components, n = ndimage.label(p[half] >= .5, structure=np.ones((3,)*3))
        if n:
            selected = 1 + np.argmax(np.bincount(components.ravel())[1:])
            labels[half] = np.where(components == selected, code, 0)
    return labels


def side_metrics(predicted_indices, manual_indices, affine):
    """Whole-region agreement and containment of the posterior subset."""
    from nibabel.affines import apply_affine

    p, q = [np.asarray(x) for x in (predicted_indices, manual_indices)]
    for indices in (p, q):
        if (indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iu"
                or np.any(indices < 0) or np.any(indices >= SHAPE)
                or len(np.unique(indices, axis=0)) != len(indices)):
            raise ValueError("Expected unique in-grid voxel indices")
    if not len(q):
        raise ValueError("Empty reference")
    if not len(p):
        return dict(dice=0., mm=None, containment=0., present=False)
    coords = apply_affine(affine, p)
    posterior = coords[:, 1] < np.median(coords[:, 1])
    if not posterior.any():
        return dict(dice=0., mm=None, containment=0., present=False)
    hit = np.isin(np.ravel_multi_index(p.T, SHAPE), np.ravel_multi_index(q.T, SHAPE))
    distance = np.linalg.norm(coords.mean(0) - apply_affine(affine, q).mean(0))
    return dict(dice=float(2 * hit.sum() / (len(p) + len(q))), mm=float(distance),
                containment=float(hit[posterior].mean()), present=True)


def compare_manual(patch, manual, affine):
    """Manual indices are deliberately taken from the entire image."""
    require_grid(manual, affine)
    array = np.asarray(manual.dataobj)
    if (patch.shape != PATCH or not np.isin(patch, [0, 11, 12]).all()
            or not np.isfinite(array).all() or not np.array_equal(array, np.rint(array))):
        raise ValueError("Invalid labels")
    sides = {}
    origin = np.array([s.start for s in CROP])
    centers = []
    for name, code in SIDES:
        q = np.argwhere(array == code)
        sides[name] = side_metrics(np.argwhere(patch == code) + origin, q, affine)
        centers.append(q[:, 0].mean())
    if centers[0] >= centers[1]:
        raise ValueError("Reference laterality mismatch")
    return sides


def segmenter(contrasts=3):
    """Create a two-level anisotropic U-Net. Input order is batch, contrast, z, y, x."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    if type(contrasts) is not int or contrasts not in (1, 3):
        raise ValueError("Expected one T1 or three multimodal channels")

    def block(a, b):
        return nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False),
                             nn.GroupNorm(4, b), nn.SiLU(),
                             nn.Conv3d(b, b, 3, padding=1, bias=False),
                             nn.GroupNorm(4, b), nn.SiLU())

    class NigraNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fine = block(contrasts + 3, 12)
            self.mid = block(12, 24)
            self.deep = block(24, 48)
            self.up_mid = block(72, 24)
            self.up_fine = block(36, 12)
            self.final = nn.Conv3d(12, 1, 1)
            axes = [torch.linspace(-1., 1., s) for s in PATCH[::-1]]
            coords = torch.stack(torch.meshgrid(*axes, indexing="ij"))
            self.register_buffer("position", coords[None], persistent=False)

        def forward(self, x):
            if x.ndim != 5 or tuple(x.shape[1:]) != (contrasts, *PATCH[::-1]):
                raise ValueError("Unexpected multicontrast input")
            def up(low, skip):
                enlarged = F.interpolate(low, size=skip.shape[-3:], mode="trilinear",
                                         align_corners=False)
                return torch.cat([enlarged, skip], dim=1)
            fine = self.fine(torch.cat([x, self.position.expand(len(x), -1, -1, -1, -1)], 1))
            mid = self.mid(F.max_pool3d(fine, (1, 2, 2)))
            low = self.deep(F.max_pool3d(mid, 2))
            return self.final(self.up_fine(up(self.up_mid(up(low, mid)), fine)))

    return NigraNet()


def training_loss(logits, target):
    """Equal case weight for soft Dice, with additional voxel cross entropy."""
    from torch.nn import functional as F
    if logits.shape != target.shape or logits.ndim != 5:
        raise ValueError("Expected matched batches")
    logits = logits.float()
    estimated = logits.sigmoid().flatten(1)
    truth = target.float().flatten(1)
    dice = (2*(estimated * truth).sum(1) + 1)/(estimated.sum(1) + truth.sum(1) + 1)
    return 1 - dice.mean() + F.binary_cross_entropy_with_logits(
        logits, target.float(), pos_weight=logits.new_tensor(2.))
