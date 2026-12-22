"""Recover and verify per-frame rigid motion without resampling image intensities."""
from dataclasses import dataclass

import numpy as np


def rigid_angle(matrix):
    """Unsigned geodesic angle of a proper rotation in degrees."""
    r = np.asarray(matrix, float)
    if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1.e-6)
            or np.linalg.det(r) <= 0):
        raise ValueError("Expected a proper physical rotation")
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2, -1, 1))))


@dataclass(frozen=True)
class RigidFrame:
    """Fixed to moving, centered Euler transform in physical LPS mm."""
    matrix: list
    center: list
    displacement: list
    euler: list

    @classmethod
    def from_transform(cls, tx):
        matrix = np.array(tx.GetMatrix()).reshape(3, 3)
        rigid_angle(matrix)
        center, translation = list(tx.GetCenter()), list(tx.GetTranslation())
        euler = list(tx.GetParameters()[:3])
        if not np.isfinite([center, translation, euler]).all():
            raise ValueError("Invalid rigid motion transform")
        return cls(matrix.tolist(), center, translation, euler)

    @property
    def shift_mm(self):
        return float(np.linalg.norm(self.displacement))

    @property
    def angle_deg(self):
        return rigid_angle(self.matrix)


def recover_motion(image, retained, bvals, vectors, rotated, *, mean_translation, max_rotation,
                   progress=None):
    """Replay PIE's rigid-only fit against its frozen directions and summaries.

    Return transforms for every retained input, including baseline volumes.
    Translation is measured at the transform center, not framewise displacement.
    """
    from .dwi import _register_volume, _sitk_native, rotate_bvec

    b, v, saved = (np.asarray(a, float) for a in (bvals, vectors, rotated))
    idx = np.asarray(retained)
    if (image.ndim != 4 or b.ndim != 1 or idx.shape != b.shape or idx.dtype.kind not in "iu"
            or not (b <= 50).any() or not (b > 50).any() or v.shape != (3, len(b))
            or saved.shape != v.shape or np.any(idx[1:] <= idx[:-1]) or idx[0] < 0
            or idx[-1] >= image.shape[-1] or not np.isfinite(b).all() or np.any(b < 0)
            or not np.isfinite(v).all() or not np.isfinite(saved).all()
            or not np.isfinite([mean_translation, max_rotation]).all()):
        raise ValueError("Invalid motion reference inputs")
    a = image.affine

    def frame(i):
        volume = np.asarray(image.dataobj[..., int(i)], dtype=np.float32)
        if not np.isfinite(volume).all():
            raise ValueError("Nonfinite raw data")
        return volume

    base = np.stack([frame(k) for k in idx[b <= 50]], axis=0).mean(0)
    fixed = _sitk_native(base, a)
    trace, errors = [], []
    for j, i in enumerate(idx):
        tx = _register_volume(fixed, _sitk_native(frame(i), a))
        r = RigidFrame.from_transform(tx)
        g = rotate_bvec(v[:, j], a, tx.GetMatrix()) if b[j] > 50 else np.zeros(3)
        errors.append(float(np.max(np.abs(g-saved[:, j]))))
        if not np.isfinite(errors[-1]) or errors[-1] > 1.e-6:
            raise ValueError(f"Replayed gradient differs at retained index {j}: {errors[-1]:.4g}")
        trace.append(r)
        if progress:
            progress(j+1)
    trans = abs(np.mean([r.shift_mm for r in trace])-mean_translation)
    rot = abs(max(np.degrees(np.linalg.norm(r.euler)) for r in trace)-max_rotation)
    if not np.isfinite([trans, rot]).all() or max(trans, rot) > 1.e-5:
        raise ValueError("Replayed summary differs")
    return trace, dict(gradient=max(errors), translation=float(trans), euler=float(rot))
