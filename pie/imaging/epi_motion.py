"""Static susceptibility and volume motion correction on a measured EPI grid.

Research path for raw data. The first forward b0 defines the reference. An
off-resonance field fixed in scanner space is an approximation. This model
does not estimate eddy currents, within-volume motion or slice outliers.
"""
from dataclasses import dataclass

from nibabel.affines import apply_affine
import numpy as np
from scipy.ndimage import map_coordinates

from .diffusion_repeats import check_gradients
from .dwi import _register_volume, _sitk_native, rotate_bvec
from .dwi_acquisition import pe_row
from .nigral_sampling import _affine, _rigid
from .water_geometry import image_correlation


@dataclass(frozen=True)
class StaticField:
    """Voxel shifts and local intensity compensation on the original grid."""
    affine: np.ndarray
    axis: int
    shift: np.ndarray
    jacobian: np.ndarray

    @classmethod
    def from_hz(cls, hz, affine, metadata):
        """Convert Hz to a voxel displacement along the FSL phase axis.

        Use the FSL storage convention for the phase row. Do not infer a
        readout time or phase direction from image appearance.
        """
        grid = _affine(affine)
        axes = grid[:3, :3]
        basis = axes / np.linalg.norm(axes, axis=0)
        if not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-5, rtol=0):
            raise ValueError("Require orthogonal axes")
        field = np.asarray(hz, np.float32)
        row = pe_row(metadata)
        if field.ndim != 3 or min(field.shape) < 3 or not np.isfinite(field).all():
            raise ValueError("Expected a finite scalar field in Hz")
        axis = int(np.argmax(abs(row[:3])))
        sign = -1 if axis == 0 and np.linalg.det(axes) > 0 else 1
        shift = field * np.float32(sign * row[axis] * row[3])
        jac = 1. + np.gradient(shift, axis=axis)
        if not np.isfinite(jac).all():
            raise ValueError("Invalid phase derivative")
        return cls(grid.copy(), axis, shift, jac)

    def sample(self, raw, *, fixed_to_moving=None):
        """Pull from the original frame once, with a Jacobian and support flag.

        For a physical target x the raw coordinate is D(R(x)), where R is the
        rigid pose and D adds phase displacement at the moving location.
        A fold or out-of-grid sample never contributes a valid measurement.
        """
        y = np.asarray(raw, np.float32)
        if y.shape != self.shift.shape or not np.isfinite(y).all():
            raise ValueError("Invalid native volume")
        grid = np.indices(y.shape, dtype=np.float32)
        if fixed_to_moving is None:
            shift, jac = self.shift, self.jacobian
        else:
            # Conjugate only the displacement. A solve on the full transform
            # introduces signed round-off at zero on oblique grid boundaries.
            delta = _rigid(fixed_to_moving) - np.eye(4)
            matrix = np.eye(4) + np.linalg.solve(self.affine, delta @ self.affine)
            grid = (matrix[:3, :3].astype(np.float32) @ grid.reshape(3, -1)
                    + matrix[:3, 3:4].astype(np.float32)).reshape(grid.shape)
            shift = map_coordinates(self.shift, grid, order=1, mode="constant")
            jac = map_coordinates(self.jacobian, grid, order=1, mode="constant")
        grid[self.axis] += shift
        valid = jac > 0
        for index, length in zip(grid, y.shape, strict=True):
            valid &= (index >= 0) & (index <= length-1)
        values = map_coordinates(y, grid, order=1, mode="constant") * jac
        values[~valid] = 0
        return values, valid


def volume_motion(ref, provisional, affine):
    """Get a fixed-to-moving map in physical RAS and the rotation for PIE's FSL adapter."""
    if (np.shape(ref) != np.shape(provisional) or np.ndim(ref) != 3
            or any(not np.isfinite(a).all() or np.ptp(a) == 0 for a in (ref, provisional))):
        raise ValueError("Motion estimation requires two informative volumes")
    tx = _register_volume(_sitk_native(ref, affine), _sitk_native(provisional, affine))
    transform = np.eye(4)
    rotation = np.array(tx.GetMatrix()).reshape(3, 3)
    transform[:3, :3] = rotation
    transform[:3, 3] = tx.TransformPoint((0., 0., 0.))
    flip = np.diag([-1., -1., 1., 1.])
    return _rigid(flip @ transform @ flip), rotation


def correct_static_series(image, bvals, bvecs, field, *, raw_is_uncorrected, last_b0_check, mask):
    """Compare field-only and single-interpolation composed series on identical raw frames.

    Require an independent application of the measured field on the final
    b0 and compare before registering any volume. Return both common support
    masks and each fixed-to-moving pose. Use the returned gradients directly.
    """
    if raw_is_uncorrected is not True or not isinstance(field, StaticField):
        raise ValueError("Require original data and a measured static field")
    b, v = check_gradients(image.shape, bvals, bvecs)
    if (image.shape[:3] != field.shift.shape or b[0] != 0 or (b == 0).sum() < 2
            or not np.any(b > 50) or np.any((b > 0) & (b <= 50))
            or not np.allclose(image.affine, field.affine, atol=1.e-4, rtol=0)):
        raise ValueError("Misaligned field, missing b0s or incorrect frame order")
    last, _ = field.sample(image.dataobj[..., np.flatnonzero(b == 0)[-1]])
    check = image_correlation(last, last_b0_check, mask)
    if check < .99:
        raise ValueError("Field does not reproduce the forward reference")
    poses = np.repeat(np.eye(4)[None], len(b), axis=0)
    rotated = np.zeros_like(v)
    static = np.empty(image.shape, np.float32, order="F")
    composed = np.empty_like(static)
    valid = np.ones(field.shift.shape, bool)
    for i in range(len(b)):
        raw = np.asarray(image.dataobj[..., i])
        current, support = field.sample(raw)
        static[..., i] = current
        if i == 0:
            composed[..., 0] = current
            field_support = support.copy()
        else:
            poses[i], rotation = volume_motion(static[..., 0], current, field.affine)
            composed[..., i], support = field.sample(raw, fixed_to_moving=poses[i])
            if b[i] > 0:
                rotated[:, i] = rotate_bvec(v[:, i], field.affine, rotation)
        valid &= support
    check_gradients(image.shape, b, rotated)
    return dict(field=static, composed=composed, rotated=rotated, poses=poses,
                field_support=field_support, composed_support=valid, agreement=check)


def motion_summary(transforms, points_mm):
    """Mean displacement across fixed landmarks and maximum rotation from the reference."""
    points = np.asarray(points_mm, float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or len(transforms) < 2):
        raise ValueError("Need physical points and repeated transforms")
    changes, degrees = [], []
    for matrix in transforms:
        tx = _rigid(matrix)
        changes.append(np.mean(np.linalg.norm(apply_affine(tx, points) - points, axis=1)))
        degrees.append(np.rad2deg(np.arccos(np.clip((np.trace(tx[:3, :3])-1)/2, -1., 1.))))
    return dict(displacement_mm=float(np.mean(changes)), maximum_mm=float(max(changes)),
                rotation_deg=float(max(degrees)))


def common_baseline_cv(images, mask, support, *, minimum=.99):
    """Use one shared evaluation region. Never substitute zeros for unavailable data."""
    roi, shared = np.asarray(mask), np.asarray(support)
    if (roi.ndim != 3 or roi.dtype != bool or shared.dtype != bool or shared.shape != roi.shape
            or not roi.any() or not 0 < minimum <= 1 or len(images) < 2):
        raise ValueError("Need matching binary masks and at least two series")
    values = {}
    keep = shared[roi].copy()
    lengths = set()
    for name, img in images.items():
        if np.ndim(img) != 4 or img.shape[:3] != roi.shape or img.shape[3] < 2:
            raise ValueError("Expected co-registered baseline stacks")
        x = np.asarray(img)[roi].astype(float)
        lengths.add(x.shape[1])
        keep &= np.isfinite(x).all(1) & (x.mean(1) > 0)
        values[name] = x
    if len(lengths) != 1:
        raise ValueError("Mismatched frame counts")
    available = float(keep.mean())
    result = dict(coverage=available, cv=dict.fromkeys(images))
    if available >= minimum:
        for name, x in values.items():
            z = x[keep]
            result["cv"][name] = float(np.median(z.std(axis=1, ddof=1) / z.mean(1)))
    return result
