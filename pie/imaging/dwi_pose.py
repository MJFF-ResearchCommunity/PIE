"""Motion in native DWI and timestamped tracker data, retaining unresolved frames."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .diffusion_trace import rigid_angle


def _rotations(values):
    r = np.asarray(values, dtype=float)
    if (r.ndim != 3 or not len(r) or r.shape[1:] != (3, 3) or not np.isfinite(r).all()
            or np.any(np.linalg.det(r) <= 0)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), rtol=0, atol=1.e-5)):
        raise ValueError("Expected proper rotations")
    # Permit rounding of recorded matrices to six decimal places.
    return Rotation.from_matrix(r).as_matrix()


def mean_pose(values):
    """Proper rotation minimizing the sum of squared matrix distances."""
    u, s, vt = np.linalg.svd(_rotations(values).mean(axis=0))
    if s[-1] < 1.e-8 or np.linalg.det(u @ vt) < 0:
        raise ValueError("Indeterminate mean pose")
    return u @ vt


def pose_span(values):
    """Largest geodesic separation in degrees, invariant to tracker frame choice."""
    q = Rotation.from_matrix(_rotations(values)).as_quat()
    least = min(np.abs(q[i:i+256] @ q.T).min() for i in range(0, len(q), 256))
    return float(np.degrees(2*np.arccos(np.clip(least, 0, 1))))


def second_means(times, matrices, *, start, seconds):
    """One rotation per covered second in a single synchronized clock window."""
    t, r = np.asarray(times, float), np.asarray(matrices, float)
    if (t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or r.shape != (len(t), 3, 3) or not np.isfinite(start)
            or not isinstance(seconds, int) or seconds <= 0):
        raise ValueError("Invalid clock or pose dimensions")
    out = []
    for begin in start + np.arange(seconds):
        lo, hi = np.searchsorted(t, [begin, begin+1])
        if hi-lo < 10 or t[hi-1]-t[lo] < .7-1.e-9:
            raise ValueError("Incomplete tracker coverage")
        out.append(mean_pose(r[lo:hi]))
    return np.stack(out)


def pose_summary(seconds, *, hold=5, tolerance=2., threshold=15.):
    """Separate excursions from sustained differences between disjoint intervals."""
    r = _rotations(seconds)
    if (not isinstance(hold, int) or hold < 1 or not 0 <= tolerance < threshold <= 180):
        raise ValueError("Invalid pose criteria")
    stable = []
    largest = None
    for i in range(len(r)-hold+1):
        window = r[i:i+hold]
        mean = mean_pose(window)
        if max(rigid_angle(mean.T @ row) for row in window) <= tolerance + 1.e-8:
            for j, other in stable:
                if i-j >= hold:
                    largest = max(largest or 0., rigid_angle(other.T @ mean))
            stable.append((i, mean))
    span = pose_span(r)
    return dict(span=span, peak=span >= threshold-1.e-8, stable_windows=len(stable),
                held_span=largest, held=largest is not None and largest >= threshold-1.e-8)


@dataclass(frozen=True)
class PoseEstimate:
    """Fixed-to-moving rotation in physical LPS and composition error in degrees."""
    rotation: np.ndarray | None
    cycle_degrees: float | None
    reason: str | None


def _refine(fixed, moving):
    import SimpleITK as sitk

    from .dwi import _register_volume

    tx = _register_volume(fixed, moving, sampling=.4, iterations=120)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(48)
    # Keep air and cropped edges from dominating small rotations.
    high = float(np.percentile(sitk.GetArrayViewFromImage(fixed), 99.5))
    reg.SetMetricFixedMask(fixed > .05*high)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=.5, minStep=.002,
                                                numberOfIterations=60, relaxationFactor=.5)
    # Scale rotations by a typical interior moment arm, in physical mm.
    radius = .2*min(n*s for n, s in zip(fixed.GetSize(), fixed.GetSpacing(), strict=True))
    reg.SetOptimizerScales([radius**2]*3 + [1.]*3)
    reg.SetInitialTransform(tx, inPlace=True)
    reg.Execute(fixed, moving)
    return np.asarray(tx.GetMatrix()).reshape(3, 3)


def estimate_pose(reference, volume, reference_affine, volume_affine, *, max_cycle=2.):
    """Rigid DWI pose proxy. Round-trip consistency alone cannot establish accuracy."""
    from .dwi import _sitk_native
    from .coordinate_transfer import fsl_to_ras

    if not 0 <= max_cycle <= 180:
        raise ValueError("Invalid cycle tolerance")
    images = []
    for data, affine in ((reference, reference_affine), (volume, volume_affine)):
        fsl_to_ras(np.eye(3), affine)  # require orthogonal physical image axes
        y = np.asarray(data, float)
        if y.ndim != 3 or min(y.shape) < 8 or not np.isfinite(y).all() or np.ptp(y) == 0:
            raise ValueError("Invalid registration volume")
        images.append(_sitk_native(y, np.asarray(affine, float)))
    try:
        f, b = (_refine(a, z)
                for a, z in (images, images[::-1]))
        rigid_angle(f)
        rigid_angle(b)
        error = rigid_angle(b @ f)
    except (RuntimeError, ValueError):
        return PoseEstimate(None, None, "registration")
    if error > max_cycle:
        return PoseEstimate(None, error, "cycle")
    return PoseEstimate(f, error, None)


def tracker_rotations(blocks, scalar_first):
    """Decode paired near-rigid matrix and scalar-first quaternion tracker exports.

    These are alternative representations of the same instrument reading.
    Return both and require agreement in the downstream measurement.
    """
    m, q = np.asarray(blocks, float), np.asarray(scalar_first, float)
    if (m.ndim != 3 or m.shape[1:] != (3, 3) or not len(m) or q.shape != (len(m), 4)
            or not np.isfinite(m).all() or not np.isfinite(q).all()):
        raise ValueError("Unpaired or nonfinite tracker exports")
    u, s, vt = np.linalg.svd(m)
    if (np.any(np.linalg.det(m) <= 0) or np.any(np.abs(s-1) > .02)
            or np.any(s[:, 0]/s[:, -1] > 1.005)):
        raise ValueError("Distorted or reflected tracker matrix")
    if np.any(np.abs(np.linalg.norm(q, axis=1)-1) > .02):
        raise ValueError("Invalid tracker quaternion norm")
    return u @ vt, Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
