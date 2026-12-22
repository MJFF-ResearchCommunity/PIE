"""Angular frame discrimination with measured motion and controlled posterior sources."""
import numpy as np
from scipy.spatial.transform import Rotation

from .coordinate_transfer import axis_distances
from .directional_quality import centered_products
from .dwi_pose import _rotations, mean_pose
from .diffusion_trace import rigid_angle

ANGLES = (0, 5, 15, 25)


def head_rotation(degrees):
    """Map anatomy to scanner RAS by an active rotation around the superior axis."""
    if not np.isscalar(degrees) or not np.isfinite(degrees):
        raise ValueError("A finite angle is required")
    return Rotation.from_euler("z", degrees, degrees=True).as_matrix()


def anatomy_axes(scanner, lps_poses):
    """Convert per-frame fixed-to-moving LPS poses to inverse rotations of RAS gradients."""
    poses = _rotations(lps_poses)
    x = np.asarray(scanner, float)
    if x.shape != (3, len(poses)) or not np.isfinite(x).all():
        raise ValueError("Need one motion transform per scanner direction")
    d = np.diag([-1., -1., 1.])
    return np.einsum("nji,jn->in", d @ poses @ d, x)


def separated_design(scanner, anatomy):
    """Compare predictions under the same known unit tensor in both frames."""
    if len(scanner) != 2 or len(anatomy) != 2:
        raise ValueError("Require exactly two acquisitions")
    axes = np.random.default_rng(20261227).normal(size=(1000, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    tensors = np.sqrt(1.5)*(axes[:, :, None]*axes[:, None, :]-np.eye(3)/3.)
    x = np.vstack([centered_products(g) for g in scanner])
    result = {}
    for angle in ANGLES:
        g = [anatomy[0], head_rotation(angle).T @ anatomy[1]]
        h = np.vstack([centered_products(v) for v in g])
        ref = h @ tensors.reshape(-1, 9).T
        rms = np.linalg.norm((h-x) @ tensors.reshape(-1, 9).T, axis=0)/np.linalg.norm(ref, axis=0)
        result[str(angle)] = dict(relative_rms=np.percentile(rms, [10, 50, 90]).tolist(),
                                  head_axis_median=float(np.median(axis_distances(*g))))
    return dict(common=len(x)//2, scanner_axis_median=float(np.median(axis_distances(*scanner))),
                poses=result)


def held_seconds(poses):
    """Require a run-relative 15 degree displacement, then check two-degree stability."""
    p = _rotations(poses)
    if len(p) < 5:
        raise ValueError("Missing reference interval")
    ref = mean_pose(p[:5])
    valid = [rigid_angle(ref.T @ r) >= 15. for r in p]
    longest, stable = 0, 0
    for i, start in enumerate(p):
        aligned = True
        for j in range(i, len(p)):
            if not valid[j]:
                break
            longest = max(longest, j-i+1)
            aligned = aligned and rigid_angle(start.T @ p[j]) <= 2.
            if aligned:
                stable = max(stable, j-i+1)
    return dict(displaced=longest, stable=stable)


def frame_similarity(first, second, pose):
    """Compare two regional coefficient matrices in their respective scanner frames."""
    a, b = (np.asarray(c, float).reshape(3, 3) for c in (first, second))
    r = _rotations([pose])[0]
    if not np.isfinite([a, b]).all():
        raise ValueError("Nonfinite signal coefficients")
    strength = np.linalg.norm(a)*np.linalg.norm(b)
    if strength <= 1.e-15:
        return dict(strength=0., anatomy=0., scanner=0.)
    return dict(strength=float(strength), anatomy=float(np.sum(a*(r.T @ b @ r))/strength),
                scanner=float(np.sum(a*b)/strength))


def classify_pair(sides):
    """Both sides contribute even when one is weak."""
    if len(sides) != 2:
        raise ValueError("Bilateral results required")
    if any("failure" in x for x in sides):
        return "missing"
    strength, a, s = (np.mean([x[key] for x in sides]) for key in ("strength", "anatomy", "scanner"))
    if not np.isfinite([strength, a, s]).all():
        raise ValueError("Invalid paired similarities")
    if strength < .0016 or max(a, s) < .5 or abs(a-s) < .02:
        return "unresolved"
    return "anatomy" if a > s else "scanner"
