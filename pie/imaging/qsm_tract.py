"""Physical transfer of susceptibility-guided tract measurements for research."""
import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import affine_transform, map_coordinates

from .nigral_sampling import _affine
from .regional_signal import UnresolvedRegion
from .signal_map import angular_coefficients


def geometry(image, like=None):
    """Refuse contradictory NIfTI frames, missing units and unregistered grids."""
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Require millimeters")
    forms = [m for m in (image.get_qform(coded=True)[0], image.get_sform(coded=True)[0]) if m is not None]
    if (not forms or any(not np.allclose(_affine(m), image.affine, atol=.01, rtol=0.) for m in forms)
            or (like is not None and (image.shape[:3] != like.shape[:3]
                                      or not np.allclose(image.affine, like.affine, atol=.01, rtol=0.)))):
        raise ValueError("Contradictory physical grids")


def transfer_mask(mask, grid, shape, destination, shift=(0., 0., 0.)):
    """Nearest-neighbor transfer with a physical displacement in RAS mm."""
    a = np.asarray(mask)
    t = np.asarray(shift, float)
    if (a.ndim != 3 or a.dtype != bool or not a.any() or t.shape != (3,) or not np.isfinite(t).all()
            or len(shape) != 3 or min(shape) < 1):
        raise ValueError("Invalid physical mask or shift")
    target = _affine(destination).copy()
    target[:3, 3] -= t
    return affine_transform(a, np.linalg.solve(_affine(grid), target), output_shape=shape,
                            order=0, mode="grid-constant", cval=0, prefilter=False)


def qsm_values(qsm, grid, ijk, destination):
    coords = apply_affine(np.linalg.solve(_affine(grid), _affine(destination)), ijk)
    y = map_coordinates(np.asarray(qsm, float), coords.T, order=1, cval=np.nan, prefilter=False)
    if not np.isfinite(y).all():
        raise UnresolvedRegion("missing_qsm")
    return y


def robust_weights(values):
    y = np.asarray(values, float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite regional susceptibility")
    deviation = y-np.median(y)
    scale = 1.4826*np.median(abs(deviation))
    if scale <= 0:
        raise UnresolvedRegion("constant_susceptibility")
    weights = 1./(1.+(deviation/scale)**2)
    return weights/weights.sum()


def _cosine(a, b):
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    if denom < 1.e-12:
        raise UnresolvedRegion("zero_response")
    return float(np.clip(a @ b/denom, -1., 1.))


def tract_response(normalized, vectors, weights, reference=None):
    w, y = np.asarray(weights, float), np.asarray(normalized, float)
    if (y.ndim != 2 or w.shape != (len(y),) or np.any(w < 0) or not np.isclose(w.sum(), 1.)
            or not np.isfinite(y).all()):
        raise ValueError("Invalid signal or regional weights")
    regional = (w @ y)[None, :]
    full = angular_coefficients(regional, vectors)[0]
    a, b = [angular_coefficients(regional[:, i::2], vectors[:, i::2])[0] for i in (0, 1)]
    support = float(1./(w @ w))
    cosine = _cosine(a, b)
    score = dict(voxels=len(y), effective=support, odd_even=cosine, power=float(a @ b))
    ok = support >= 20 and cosine >= .8 and a @ b > 0.
    if reference is not None:
        agreement = _cosine(full, reference)
        error = float(np.linalg.norm(full-reference)/np.linalg.norm(reference))
        score.update(cosine=agreement, error=error)
        ok = ok and agreement >= .90 and error <= .25
    return dict(**score, passed=bool(ok)), full


def overlap(first, second, affine):
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape or a.dtype != bool or b.dtype != bool or a.ndim != 3:
        raise ValueError("Need aligned binary masks")
    if not a.any() or not b.any():
        raise UnresolvedRegion("empty_support")
    offset = _affine(affine)[:3, :3] @ (np.argwhere(a).mean(0)-np.argwhere(b).mean(0))
    return dict(dice=float(2*(a & b).sum()/(a.sum()+b.sum())), distance=float(np.linalg.norm(offset)))
