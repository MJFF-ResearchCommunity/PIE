"""Local design sensitivity of the two-compartment model at known parameters."""
import numpy as np

from .diffusion_repeats import check_gradients
from .robust_water import _jacobian


def fraction_sensitivity(bvals, bvecs, tissue, fraction, *, relative_sd):
    """Estimate local precision under iid additive noise at unit baseline signal.

    Tissue is a symmetric 3 by 3 tensor in mm²/s. Project the free-water
    derivative off the amplitude and six tissue derivatives. This is an
    ideal-model design comparison, independent of observed outcomes. It
    includes every supplied direction, even outside the estimator's b range.
    """
    b = np.asarray(bvals, float)
    if b.ndim != 1:
        raise ValueError("Expected one-dimensional b values")
    b, v = check_gradients((1, 1, 1, len(b)), b, bvecs)
    d = np.asarray(tissue, float)
    if (d.shape != (3, 3) or not np.isfinite(d).all() or not np.allclose(d, d.T, atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(d).min() <= 0 or not 0 < fraction < 1
            or not 0 < relative_sd < np.inf or np.any((b > 0) & (b <= 50))):
        raise ValueError("Expected physical interior parameters and true baselines")
    unit = v.copy()
    unit[:, b > 0] /= np.linalg.norm(unit[:, b > 0], axis=0)
    x, y, z = unit
    design = np.column_stack([x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z]) * b[:, None] / 1000.
    p = np.r_[1., fraction, np.diag(d)*1000., d[np.triu_indices(3, 1)]*1000.]
    jac = _jacobian(p, design, np.exp(-.003 * b))
    if np.linalg.matrix_rank(jac) != 8:
        raise ValueError("Fraction not locally identifiable under this model")
    nuisance = np.delete(jac, 1, axis=1)
    target = jac[:, 1]
    projection = nuisance @ np.linalg.lstsq(nuisance, target, rcond=None)[0]
    length = np.linalg.norm(target - projection)
    return dict(independent_norm_ratio=float(length / np.linalg.norm(target)),
                local_sd=float(relative_sd / length), observations=len(b))
