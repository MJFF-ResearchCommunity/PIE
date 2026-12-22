"""Tissue-aware super-resolution of regional signals across acquisition views."""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve

from .regional_joint import RegionalSignal, _measurements, profile_anatomy
from .regional_signal import UnresolvedRegion, _proportions, tissue_weights


class TissueReconstruction:
    """Reuse the fixed spatial solve across cross-fitted tissue designs.

    Model y = X beta + H r + error. Penalize only the squared norm of the
    residual image r. Estimate beta[0] + t.T r without materializing fitted
    images for all encodings. The supplied H uses the actual acquisition
    geometry. A shared X represents the stacked, view-specific fractions.
    """

    def __init__(self, operator, *, penalty=.012):
        h = sparse.csr_matrix(operator, dtype=float, copy=True)
        if (not np.isfinite(penalty) or penalty <= 0 or min(h.shape) < 1
                or not np.isfinite(h.data).all() or (h.data < 0).any()
                or not np.allclose(h.sum(1), 1., atol=1.e-8, rtol=0.)):
            raise ValueError("Require normalized measurement operator and positive penalty")
        gram = (h @ h.T).toarray()
        gram.flat[::len(gram)+1] += penalty
        self.operator = h
        self.factor = cho_factor(gram)

    def weights(self, fractions, target):
        x = _proportions(fractions)
        t = np.asarray(target, float)
        if (len(x), t.size) != self.operator.shape or t.ndim != 1:
            raise ValueError("Operator and priors must share geometry")
        _proportions(t[None, :])
        tissue_weights(x)
        rhs = np.column_stack([self.operator @ t, x])
        inv = cho_solve(self.factor, rhs)
        base, m = inv[:, 0], inv[:, 1:]
        goal = np.eye(x.shape[1])[0]
        correction = solve(x.T @ m, goal-x.T @ base, assume_a="pos")
        w = base+m @ correction
        if np.linalg.norm(w) > 1. or not np.allclose(w @ x, goal, rtol=0., atol=1.e-8):
            raise UnresolvedRegion("reconstruction_gain")
        return w


def paired_signals(priors, observations, restoration, footprint, *, noise_sd):
    """Return pooled separation and residual reconstruction on identical views.

    Each observation matrix must have the same physical encodings, already in
    common order. Each prior has its own view geometry. The footprint callback
    uses the mean training-only correction in the common reference frame.
    """
    if len(priors) != 2 or len(observations) != 2:
        raise ValueError("Two views required")
    data = [_measurements(y, len(p.base), noise_sd) for p, y in zip(priors, observations)]
    n = data[0].shape[1]
    if n < 2 or data[1].shape[1] != n:
        raise ValueError("Incompatible encodings")
    signals = np.empty((2, n))
    noise2 = np.zeros(2)
    shifts, limited = [], 0
    for fold in range(2):
        test = np.arange(n) % 2 == fold
        updates = [profile_anatomy(p, y[:, ~test], noise_sd=noise_sd)
                   for p, y in zip(priors, data)]
        shifts.extend(u.delta for u in updates)
        limited += sum(int(u.limited) for u in updates)
        x = np.vstack([u.fractions for u in updates])
        t = footprint(np.mean([u.delta for u in updates], axis=0))
        w = np.stack((tissue_weights(x), restoration.weights(x, t)))
        signals[:, test] = w @ np.vstack([y[:, test] for y in data])
        noise2 += test.sum()*noise_sd**2*(w*w).sum(1)
    return tuple(RegionalSignal(s, float(sd), np.stack(shifts), limited)
                 for s, sd in zip(signals, np.sqrt(noise2/n)))
