"""Cross-fitted spatial refinement and tissue separation for regional MRI research.

The prior callback maps physical sample points and a four-element correction
(dx, dy, dz in mm and fractional dilation) to integer region codes. Code zero
is the target. It must be independent of the observed diffusion measurements.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .regional_signal import UnresolvedRegion, _proportions, tissue_weights


@lru_cache(maxsize=1)
def _nodes():
    x = qmc.Halton(6, scramble=True, seed=2026122210).random(128)
    return x[:, :3]-.5, ndtri(x[:, 3:].clip(1.e-9, 1.-1.e-9))


def _probabilities(labels, count, shape):
    codes = np.asarray(labels)
    if (codes.shape != shape or codes.dtype.kind not in "ui" or
            np.any(codes < 0) or np.any(codes >= count)):
        raise ValueError("Incorrect label grid or codes")
    return np.column_stack([(codes == i).mean(1) for i in range(count)])


class AnatomicalPrior:
    """A spatial mixture design evaluated on physical voxel footprints."""

    def __init__(self, centers, axes, sampler, *, regions=4, blur=.45):
        p, a = np.asarray(centers, float), np.asarray(axes, float)
        if (p.ndim != 2 or not len(p) or p.shape[1] != 3 or not np.isfinite(p).all()
                or a.shape != (3, 3) or not np.isfinite(a).all() or abs(np.linalg.det(a)) < 1.e-8
                or not np.isscalar(blur) or not np.isfinite(blur) or blur < .12
                or type(regions) is not int or regions < 2 or not callable(sampler)):
            raise ValueError("Invalid physical prior")
        offsets, normals = _nodes()
        self.points = p[:, None, :]+offsets @ a.T+blur*normals
        self.sampler = sampler
        self.regions = regions
        self.base = self.evaluate(np.zeros(4))
        parts = []
        for unit, step in zip(np.eye(4), (.45, .45, .45, .05)):
            parts.append((self.evaluate(unit*step)-self.evaluate(-unit*step))/(2.*step))
        parts.append((self.evaluate(np.zeros(4), .12)-self.evaluate(np.zeros(4), -.12))/.24)
        self.slopes = np.stack(parts)

    def evaluate(self, correction, blur_delta=0.):
        delta = np.asarray(correction, float)
        if delta.shape != (4,) or not np.isfinite(delta).all() or delta[-1] <= -1.:
            raise ValueError("Invalid anatomical correction")
        points = self.points if not blur_delta else self.points+blur_delta*_nodes()[1]
        return _probabilities(self.sampler(points, delta), self.regions, points.shape[:2])


@dataclass(frozen=True)
class SpatialUpdate:
    fractions: np.ndarray
    delta: np.ndarray
    limited: bool
    responses: np.ndarray


@dataclass(frozen=True)
class RegionalSignal:
    signal: np.ndarray
    noise_sd: float
    adjustments: np.ndarray
    limits: int


def _measurements(values, rows, noise_sd):
    y = np.asarray(values, float)
    if (y.ndim != 2 or y.shape[0] != rows or y.shape[1] < 1 or not np.isfinite(y).all()
            or not np.isscalar(noise_sd) or not np.isfinite(noise_sd) or noise_sd <= 0):
        raise ValueError("Expected finite voxel-by-frame signals and positive noise SD")
    return y


def profile_anatomy(prior, training, *, noise_sd):
    """One damped variable-projection step. Use only the training encodings.

    Project out nuisance tissue responses from the derivative and residual.
    The zero-mean spatial prior regularizes even low-contrast observations.
    """
    x = _proportions(prior.base)
    y = _measurements(training, len(x), noise_sd)
    tissue_weights(x)
    inverse = np.linalg.pinv(x)
    response = inverse @ y
    residual = y-x @ response
    changes = prior.slopes[:4] @ response
    changes -= x @ (inverse @ changes)
    jac = changes.reshape(4, -1)
    prior_sd = np.array([.4, .4, .4, .04])
    system = jac @ jac.T+np.diag((noise_sd/prior_sd)**2)
    step = np.linalg.solve(system, jac @ residual.ravel())
    length = np.linalg.norm(step[:3])
    limited = length > 1.25 or abs(step[3]) > .10
    step[:3] /= max(1., length/1.25)
    step[3] = np.clip(step[3], -.10, .10)
    fractions = prior.evaluate(step)
    tissue_weights(fractions)
    return SpatialUpdate(fractions, step, bool(limited), np.linalg.pinv(fractions) @ y)


def joint_signal(prior, data, *, noise_sd, uncertain=False):
    """Train on alternate frames and extract the complementary frames.

    Report the root mean square expected SD across folds. It is a scale for
    interval calibration, not a calibrated interval by itself.
    """
    from .region_uncertainty import robust_weights

    y = _measurements(data, len(prior.base), noise_sd)
    if y.shape[1] < 2:
        raise ValueError("Need at least two frames")
    out = np.empty(y.shape[1])
    variance, shifts, limits = 0., [], 0
    for fold in range(2):
        test = np.arange(len(out)) % 2 == fold
        fit = profile_anatomy(prior, y[:, ~test], noise_sd=noise_sd)
        if uncertain:
            w, sd = robust_weights(fit.fractions, fit.responses, prior.slopes, noise_sd=noise_sd)
        else:
            w = tissue_weights(fit.fractions)
            sd = np.linalg.norm(w)*noise_sd
        out[test] = w @ y[:, test]
        variance += test.sum()*sd**2
        shifts.append(fit.delta)
        limits += int(fit.limited)
    if not np.isfinite(out).all():
        raise UnresolvedRegion("nonfinite")
    return RegionalSignal(out, float(np.sqrt(variance/len(out))), np.stack(shifts), limits)
