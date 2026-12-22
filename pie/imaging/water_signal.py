"""Research-only signal calibration from true baseline frames of one DWI acquisition."""
from dataclasses import dataclass

import numpy as np
from scipy.special import i0e, i1e, chdtri


class InsufficientBaseline(ValueError):
    """A scan cannot support the specified calibration."""


@dataclass(frozen=True)
class WaterCalibration:
    """Relative gain per acquired volume and effective SD in native signal units."""

    gain: np.ndarray
    sigma: float
    n_reference: int
    before_cv: float
    after_cv: float


def calibrate_baselines(references, bvals):
    """Estimate common log-linear drift and residual scale without looking at any DWI.

    Supply a voxel by true b0 matrix in acquisition order, from the eroded
    brain mask. The full b-value schedule is needed to preserve elapsed volume
    indices when directions are withheld. Constant frame spacing is assumed.
    The effective scale can include motion, physiology and reconstruction noise.
    """
    raw, b = np.asarray(references, float), np.asarray(bvals, float)
    if b.ndim != 1 or not np.isfinite(b).all() or (b < 0).any() or not np.any(b > 50):
        raise ValueError("Expected a diffusion schedule")
    frames = np.flatnonzero(b == 0)
    if raw.ndim != 2 or raw.shape[1] != len(frames):
        raise ValueError("Expected one column per true baseline")
    if len(frames) < 4 or np.ptp(frames) < .5 * (len(b) - 1):
        raise InsufficientBaseline("Inadequate temporal coverage")
    data = raw[(np.isfinite(raw) & (raw > 0)).all(1)]
    if len(data) < 1000:
        raise InsufficientBaseline("Too few calibration voxels")
    level = np.median(data / np.median(data, axis=1, keepdims=True), axis=0)
    t = frames - frames.mean()
    slope = np.dot(t, np.log(level)) / np.dot(t, t)
    gain = np.exp(slope * (np.arange(len(b)) - frames.mean()))
    if not np.isfinite(gain).all() or gain.min() < .75 or gain.max() > 1.25:
        raise InsufficientBaseline("Implausible baseline drift")
    g = gain[frames]
    residual = data - np.outer(data @ g / np.dot(g, g), g)
    # chdtri(df, .5) is the chi-square median. One amplitude per calibration voxel.
    sigma = np.median(np.linalg.norm(residual, axis=1)) / np.sqrt(chdtri(len(g) - 1, .5))
    if not np.isfinite(sigma):
        raise InsufficientBaseline("Nonfinite baseline scale")
    after = level / g
    return WaterCalibration(gain, float(sigma), len(data),
                            float(level.std(ddof=1) / level.mean()),
                            float(after.std(ddof=1) / after.mean()))


def magnitude_response(amplitude, sigma):
    """Rician expectation and derivative with respect to noiseless amplitude.

    Sigma is the per-quadrature SD. This is a mean response for squared-error
    fitting, not a Rician likelihood or an estimate of scanner noise alone.
    """
    a = np.asarray(amplitude, float)
    if not np.isscalar(sigma) or sigma < 0 or not np.isfinite(sigma) or np.any(a < 0):
        raise ValueError("Invalid magnitude or noise scale")
    if sigma == 0:
        return a, np.ones_like(a)
    # Avoid overflow and cancellation at very high amplitude / noise ratios.
    with np.errstate(over="ignore"):
        ratio = a / sigma
    x = np.minimum(ratio, 1.e5)
    z = .25 * x*x
    k = np.sqrt(np.pi / 2.)
    i0 = i0e(z)
    both = i0 + i1e(z)
    mean = k * sigma * (i0 + 2*z*both)
    derivative = .5 * k * x * both
    return (np.where(ratio > 1.e5, a, mean), np.where(ratio > 1.e5, 1., derivative))


def retime_fraction(fraction, te, tr, *, target=(.080, 5.), t1=(1.2, 4.), t2=(.07, 1.5)):
    """Sensitivity of the signal fraction to sequence timing under assumed relaxation.

    Times are in seconds, ordered tissue then free water. This algebra cannot
    infer the actual relaxation constants or the biological volume fraction.
    """
    f = float(fraction)
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    if (not 0 <= f <= 1 or t1.shape != (2,) or t2.shape != (2,)
            or not np.isfinite([*t1, *t2]).all() or min(*t1, *t2) <= 0):
        raise ValueError("Invalid fraction or relaxation parameters")

    def log_contrast(echo, repetition):
        if not np.isfinite([echo, repetition]).all() or not 0 <= echo < repetition:
            raise ValueError("Invalid acquisition timing")
        w = np.log(-np.expm1(-repetition / t1)) - echo / t2
        return w[1] - w[0]

    shift = log_contrast(*target) - log_contrast(te, tr)
    if f in (0., 1.):
        return f
    from scipy.special import expit, logit

    return float(expit(logit(f) + shift))
