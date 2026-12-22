"""Cross-fitted separation of a directional neighbor from a small MRI region.

The anatomical input is a three-column mixture design (target, ipsilateral
remainder, surroundings). A fourth component is inferred locally from the
training frames only. It is a signal component, not a named tract label.
"""
from dataclasses import dataclass

import numpy as np

from .regional_joint import _measurements, profile_anatomy
from .regional_signal import UnresolvedRegion, _proportions, tissue_weights


@dataclass(frozen=True)
class DirectionalContrast:
    scores: np.ndarray
    waveform: np.ndarray
    low: float
    high: float
    strength: float

    def project(self, training):
        """Remove the rank-one spectral direction for anatomical fitting only."""
        y = np.asarray(training, float)
        if (y.shape != (len(self.scores), len(self.waveform)) or not np.isfinite(y).all()):
            raise ValueError("Training measurements differ in shape or are nonfinite")
        return y - np.outer(y @ self.waveform, self.waveform)

    def split(self, fractions):
        """Partition only the available outside mass into two latent tissues.

        Scores are linear in the training measurements. Centering on the
        outside low percentile preserves linear mixing since rows sum to one.
        The choice of sign only permutes the two nuisance columns.
        """
        x = _proportions(fractions)
        if x.shape != (len(self.scores), 3):
            raise ValueError("Need three fractions per training voxel")
        z = (self.scores-self.low)/(self.high-self.low)
        anchors = np.argsort(-x[:, :2], axis=0, kind="stable")[:8]
        interior = z[anchors].mean(0)
        high = np.clip(z-x[:, :2] @ interior, 0., x[:, 2])
        return np.column_stack([x[:, :2], x[:, 2]-high, high])


def directional_contrast(training, bvals, outside, *, noise_sd):
    """Estimate a neighboring waveform. Return (None, strength) if unsupported.

    The singular-value screen is a working signal-to-noise rule. It is not a
    calibrated significance level. Outside is a vector of prior probabilities.
    """
    r, b = np.asarray(outside, float), np.asarray(bvals, float)
    if r.ndim != 1 or not np.isfinite(r).all() or np.any((r < 0) | (r > 1)):
        raise ValueError("Invalid outside probabilities")
    y = _measurements(training, len(r), noise_sd)
    if (b.shape != (y.shape[1],) or not np.isfinite(b).all() or (b < 0).any()
            or ((b > 5) & (b <= 50)).any() or not (b <= 5).any()):
        raise ValueError("Training frames need baselines and unambiguous shells")
    mask = r >= .95
    if mask.sum() < 24:
        raise UnresolvedRegion("outside_support")
    shell = np.rint(b/100.)
    groups = np.unique(shell[b > 50])
    if len(groups) < 2 or any((shell == k).sum() < 2 for k in groups):
        raise ValueError("Need at least two directions in each of two training shells")
    blocks = []
    for k in groups:
        part = y[:, shell == k]
        blocks.append(part-part.mean(1, keepdims=True))
    angular = np.concatenate(blocks, axis=1)
    external = angular[mask]
    residual = external-external.mean(0)
    _, singular, right = np.linalg.svd(residual, full_matrices=False)
    strength = float(singular[0]/(noise_sd*np.sqrt(residual.shape).sum()))
    if strength <= 1.25:
        return None, strength
    score = angular @ right[0]
    low, high = np.quantile(score[mask], [.05, .95])
    centered = score[mask]-score[mask].mean()
    waveform = centered @ (y[mask]-y[mask].mean(0))
    length = np.linalg.norm(waveform)
    if not np.isfinite(length) or length <= 0 or high-low <= 1.e-8*noise_sd:
        raise UnresolvedRegion("contrast_span")
    return DirectionalContrast(score, waveform/length, float(low), float(high), strength), strength


@dataclass(frozen=True)
class TissueSignal:
    """One regional reading per frame with fold-specific fit diagnostics."""
    signal: np.ndarray
    noise_sd: float
    adjustments: np.ndarray
    strengths: np.ndarray
    limits: int
    weights: np.ndarray
    selected: tuple = ()

    @property
    def active(self):
        if self.selected:
            return sum(self.selected)
        return int(np.count_nonzero(self.strengths > 1.25))


def shell_folds(bvals):
    """Return complementary test indices, alternating within each nominal shell."""
    b = np.asarray(bvals, float)
    if (b.ndim != 1 or not np.isfinite(b).all() or np.any((b < 0) | (b > 2050))
            or np.any((b > 5) & (b <= 50)) or (b <= 5).sum() < 3):
        raise ValueError("Expected at least three baselines and unambiguous shells")
    order = np.argsort(np.rint(b/100.), kind="stable")
    return order[::2], order[1::2]


def multitissue_signal(prior, data, bvals, *, move=True, noise_sd=None, quality=None):
    """Extract the target signal with or without the joint anatomical update.

    Supply a fixed positive noise SD in signal units for a simulation. With
    None, the working scale is estimated separately from the training b0s.
    An optional quality rule receives only training observations and their
    frame indices. Its weights affect localization only.
    """
    fractions = _proportions(prior.base)
    if type(move) is not bool or fractions.shape[1] != 3:
        raise ValueError("Expected three anatomical fractions and a Boolean movement option")
    b = np.asarray(bvals, float)
    folds = shell_folds(b)
    y = _measurements(data, len(fractions), 1. if noise_sd is None else noise_sd)
    if y.shape[1] != len(b):
        raise ValueError("Signal and gradient counts differ")
    tissue_weights(fractions)
    out = np.empty(len(b))
    variance, limits = 0., 0
    shifts, strengths, weights, selected = [], [], [], []
    for test, train in (folds, folds[::-1]):
        training = y[:, train]
        sd = noise_sd
        if sd is None:
            sd = .035*float(np.median(training[:, b[train] <= 5]))
            if not np.isfinite(sd) or sd <= 0:
                raise UnresolvedRegion("scale")
        contrast, strength = directional_contrast(training, b[train], fractions[:, 2], noise_sd=sd)
        x, shift = fractions, np.zeros(4)
        use, amplitude = True, None
        if quality is not None:
            use, amplitude = quality.evaluate(training, train, fractions[:, 2])
            amplitude = np.asarray(amplitude, float)
            if (type(use) is not bool or amplitude.shape != train.shape
                    or not np.isfinite(amplitude).all() or np.any((amplitude <= 0) | (amplitude > 1))):
                raise ValueError("Invalid training quality decision")
        selected.append(contrast is not None and use)
        if selected[-1]:
            if move:
                projected = contrast.project(training)
                if amplitude is not None:
                    projected = projected*amplitude
                update = profile_anatomy(prior, projected, noise_sd=sd)
                x, shift = update.fractions, update.delta
                limits += int(update.limited)
            x = contrast.split(x)
        w = tissue_weights(x)
        out[test] = w @ y[:, test]
        weights.append(w)
        variance += len(test)*(np.linalg.norm(w)*sd)**2
        shifts.append(shift)
        strengths.append(strength)
    if not np.isfinite(out).all():
        raise UnresolvedRegion("nonfinite")
    return TissueSignal(out, float(np.sqrt(variance/len(b))), np.stack(shifts),
                        np.array(strengths), limits, np.stack(weights), tuple(selected))
