"""Does angular contrast generalize between diffusion strengths?"""
from dataclasses import asdict, dataclass

import numpy as np

from .anatomical_evidence import estimate
from .directional_quality import centered_products, _planes
from .directional_training import DirectionalRule
from .multitissue import shell_folds
from .regional_signal import UnresolvedRegion


@dataclass(frozen=True)
class ShellPrediction:
    """Squared prediction losses for log signal after spatial centering."""
    zero: float
    unchanged: float
    scaled: float
    clipped: int
    samples: int

    @property
    def preferred(self):
        return self.scaled < min(self.zero, self.unchanged)

    @property
    def advantage(self):
        return (self.unchanged-self.scaled)/self.zero if self.zero > 0 else None


def predict_low_shell(training, bvals, vectors, planes, outside):
    """Predict low-shell angular log contrasts from high-shell data only.

    Inputs use nominal b-values and frame-aligned 3 by N unit vectors.
    A scaled preference is consistent with several mechanisms, including
    acquisition effects that also scale with diffusion weighting.
    """
    y, b, v, r = (np.asarray(x, float) for x in (training, bvals, vectors, outside))
    if (y.ndim != 2 or b.shape != (y.shape[1],) or v.shape != (3, len(b))
            or r.shape != (len(y),) or not all(np.isfinite(a).all() for a in (y, b, v, r))
            or np.any((r < 0) | (r > 1)) or np.any(b < 0) or not (b <= 5).any()
            or np.any((b > 5) & (b <= 50))):
        raise ValueError("Invalid b-values, directions, outside mass or measurements")
    shells = np.unique(b[b > 50])
    if len(shells) != 2:
        raise ValueError("Need exactly two nominal diffusion shells")
    mask = r >= .95
    ref = np.median(y[mask][:, b <= 5], axis=1)
    if len(ref) < 24 or np.any(ref <= 0):
        raise UnresolvedRegion("outside_support")
    _, groups = _planes(planes, len(y))
    ids = groups[mask]
    scaled_signal = y[mask]/ref[:, None]

    def contrasts(shell):
        take = b == shell
        design = centered_products(v[:, take])
        data = scaled_signal[:, take]
        log_y = np.log(np.maximum(data, .02))
        for i in np.unique(ids):
            log_y[ids == i] -= log_y[ids == i].mean(axis=0)
        log_y -= log_y.mean(1, keepdims=True)
        return design, log_y, int((data < .02).sum())

    low, observed, a = contrasts(shells[0])
    high, train, h = contrasts(shells[1])
    coef = np.linalg.solve(high.T @ high+.25*np.eye(9), high.T @ train.T)
    prediction = (low @ coef).T

    def loss(scale):
        return float(np.sum(np.square(observed-scale*prediction)))

    return ShellPrediction(loss(0.), loss(1.), loss(shells[0]/shells[1]),
                           a+h, observed.size+train.size)


def shell_predictions(model, data, planes, key, *, prior_evidence=None):
    """Score each half separately, optionally requiring exact prior evidence."""
    folds = []
    rule = DirectionalRule(model.b, model.v, planes, key)
    outside = model.prior.base[:, 2]
    if prior_evidence is not None and len(prior_evidence) != 2:
        raise ValueError("Need two previous training records")
    for j, indices in enumerate(reversed(shell_folds(model.b))):
        training = np.asarray(data, float)[:, indices]
        evidence = rule.test(training, indices, outside)
        if prior_evidence is not None:
            item = prior_evidence[j]
            if (item["skill"], item["p"], item["supported"]) != (
                    evidence.skill, evidence.pvalue, evidence.supported):
                raise ValueError("High-shell evidence changed")
        result = predict_low_shell(training, model.b[indices], model.v[:, indices], planes, outside)
        folds.append(dict(**asdict(result), evidence=evidence.supported))
    return folds


def summarize_predictions(blocks, size):
    """Use one median per scene or participant for descriptive intervals."""
    if not blocks or any(len(block) != size for block in blocks):
        raise ValueError("Incomplete prediction challenge")
    evidence = preferred = accepted = clipped = samples = missing = 0
    medians = []
    for block in blocks:
        advantages = []
        for row in block:
            signal = row["evidence"]
            pred = ShellPrediction(**{k: v for k, v in row.items() if k != "evidence"})
            evidence += int(signal)
            preferred += int(pred.preferred)
            accepted += int(signal and pred.preferred)
            clipped += pred.clipped
            samples += pred.samples
            if pred.advantage is not None:
                advantages.append(pred.advantage)
            else:
                missing += 1
        if advantages:
            medians.append(np.median(advantages))
    return dict(total=len(blocks)*size, evidence=evidence, preferred=preferred,
                accepted=accepted, clipped=clipped, samples=samples,
                advantage=estimate(medians), missing=missing)
