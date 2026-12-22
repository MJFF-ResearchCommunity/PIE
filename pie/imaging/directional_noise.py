"""Mechanistic stress tests for the PIE directional screen under changing noise."""
import numpy as np

from .multitissue import directional_contrast
from .acquisition_noise import _positive


def directional_noise_trials(scale, prediction, *, repeats=20, seed=20261222):
    """Change only the assumed noise SD across three readings of each trial.

    Both a tissue-related signal and a nuisance source may generate the same
    angular pattern. The returned detection rates cannot establish its origin.
    """
    scale, prediction = _positive(scale, 1), _positive(prediction, 1)
    if scale.shape != prediction.shape or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("Paired scales and a positive trial count are required")
    common = np.exp(np.mean(np.log(scale)))
    b = np.repeat([0., 500., 1500.], [4, 32, 32])
    mean = np.repeat([30., 21., 12.], [4, 32, 32])
    pattern = np.cos(2*np.pi*np.arange(32)/32)
    modulation = np.outer(np.repeat([-1., 1.], 32), np.r_[np.zeros(4), .45*pattern, .90*pattern])
    outside = np.ones(64)
    rng = np.random.default_rng(seed)
    decisions = np.empty((len(scale), repeats, 2, 3), bool)
    for i, sd in enumerate(scale/common):
        for j in range(repeats):
            real, imag = rng.normal(0., sd, size=(2, 64, len(mean)))
            for signal in (0, 1):
                y = np.hypot(mean+real+signal*modulation, imag)
                for k, assumed in enumerate((1., prediction[i]/common, sd)):
                    found, _ = directional_contrast(y, b, outside, noise_sd=assumed)
                    decisions[i, j, signal, k] = found is not None
    high = scale >= np.quantile(scale, .75)
    result = {}
    for subset, mask in (("all", np.ones(len(scale), bool)), ("high", high)):
        row = dict(trials=int(mask.sum())*repeats)
        for k, method in enumerate(("fixed", "adaptive", "known")):
            null, signal = decisions[mask, :, :, k].mean((0, 1))
            row[method] = dict(false_positive=float(null), signal=float(signal),
                               identical_artifact=float(signal), passes=bool(null <= .05 and signal >= .90))
        result[subset] = row
    same = result["all"]
    result["adaptive_pass"] = all(row["adaptive"]["passes"] for row in result.values())
    result["improvement"] = bool(result["adaptive_pass"]
                                 and same["adaptive"]["false_positive"] < same["fixed"]["false_positive"]
                                 and same["adaptive"]["signal"] >= same["fixed"]["signal"]-.02)
    records = dict(counts=decisions.sum(1).tolist(), high=high.tolist(), repeats=repeats)
    return result, records
