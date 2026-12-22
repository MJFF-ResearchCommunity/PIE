"""Acquisition-level probes on retained native-grid measurement neighborhoods."""
import numpy as np

from .directional_phantom import dispersion_record, rank_agreement
from .directional_quality import shell_quality
from .directional_training import SEED, compare_quality
from .multitissue_experiment import MultitissueComparison
from .posterior_map import posterior_map


def injection_test(y, v, planes, baseline, info, key):
    """Perturb separate copies. Never feed an injected signal to water fitting."""
    rng = np.random.default_rng([SEED, 30, *key])
    column, noisy = rng.choice(y.shape[1], size=2, replace=False)
    j = rng.integers(len(info.planes))
    x = np.array(y, dtype=float, copy=True)
    x[planes == info.planes[j], column] *= .4
    loss = shell_quality(x, v, planes, baseline=baseline)
    delta = np.sqrt(8.)*np.median(info.dispersion)*baseline
    x = np.array(y, dtype=float, copy=True)
    x[:, noisy] += rng.normal(0., delta, len(y))
    after = shell_quality(x, v, planes, baseline=baseline)

    def top(d):
        return bool(np.count_nonzero(d >= d[noisy]) <= int(np.ceil(.1*len(d))))

    return dict(dropout=bool(loss.flagged[j, column]), before_dropout=bool(info.flagged[j, column]),
                noisy=top(after.dispersion), before_noisy=top(info.dispersion))


def analyze_visit(sample, panel, index, motion):
    """Analyze each hemisphere independently and only then compare dispersion."""
    if not bool(sample["covered"]) or not np.isfinite(motion) or motion < 0:
        raise ValueError("Unexpected coverage or motion record")
    b, v = sample["b"], sample["v"]
    shells = np.unique(b[b > 50])
    if not np.array_equal(shells, (500, 1500) if panel == 0 else (1000, 2000)):
        raise ValueError("Changed acquisition")
    sides, scales = [], []
    for side in (0, 1):
        region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
        idx = region.voxels(sample["grid"], sample["shape"])
        if not np.array_equal(idx, sample[f"indices{side}"]):
            raise ValueError("Mismatched coordinates")
        planes = idx[:, 2]
        y = sample[f"signal{side}"]
        model = MultitissueComparison(region, idx, sample["grid"], b, v, float(sample["echo"]))
        key = (panel, index, side)
        fit = compare_quality(model, y, planes, key, disrupt=True)
        base = float(np.median(y[:, b == 0]))
        scores, spread = {}, {}
        for name, shell in zip(("low", "high"), shells, strict=True):
            keep = b == shell
            info = shell_quality(y[:, keep], v[:, keep], planes, baseline=base)
            values = dispersion_record(info, v[:, keep], seed=[SEED, 31, *key, int(shell)])
            values.update(injection_test(y[:, keep], v[:, keep], planes, base, info, (*key, int(shell))))
            scores[name] = values
            spread[name] = info.dispersion
        sides.append(dict(**fit, quality=scores))
        scales.append(spread)
    agreement = {k: rank_agreement(scales[0][k], scales[1][k]) for k in ("low", "high")}
    return dict(sides=sides, agreement=agreement, motion=float(motion))
