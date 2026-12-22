"""Optional training-only checks for the multitissue diffusion model."""
from dataclasses import dataclass

import numpy as np

from .directional_quality import shell_quality, tissue_test
from .multitissue import multitissue_signal, shell_folds
from .nigral_joint import failure
from .regional_relaxometry import fit_native_water
from .regional_signal import UnresolvedRegion

SEED = 2026122250
METHODS = ("weighted", "evidence", "multitissue", "separate")


@dataclass(frozen=True)
class DirectionalRule:
    """Local angular evidence and optional attenuation for spatial fitting.

    The seed key is fixed independently of measured values. Reuse the same
    key for paired candidate and evidence-only comparisons.
    """
    bvals: np.ndarray
    vectors: np.ndarray
    planes: np.ndarray
    key: tuple
    weighted: bool = True

    def evaluate(self, training, indices, outside):
        if type(self.weighted) is not bool:
            raise ValueError("Invalid amplitude option")
        b = np.asarray(self.bvals, float)[indices]
        v = np.asarray(self.vectors, float)[:, indices]
        shells = np.rint(b/100.)
        baseline = training[:, b <= 5]
        test = self.test(training, indices, outside)
        weights = np.ones(len(indices))
        if self.weighted and test.supported:
            for k in np.unique(shells[b > 50]):
                mask = shells == k
                info = shell_quality(training[:, mask], v[:, mask], self.planes,
                                     baseline=float(np.median(baseline)))
                weights[mask] = info.weights()
        return test.supported, weights

    def test(self, training, indices, outside, *, disrupt=False):
        b = np.asarray(self.bvals, float)[indices]
        shell = np.rint(b/100.)
        top = shell == shell.max()
        v = np.asarray(self.vectors, float)[:, indices][:, top]
        key = [SEED, 10, *self.key, int(indices[0])]
        if disrupt:
            v = np.random.default_rng([*key, 1]).permutation(v, axis=1)
        ref = np.median(training[:, b <= 5], axis=1)
        return tissue_test(training[:, top], v, self.planes, outside, ref,
                           seed=[*key, 2+int(disrupt)])


def fold_evidence(model, data, planes, key, *, disrupt):
    """Report evidence independently of tensor validity and the strength rule."""
    rule = DirectionalRule(model.b, model.v, planes, key)
    output = []
    for train in reversed(shell_folds(model.b)):
        x = np.asarray(data, float)[:, train]
        r = model.prior.base[:, 2]
        observed = rule.test(x, train, r)
        result = dict(skill=observed.skill, p=observed.pvalue, supported=observed.supported)
        if disrupt:
            control = rule.test(x, train, r, disrupt=True)
            result.update(null=control.supported, null_skill=control.skill)
        output.append(result)
    return output


def compare_quality(model, data, planes, key, *, noise_sd=None, disrupt=False):
    """Add the two registered arms to a MultitissueComparison on the same data."""
    if noise_sd is None:
        # Preserve the input scalar precision used by the frozen control.
        scale = np.median(data[:, model.b <= 5])
        if not np.isfinite(scale) or scale <= 0:
            raise UnresolvedRegion("scale")
        orig = model.measure_scan(data, scale)
    else:
        orig = model.measure(data, noise_sd=noise_sd)
    fits = {}
    for name in METHODS[:2]:
        rule = DirectionalRule(model.b, model.v, planes, key, weighted=name == "weighted")
        try:
            m = multitissue_signal(model.prior, data, model.b, noise_sd=noise_sd, quality=rule)
        except UnresolvedRegion as exc:
            fits[name] = dict(failure(str(exc)), active=None)
            continue
        fit, reason = fit_native_water(m.signal, model.b, model.v, echo_ms=model.echo,
                                       noise_sd=m.noise_sd)
        fits[name] = dict(fraction=fit.fraction if fit else None, reason=reason,
                          boundary=fit.boundary if fit else False, limits=m.limits,
                          offset=m.adjustments[:, :3].mean(0).tolist(), active=m.active)
    evidence = fold_evidence(model, data, planes, key, disrupt=disrupt)
    return dict(arms={**orig, **fits}, evidence=evidence)
