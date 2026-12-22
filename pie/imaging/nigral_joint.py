"""Compare spatial estimators on a single native diffusion neighborhood."""
import numpy as np

from .diffusion_repeats import check_gradients
from .posterior_map import posterior_map
from .regional_joint import RegionalSignal, joint_signal
from .regional_relaxometry import fit_native_water
from .regional_signal import UnresolvedRegion, fixed_region_weights, tissue_weights
from .robust_water import water_design

ARMS = ("joint", "separate", "fixed")


def balanced_joint(prior, data, bvals, *, noise_sd):
    """Alternate frames inside each nominal shell. Restore acquisition order."""
    b = np.asarray(bvals, float)
    y = np.asarray(data, float)
    if (y.ndim != 2 or b.shape != (y.shape[1],) or not np.isfinite(b).all() or (b < 0).any()):
        raise ValueError("Frame and shell dimensions differ")
    order = np.argsort(np.rint(b/100), kind="stable")
    fit = joint_signal(prior, y[:, order], noise_sd=noise_sd)
    return RegionalSignal(fit.signal[np.argsort(order)], fit.noise_sd, fit.adjustments, fit.limits)


def failure(reason):
    return dict(fraction=None, reason=reason, offset=None, limits=0, boundary=False)


def unavailable(reason):
    return {arm: failure(reason) for arm in ARMS}


class RegionalComparison:
    """Cache only the physical design. Estimate all changes anew for each scan."""

    def __init__(self, region, indices, grid, bvals, bvecs, echo_ms):
        self.prior, centers, occupancy = region.design(indices, grid)
        check_gradients((1, 1, 1, len(bvals)), bvals, bvecs)
        if not water_design(bvals, bvecs)[0].all():
            raise ValueError("Discarding diffusion frames is not allowed")
        self.b, self.v, self.echo = bvals, bvecs, echo_ms
        self.weights = {}
        for name in ("separate", "fixed"):
            try:
                w = (tissue_weights(self.prior.base) if name == "separate"
                     else fixed_region_weights(centers, occupancy, grid))
            except UnresolvedRegion as exc:
                self.weights[name] = str(exc)
            else:
                self.weights[name] = w

    unavailable = staticmethod(unavailable)

    def measure_scan(self, data, scale):
        """Use the measured local b0 scale for the original control arms."""
        return self.measure(data, noise_sd=.035*scale)

    def measure(self, data, *, noise_sd):
        y = np.asarray(data, float)
        if y.shape != (len(self.prior.base), len(self.b)):
            raise ValueError("Unexpected signal shape")
        if not np.isfinite(y).all():
            return unavailable("signal")
        if not np.isscalar(noise_sd) or not np.isfinite(noise_sd) or noise_sd <= 0:
            raise ValueError("Expected a positive noise SD")
        results = {}
        for arm in ARMS:
            limits, offset = 0, np.zeros(3)
            if arm == "joint":
                try:
                    sample = balanced_joint(self.prior, y, self.b, noise_sd=noise_sd)
                except UnresolvedRegion as exc:
                    results[arm] = failure(str(exc))
                    continue
                signal, sd = sample.signal, sample.noise_sd
                limits = sample.limits
                offset = sample.adjustments[:, :3].mean(0)
            else:
                w = self.weights[arm]
                if isinstance(w, str):
                    results[arm] = failure(w)
                    continue
                signal, sd = w @ y, np.linalg.norm(w)*noise_sd
            fit, reason = fit_native_water(signal, self.b, self.v, echo_ms=self.echo, noise_sd=sd)
            results[arm] = dict(fraction=fit.fraction if fit else None, reason=reason, limits=limits,
                                boundary=fit.boundary if fit else False, offset=offset.tolist())
        return results


def measure_visit(sample, *, comparison=RegionalComparison):
    """Analyze one visit in isolation. Use baseline scale only for regularization."""
    if not bool(sample["covered"]):
        return [comparison.unavailable("coverage") for _ in range(2)]
    results = []
    for side in (0, 1):
        if f"failure{side}" in sample:
            results.append(comparison.unavailable(str(sample[f"failure{side}"])))
            continue
        b, v = sample["b"], sample["v"]
        region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
        idx = region.voxels(sample["grid"], sample["shape"])
        if not np.array_equal(idx, sample[f"indices{side}"]):
            raise ValueError("Native signal coordinates changed")
        data = sample[f"signal{side}"]
        scale = np.median(data[:, b == 0])
        if not np.isfinite(scale) or scale <= 0:
            results.append(comparison.unavailable("scale"))
            continue
        model = comparison(region, idx, sample["grid"], b, v, float(sample["echo"]))
        results.append(model.measure_scan(data, scale))
    return results


def adjustment_diagnostics(sample, expected):
    """Recompute both corrections separately, including physically rejected fits."""
    if measure_visit(sample) != expected:
        raise ValueError("Changed joint fit or controls")
    records = []
    for side, results in enumerate(expected):
        joint = results["joint"]
        if joint["offset"] is None:
            continue
        region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
        prior = region.design(sample[f"indices{side}"], sample["grid"])[0]
        data, b = sample[f"signal{side}"], sample["b"]
        fit = balanced_joint(prior, data, b, noise_sd=.035*np.median(data[:, b == 0]))
        d = fit.adjustments
        translation = np.linalg.norm(d[:, :3], axis=1) >= 1.25-1.e-10
        dilation = np.abs(d[:, 3]) >= .1-1.e-10
        if int((translation | dilation).sum()) != joint["limits"]:
            raise ValueError("Limit bookkeeping differs")
        value = joint["fraction"]
        records.append(dict(translation=int(translation.sum()), dilation=int(dilation.sum()),
                            either=fit.limits, separation=float(np.linalg.norm(d[0, :3]-d[1, :3])),
                            valid=int(value is not None), zero=int(value is not None and value <= 1.e-5),
                            one=int(value is not None and value >= 1.-1.e-5)))
    return records
