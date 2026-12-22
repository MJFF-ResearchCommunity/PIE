"""Quantify variation of noise-only measurements in acquisition coordinates.

Scale each spatial template using *other* patches from the held-out acquisition.
A measurement in a target patch never calibrates its own noise prediction.
Values are in reconstruction units. Matching scans remains the caller's job.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from .dwi_noise import noise_profiles


def _positive(values, ndim=2):
    x = np.asarray(values)
    if x.ndim != ndim or np.iscomplexobj(x) or x.size == 0:
        raise ValueError("Invalid noise profile dimensions")
    x = x.astype(float, copy=False)
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Expected strictly positive finite scales")
    return x


def rank_correlation(x, y):
    """Return None when a ranking is undefined, including numerical ties."""
    x, y = (np.asarray(z, float) for z in (x, y))
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3 or not np.isfinite([x, y]).all():
        raise ValueError("Need paired finite readings")
    if any(np.ptp(a) <= 1.e-12*max(1., np.max(np.abs(a))) for a in (x, y)):
        return None
    return float(spearmanr(x, y).statistic)


def relative_sd(x):
    x = _positive(x, 1)
    if len(x) < 2:
        raise ValueError("Variation requires replicates")
    return float(x.std(ddof=1)/x.mean())


@dataclass(frozen=True)
class NoiseTemplate:
    """Patchwise geometric means fitted on other noise images."""
    log_scale: np.ndarray

    @classmethod
    def fit(cls, reference):
        y = _positive(reference)
        if len(y) < 2:
            raise ValueError("Require at least two reference maps")
        return cls(np.log(y).mean(0))

    def predict(self, observed, calibration):
        """Predict unobserved locations from a disjoint subset of patch scales.

        Only pass measurements for calibration, in native patch order.
        Returns one estimate for each False entry of the mask.
        """
        mask = np.asarray(calibration)
        x = _positive(observed, 1)
        ref = np.asarray(self.log_scale, float)
        if (mask.dtype != bool or mask.ndim != 1 or mask.shape != ref.shape
                or mask.all() or len(x) != mask.sum() or not np.isfinite(ref).all()):
            raise ValueError("Expected a proper calibration subset of the reference")
        gain = (np.log(x)-ref[mask]).mean()
        return _positive(np.exp(ref[~mask]+gain), 1)


def crossfit_profiles(profiles, groups):
    """Hold out a whole scan when fitting the template and a region for its gain."""
    y = _positive(profiles)
    groups = np.asarray(groups)
    if (groups.shape != (y.shape[1],) or groups.dtype.kind not in "biu"
            or len(np.unique(groups)) < 2):
        raise ValueError("Need at least two disjoint patch groups")
    frozen, adaptive = np.empty_like(y), np.empty_like(y)
    for i, row in enumerate(y):
        model = NoiseTemplate.fit(np.delete(y, i, axis=0))
        frozen[i] = np.exp(model.log_scale)
        for group in np.unique(groups):
            train = groups != group
            adaptive[i, ~train] = model.predict(row[train], train)
    return frozen, adaptive


def variance_components(profiles):
    """Balanced two-way sums of squares fractions in log scale, without causal labels."""
    log = np.log(_positive(profiles))
    centered = log-log.mean()
    row, col = centered.mean(1, keepdims=True), centered.mean(0, keepdims=True)
    residual = centered-row-col
    total = np.mean(centered**2)
    return {k: float(np.mean(v**2)/total) if total > 1.e-24 else None
            for k, v in (("acquisition", row), ("location", col), ("interaction_and_error", residual))}


def _prediction_errors(y, frozen, adaptive):
    """Score out-of-sample predictions with a common per-image denominator."""
    y, frozen, adaptive = (_positive(a) for a in (y, frozen, adaptive))
    if (y.shape != frozen.shape or y.shape != adaptive.shape):
        raise ValueError("Incompatible predictions")
    metrics, images = {}, []
    for name, estimate in (("frozen", frozen), ("adaptive", adaptive)):
        err = abs(estimate/y-1.)
        images.append(np.median(err, axis=1))
        metrics[name] = dict(median_error=float(np.median(err)),
                             median_map_error=float(np.median(images[-1])),
                             log_rmse=float(np.sqrt(np.mean(np.log(estimate/y)**2))))
    m0, m1 = (s["median_error"] for s in metrics.values())
    reduction = 1-m1/m0 if m0 > 1.e-12 else None
    improved = int(np.count_nonzero(images[1]+1.e-12 < images[0]))
    metrics.update(improved=improved, reduction=reduction)
    return metrics


def assess_predictions(y, frozen, adaptive, cv):
    """Apply the spatial study's decision to matched map predictions."""
    if not np.isfinite(cv) or cv < 0:
        raise ValueError("Invalid variation")
    metrics = _prediction_errors(y, frozen, adaptive)
    reduction = metrics["reduction"]
    metrics["passed"] = bool(cv >= .05 and reduction is not None and reduction >= .25
                             and metrics["improved"] >= .75*len(y)
                             and metrics["adaptive"]["median_error"] <= .1)
    return metrics


def measure_profiles(profiles):
    """Score all 27 locations and a second split withholding the full middle slab."""
    y = _positive(profiles)
    if len(y) < 6 or y.shape[1] != 27:
        raise ValueError("Use at least six maps on the same 3 by 3 by 3 grid")
    grid = np.indices((3, 3, 3)).reshape(3, -1)
    frozen, adaptive = crossfit_profiles(y, grid.sum(0) % 2)
    middle = grid[0] == 1
    _, slab = crossfit_profiles(y, middle)
    level = np.exp(np.log(y).mean(1))
    cv = relative_sd(level)
    scaled = y/level[:, None]
    rho = rank_correlation(np.median(scaled[::2], 0), np.median(scaled[1::2], 0))
    p10, median, p90 = np.percentile(level, [10, 50, 90])
    report = dict(maps=len(y), cv=cv, p10=float(p10), median=float(median), p90=float(p90),
                  ratio=float(p90/p10), odd=float(np.median(level[::2])), even=float(np.median(level[1::2])),
                  centered_rank=rho, variance=variance_components(y),
                  checker=assess_predictions(y, frozen, adaptive, cv),
                  slab=assess_predictions(y[:, middle], frozen[:, middle], slab[:, middle], cv))
    for method, est in (("frozen", frozen), ("adaptive", adaptive)):
        report["checker"][method]["center_error"] = float(np.median(abs(est[:, 13]/y[:, 13]-1.)))
    detail = dict(observed=y.tolist(), frozen=frozen.tolist(), adaptive=adaptive.tolist(),
                  slab=slab[:, middle].tolist(), level=level.tolist())
    return report, detail


def assess_rf_off(images, *, patch=(8, 8, 6)):
    """Analyze registered RF-off magnitudes, each frame a separate map, on one grid."""
    values = noise_profiles(images, rf_off=True, reference="moment", patch=patch)["rayleigh"]
    return measure_profiles(values)


def block_summary(values, sessions):
    """Summarize four measurements per session without treating blocks as people."""
    v = _positive(values, 1)
    s = np.asarray(sessions)
    if (s.shape != v.shape or s.dtype.kind not in 'iu' or len(np.unique(s)) < 2
            or not np.all(np.unique(s, return_counts=True)[1] == 4)):
        raise ValueError("Expected four ordered readings per session")
    blocks = np.stack([v[s == k] for k in np.unique(s)])
    mid = np.median(blocks, axis=1)
    return dict(sessions=len(mid), cv=relative_sd(v), session_cv=relative_sd(mid),
                within=float(np.median(np.ptp(blocks, axis=1)/mid)),
                by_position=np.median(blocks, 0).tolist(), first_to_last=float(np.median(blocks[:, -1]/blocks[:, 0]-1)))


def check_linkage(x, y, sessions):
    """Compare one proposed correspondence. A high association cannot authenticate it."""
    x, y = _positive(x, 1), _positive(y, 1)
    s = np.asarray(sessions)
    if x.shape != y.shape or s.shape != x.shape or s.dtype.kind not in 'iu':
        raise ValueError("Mismatched series or session identifiers")
    a, b = np.log(x), np.log(y)
    for group in np.unique(s):
        subset = s == group
        if subset.sum() < 2:
            raise ValueError("Need repeated acquisitions within session")
        a[subset] -= a[subset].mean()
        b[subset] -= b[subset].mean()
    return dict(overall=rank_correlation(x, y), within=rank_correlation(a, b))


def relative_signal(signal, noise):
    """Compute a dimensionless proxy invariant to common intensity scaling."""
    signal, noise = _positive(signal, 1), _positive(noise, 1)
    if signal.shape != noise.shape:
        raise ValueError("Need paired signal and noise")
    return _positive(signal/noise, 1)


def session_predictions(target, proxy, protocol):
    """Hold out each session, calibrating on matching protocol and block position.

    Pass session-by-position matrices with the same position order throughout.
    Each training cell has at least two other sessions. The reference estimate
    uses only the target values in that cell. The second estimate also uses a
    proxy measured on the new image, with no outcomes from the held session.
    """
    target, proxy = _positive(target), _positive(proxy)
    group = np.asarray(protocol)
    if (target.shape != proxy.shape or group.shape != (len(target),)
            or group.dtype.kind not in "iu" or np.min(np.unique(group, return_counts=True)[1]) < 3):
        raise ValueError("Need aligned data and at least three sessions per protocol")
    reference, calibrated = np.empty_like(target), np.empty_like(target)
    for i, code in enumerate(group):
        train = (group == code) & (np.arange(len(target)) != i)
        reference[i] = np.exp(np.mean(np.log(target[train]), axis=0))
        correction = np.mean(np.log(target[train])-np.log(proxy[train]), axis=0)
        calibrated[i] = np.exp(np.log(proxy[i])+correction)
    return _positive(reference), _positive(calibrated)


def evaluate_sessions(target, proxy, protocol):
    """Compare session-held relative errors and residual rank associations."""
    y = _positive(target)
    frozen, adaptive = session_predictions(y, proxy, protocol)
    scores = _prediction_errors(y, frozen, adaptive)
    sessions = np.repeat(np.arange(len(y)), y.shape[1])
    for key, prediction in (("frozen", frozen), ("adaptive", adaptive)):
        scores[key].update(check_linkage(prediction.ravel(), y.ravel(), sessions))
    scores["passed"] = bool(
        scores["reduction"] is not None and scores["reduction"] >= .25
        and scores["improved"] >= .75*len(y)
        and all(scores["adaptive"][k] is not None and scores["adaptive"][k] >= .70
                for k in ("overall", "within")))
    for name in ("frozen", "adaptive"):
        scores[name]["median_session_error"] = scores[name].pop("median_map_error")
    return scores, dict(frozen=frozen.tolist(), adaptive=adaptive.tolist())
