"""Signal, fit and agreement diagnostics on fixed anatomical samples."""
import numpy as np
from scipy.stats import spearmanr

from .diffusion_repeats import bilateral_fraction, check_gradients
from .freewater_scanners import signal_prediction
from .nigral_agreement import _median
from .robust_water import water_design
from .water_acquisition import _predict
from .water_pairs import SEED, compare_measurements
from .water_signal import calibrate_baselines, magnitude_response
from .water_tensor import fit_log_tensor_water, local_fraction_sd


def _median_finite(x):
    values = np.asarray(x, float)
    good = np.isfinite(values)
    return float(np.median(values[good])) if good.any() else None


def signal_profile(signal, bvals, level, *, low, high):
    """Summarize measured shell means relative to each voxel's own mean b0."""
    y, b = np.asarray(signal, float), np.asarray(bvals, float)
    if (y.ndim != 2 or not len(y) or b.shape != (y.shape[1],) or not np.isfinite(b).all()
            or (b == 0).sum() < 2 or not np.isfinite(level) or level <= 0
            or not 0 < low < high or not all((b == shell).any() for shell in (low, high))):
        raise ValueError("Need repeated references and two observed shells")
    selected = y[:, (b == 0) | (b == low) | (b == high)]
    good = (np.isfinite(selected) & (selected > 0)).all(1)
    base = y[good][:, b == 0]
    center = base.mean(axis=1)
    return dict(total=len(y), unusable=int((~good).sum()), b0=_median_finite(center/level),
                cv=_median_finite(base.std(axis=1, ddof=1)/center),
                low=_median_finite(y[good][:, b == low].mean(1)/center),
                high=_median_finite(y[good][:, b == high].mean(1)/center))


def reference_level(references):
    x = np.asarray(references, float)
    if x.ndim != 2 or not len(x) or x.shape[1] < 2:
        raise ValueError("Missing calibration voxels")
    ok = (np.isfinite(x) & (x > 0)).all(1)
    if not ok.any():
        raise ValueError("No positive reference")
    return float(np.median(x[ok].mean(1)))


def regional_fit(y, schedule, indices, v, side, references, *, noise_ratio=None, hold=None):
    """Evaluate the weaker tensor on ordered acquisition frames, preserving missing fits.

    Only the designated test shell is used to score withheld prediction.
    The optional noise ratio controls a paired sensitivity experiment.
    """
    y, schedule, idx = np.asarray(y, float), np.asarray(schedule, float), np.asarray(indices)
    if (y.ndim != 2 or not len(y) or schedule.ndim != 1 or idx.shape != (y.shape[1],)
            or idx.dtype.kind not in "iu" or (idx < 0).any() or (idx >= len(schedule)).any()
            or (idx[1:] <= idx[:-1]).any() or np.shape(side) != (len(y),)):
        raise ValueError("Invalid ordered acquisition")
    b, v = check_gradients((1, 1, 1, len(idx)), schedule[idx], v)
    if not np.array_equal(idx[b == 0], np.flatnonzero(schedule == 0)):
        raise ValueError("Baseline indices changed")
    held = np.zeros(len(b), bool)
    if hold is not None:
        if not np.isscalar(hold) or not 50 < hold <= 2050 or not (b == hold).any():
            raise ValueError("Expected a measured target shell")
        held = b == hold
    cal = calibrate_baselines(references, schedule)
    level = reference_level(references)
    sigma = cal.sigma
    if noise_ratio is not None:
        if not np.isscalar(noise_ratio) or not np.isfinite(noise_ratio) or noise_ratio < 0:
            raise ValueError("Invalid relative noise")
        sigma = float(noise_ratio * level)
    gain = cal.gain[idx]
    train = ~held
    opts = dict(gain=gain[train], sigma=sigma)
    fit = fit_log_tensor_water(y[:, train], b[train], v[:, train], shape_strength=.5, **opts)
    sd = local_fraction_sd(fit, b[train], v[:, train], **opts)
    valid = fit["physical"]
    f = np.where(valid, fit["f"], np.nan)
    region = bilateral_fraction(f, valid, side)
    base = y[:, b == 0].mean(1)
    keep, _, design, water = water_design(b[train], v[:, train])
    expected = magnitude_response(signal_prediction(fit, design, water)*gain[train][keep], sigma)[0]
    residual = np.sqrt(np.mean((expected[valid]-y[valid][:, train][:, keep])**2, 1))/base[valid]
    score = None
    if held.any():
        predicted = _predict(fit, b[held], v[:, held], gain[held], sigma)
        use = valid & np.isfinite(y[:, held]).all(1) & np.isfinite(predicted).all(1)
        score = _median_finite(np.sqrt(np.mean((predicted[use]-y[use][:, held])**2, 1))/base[use])
    qc = dict(relative_noise=float(sigma/level), gain_change=float(abs(cal.gain[-1]/cal.gain[0]-1)),
              residual=_median_finite(residual), uncertain=float((sd[valid] > .1).mean()) if valid.any() else None,
              withheld=score)
    return region, qc, f


def influence(values):
    """Paired endpoint and the sensitivity to deleting each person, without modifying the test."""
    pairs = np.asarray(values, float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 3:
        raise ValueError("Require a series of at least three paired measurements")
    report = compare_measurements(pairs, pairs)
    diff = np.diff(pairs, axis=1).ravel()*100
    finite = np.isfinite(diff)
    absolute = np.abs(diff[finite])
    leave = [_median(np.delete(absolute, j), SEED) for j in range(len(absolute))]
    report.pop("change_pp")
    report.update(positive=int(np.sum(diff > 0)), negative=int(np.sum(diff < 0)),
                  signed=_median(diff, SEED), largest=float(absolute.max()) if len(absolute) else None,
                  largest_share=float(absolute.max()/absolute.sum()) if absolute.sum() else None)
    if len(absolute) >= 3:
        report["median_range"] = [fn(z["median"] for z in leave) for fn in (min, max)]
        report["upper_range"] = [fn(z["ci"][1] for z in leave) for fn in (min, max)]
    return report


def rank_sensitivity(x, y):
    """Descriptive Spearman coefficient with complete-case, leave-one-out stability."""
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("One pair of measurements required per participant")
    use = np.isfinite(a) & np.isfinite(b)
    a, b = a[use], b[use]

    def rho(p, q):
        if len(p) >= 3 and np.ptp(p) and np.ptp(q):
            return float(spearmanr(p, q).statistic)
        return None

    full = rho(a, b)
    omitted = [rho(np.delete(a, i), np.delete(b, i)) for i in range(len(a))]
    obs = [t for t in omitted if t is not None]
    maximum = np.flatnonzero(b == np.max(b)) if len(b) else []
    return dict(n=len(a), rho=full, leave_range=[min(obs), max(obs)] if obs else None,
                leave_available=len(obs), same_sign=sum(t*full > 0 for t in obs) if full else 0,
                worst_also_highest=bool(a[maximum[0]] == np.max(a)) if len(maximum) == 1 and full is not None else None)

def matched_signal_change(first, second, transform, *, low=700, high=1200):
    """Separate change in level relative to b0 from change in high/low ratio.

    Both scans contain native coordinates, affine, side, per-voxel signal y
    and the b vector for those columns. Compare matched observations without
    reference to fitted fractions. Returned differences are in log units.
    """
    from .water_geometry import mutual_voxels

    if not 0 < low < high:
        raise ValueError("Require ordered nonzero shells")
    grids = [(s["coords"], s["affine"], s["side"]) for s in (first, second)]
    positions, _ = mutual_voxels(*grids, transform)
    signals = []
    for scan, index in zip((first, second), positions.T, strict=True):
        y, b = np.asarray(scan["y"], float), np.asarray(scan["b"], float)
        if (y.ndim != 2 or y.shape != (len(scan["coords"]), len(b)) or b.ndim != 1
                or not np.isfinite(b).all() or not all((b == k).any() for k in (0, low, high))):
            raise ValueError("Missing or inconsistent diffusion contrasts")
        signals.append(np.stack([y[index][:, b == k].mean(1) for k in (0, low, high)], axis=1))
    side = np.asarray(first["side"])[positions[:, 0]]
    observed = np.stack(signals)
    valid = np.all(np.isfinite(observed) & (observed > 0), axis=(0, 2))
    totals = [int((side == k).sum()) for k in (1, 2)]
    counts = [int(((side == k) & valid).sum()) for k in (1, 2)]
    output = dict(total=totals, valid=counts, level=None, ratio=None, low=None, high=None)
    if any(n < max(3, .8*m) for n, m in zip(counts, totals, strict=True)):
        return output
    change = np.diff(np.log(observed[:, valid]), axis=0)[0]
    a, b = (change[:, j]-change[:, 0] for j in (1, 2))
    for key, delta in (("low", a), ("high", b), ("level", (a+b)*.5), ("ratio", b-a)):
        output[key] = float(np.mean([np.median(delta[side[valid] == k]) for k in (1, 2)]))
    return output
