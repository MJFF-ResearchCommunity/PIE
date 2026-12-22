"""Common inputs, independent estimators and quality diagnostics for repeat DWI."""
import numpy as np

from .diffusion_repeats import bilateral_fraction, check_gradients
from .freewater_qc import fit_multishell_checked
from .freewater_scanners import signal_prediction
from .nigral_reference import fixed_volume
from .nigral_sampling import interior_mask
from .robust_water import fit_acquisition_water, fit_robust_water, water_design
from .water_signal import calibrate_baselines, InsufficientBaseline, magnitude_response
from .water_tensor import fit_log_tensor_water, local_fraction_sd, MIN_EIGENVALUE

CALIBRATED = ("control", "weaker")
BENCHMARKS = ("linear", "dipy", "cholesky")
METHODS = CALIBRATED + BENCHMARKS


def _record(fit, *, external=False):
    f = np.asarray(fit["f"], float)
    valid = fit["physical"] & np.isfinite(f) & (f >= 0.) & (f <= 1.)
    eligible = valid & (fit["raw_min_eigenvalue"] > MIN_EIGENVALUE) if external else valid
    return dict(f=np.where(eligible, f, np.nan), status_ok=valid, valid=eligible,
                returned=np.isfinite(f), minimum=fit["raw_min_eigenvalue"])


def fit_common(signal, bvals, bvecs, *, gain=None, sigma=None, benchmark=True):
    """Fit identical raw rows with a common shell limit and method-specific calibration.

    Supply neither calibration input to mark the two calibrated methods
    unavailable. DIPY uses a process-local diagnostic hook. Use processes,
    not concurrent optimizer calls in the same interpreter.
    """
    y = np.asarray(signal, float)
    if y.ndim != 2 or not len(y):
        raise ValueError("Expected signal rows")
    b, v = check_gradients((1, 1, 1, y.shape[1]), bvals, bvecs)
    if (gain is None) != (sigma is None):
        raise ValueError("Supply both calibration inputs or neither")
    keep, _, design, water = water_design(b, v)
    args = y, b, v
    result = {}
    if gain is not None:
        opts = dict(gain=gain, sigma=sigma)
        base = fit_acquisition_water(*args, **opts)
        updated = fit_log_tensor_water(*args, shape_strength=.5, **opts)
        result["control"] = dict(_record(base), negative=base["reason"] == "tensor")
        sd = local_fraction_sd(updated, b, v, **opts)
        prediction = magnitude_response(signal_prediction(updated, design, water)
                                        * np.asarray(gain)[keep], sigma)[0]
        valid = updated["physical"]
        errors = np.full(len(y), np.nan)
        errors[valid] = (np.sqrt(np.mean((prediction[valid] - y[valid][:, keep])**2, axis=1))
                         / y[valid][:, b == 0].mean(axis=1))
        result["weaker"] = dict(_record(updated), local_sd=sd, residual=errors)
    if benchmark:
        result["linear"] = _record(fit_robust_water(*args, loss="linear"))
        for name in ("dipy", "cholesky"):
            fitted = fit_multishell_checked(*args, constrained=name == "cholesky")
            result[name] = _record(fitted, external=True)
    return result


def summarize_fits(fits, sides, selected):
    """Never renormalize the eligibility denominator after fitting."""
    use, side = np.asarray(selected), np.asarray(sides)
    if use.dtype != bool or use.ndim != 1 or side.shape != use.shape:
        raise ValueError("Expected a boolean anatomical selection per row")
    result = {}
    for name, fit in fits.items():
        region = bilateral_fraction(fit["f"][use], fit["valid"][use], side[use])
        result[name] = dict(region, returned=int(fit["returned"][use].sum()),
                            checked=int(fit["status_ok"][use].sum()),
                            eligible=int(fit["valid"][use].sum()))
    return result


def spatial_selections(indices, side, affine, shape, counts):
    """Derive fixed and interior subsets in precisely the order of the measured rows."""
    coords, side = np.asarray(indices), np.asarray(side)
    if (coords.shape != (len(side), 3) or coords.dtype.kind not in "iu"
            or not np.isin(side, (1, 2)).all() or len(counts) != len(coords)
            or np.any(coords < 0) or np.any(coords >= shape)):
        raise ValueError("Inconsistent posterior samples")
    labels = np.zeros(shape, np.int16)
    labels[tuple(coords.T)] = 100 + side
    if not np.array_equal(coords, np.argwhere(labels)):
        raise ValueError("Occupancy and row order must follow the native mask")
    subset = fixed_volume(labels, counts, affine, volume_mm3=96.)
    return dict(full=np.ones(len(side), bool), interior=interior_mask(counts),
                fixed=subset[tuple(coords.T)] > 0)


def score_visit(y, b, v, sides, references, schedule, *, masks=None, withhold=False, benchmark=True,
                frame_indices=None):
    """Fit once per physical region and use the same estimates for every nested mask."""
    y, schedule = np.asarray(y), np.asarray(schedule)
    if y.ndim != 2 or not len(y) or np.shape(sides) != (len(y),):
        raise ValueError("One hemisphere assignment per row required")
    b, v = check_gradients((1, 1, 1, y.shape[1]), b, v)
    # Keep true acquisition times when preprocessing only a subset of shells.
    if schedule.ndim != 1:
        raise ValueError("Expected a single acquisition timeline")
    frames = np.flatnonzero(schedule != 250) if frame_indices is None else np.asarray(frame_indices)
    if (frames.shape != b.shape or frames.dtype.kind not in "iu"
            or (frames < 0).any() or (frames >= len(schedule)).any()
            or (frames[1:] <= frames[:-1]).any() or not np.array_equal(schedule[frames], b)
            or not np.array_equal(frames[b == 0], np.flatnonzero(schedule == 0))):
        raise ValueError("Original timeline changed")
    train = (b != 1000.) if withhold else np.ones(len(b), bool)
    if withhold and train.all():
        raise ValueError("Requested held-out shell is absent")
    try:
        calibration = calibrate_baselines(references, schedule)
    except InsufficientBaseline as exc:
        calibration, issue = None, str(exc)
    else:
        issue = ""
    opts = {} if calibration is None else dict(
        gain=calibration.gain[frames][train], sigma=calibration.sigma)
    fits = fit_common(y[:, train], b[train], v[:, train], benchmark=benchmark, **opts)
    if masks is None:
        masks = {"full": np.ones(len(y), bool)}
    arms = {k: summarize_fits(fits, sides, use) for k, use in masks.items()}
    base = y[:, b == 0].astype(float)
    base = base[np.isfinite(base).all(axis=1) & (base > 0).all(axis=1)]
    quality = dict(cv=None, relative_noise=None, residual=None, uncertain=None)
    if len(base):
        quality["cv"] = float(np.median(base.std(axis=1, ddof=1) / base.mean(axis=1)))
        if calibration is not None:
            quality["relative_noise"] = float(calibration.sigma / np.median(base.mean(axis=1)))
    signals = {}
    if "weaker" in fits:
        updated = fits["weaker"]
        valid = updated["valid"]
        if valid.any():
            quality.update(residual=float(np.median(updated["residual"][valid])),
                           uncertain=float(np.mean(updated["local_sd"][valid] > .10)))
        signals = dict(f=updated["f"], control=fits["control"]["f"],
                       negative=fits["control"]["negative"], sd=updated["local_sd"])
    return dict(arms=arms, issue=issue, qc=quality), signals
