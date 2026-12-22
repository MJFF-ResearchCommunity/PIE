"""Opt-in calibration, physical coverage and out-of-sample water signal checks."""

import numpy as np

from .diffusion_repeats import bilateral_fraction, check_gradients
from .freewater_scanners import baseline_cv, signal_prediction
from .robust_water import fit_acquisition_water, fit_robust_water
from .water_signal import (
    InsufficientBaseline, calibrate_baselines, magnitude_response, retime_fraction,
)

MODEL_NAMES = ("linear", "drift", "noise", "combined")
TIMES = (.05, .07, .09)


def direction_split(bvals):
    """Every fifth direction within each fitted shell, separately from high b."""
    b = np.asarray(bvals, float)
    if b.ndim != 1 or not np.isfinite(b).all() or (b < 0).any() or ((b > 0) & (b <= 50)).any():
        raise ValueError("Expected true b0 references and measured diffusion weighting")
    high = b > 2050
    held = np.zeros(b.shape, bool)
    shell = np.rint(b / 100.) * 100.
    labels = np.unique(shell[(b > 0) & ~high])
    if len(labels) < 2:
        raise ValueError("Need at least two fitted shells")
    for level in labels:
        indices = np.flatnonzero((shell == level) & ~high)
        if len(indices) - len(indices) // 5 < 12:
            raise ValueError("Too few training directions")
        held[indices[4::5]] = True
    return held, high


def _predict(fit, b, v, gain, sigma):
    # Extrapolate to high b without allowing those data into the fit.
    x, y, z = v / np.linalg.norm(v, axis=0)
    design = np.column_stack([x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z]) * b[:, None] / 1000
    ideal = signal_prediction(fit, design, np.exp(-.003 * b))
    return magnitude_response(ideal * gain, sigma)[0]


def prediction_errors(signal, bvals, bvecs, calibration, control, candidate, *, high=False):
    """Common physical voxels only. Refit for interpolation, reuse low-shell fits for extrapolation."""
    y, b, v = np.asarray(signal, float), np.asarray(bvals, float), np.asarray(bvecs, float)
    held, extra = direction_split(b)
    if high:
        if not extra.any():
            return None
        held = extra
    else:
        train = ~held & ~extra
        inputs = y[:, train], b[train], v[:, train]
        control = fit_robust_water(*inputs, loss="linear")
        candidate = fit_acquisition_water(*inputs, gain=calibration.gain[train],
                                          sigma=calibration.sigma)
    ref = y[:, b == 0].mean(axis=1)
    common = (control["physical"] & candidate["physical"] & (ref > 0)
              & np.isfinite(y[:, held]).all(axis=1))
    result = dict(total=len(y), common=int(common.sum()), directions=int(held.sum()),
                  linear=int(control["physical"].sum()), combined=int(candidate["physical"].sum()),
                  change=None, linear_rmse=None, combined_rmse=None,
                  linear_bias=None, combined_bias=None)
    if not common.any():
        return result
    errors = []
    for name, fit, gain, sigma in (("linear", control, 1., 0.),
                                   ("combined", candidate, calibration.gain[held], calibration.sigma)):
        pred = _predict(fit, b[held], v[:, held], gain, sigma)
        residual = (pred[common] - y[common][:, held]) / ref[common, None]
        rmse = np.sqrt((residual ** 2).mean(axis=1))
        errors.append(rmse)
        result[name + "_rmse"] = float(np.median(rmse))
        result[name + "_bias"] = float(np.median(residual.mean(axis=1)))
    result["change"] = float(np.median(errors[1] - errors[0]))
    return result


def _summary(fit, side):
    f, ok = fit["f"], fit["physical"]
    region = bilateral_fraction(f, ok, side)
    return dict(region, counts=fit["counts"],
                at_limit=int((ok & ((f <= .001) | (f >= .999))).sum()))


def _finite_median(values):
    valid = values[np.isfinite(values)]
    return float(np.median(valid)) if valid.size else None


def acquisition_water(signal, bvals, bvecs, sides, references, *, te, tr):
    """Evaluate one acquisition. No scanner or counterpart is used for calibration.

    The signal matrix is voxel by acquisition volume, gradients are 3 by volume,
    sides are 1 or 2. References are eroded brain voxels by unweighted volume,
    kept in acquisition order and in the same native units as the measurements.
    """
    y, side = np.asarray(signal, float), np.asarray(sides)
    if (y.ndim != 2 or side.shape != (len(y),)
            or not np.array_equal(np.unique(side), [1, 2])):
        raise ValueError("Expected bilateral signal matrix")
    b, v = check_gradients((1, 1, 1, y.shape[1]), bvals, bvecs)
    direction_split(b)
    retime_fraction(.5, te, tr)
    inputs = y, b, v
    linear = fit_robust_water(*inputs, loss="linear")
    fits = {"linear": _summary(linear, side)}
    stats = dict(te_ms=1000 * te, tr_s=tr, regional_cv=_finite_median(baseline_cv(y, b)))
    result = dict(placed=True, issue="", fits=fits, calibration=stats,
                  timing={}, heldout=None, extrapolation=None)
    try:
        cal = calibrate_baselines(references, b)
    except InsufficientBaseline as exc:
        result["issue"] = str(exc)
        return result
    corrected = y[:, b == 0] / cal.gain[b == 0]
    mean = _finite_median(y[:, b == 0].mean(1))
    stats.update(n_reference=cal.n_reference, sigma=cal.sigma,
                 relative_sigma=cal.sigma / mean if mean and mean > 0 else None,
                 drift=float(cal.gain[-1] / cal.gain[0] - 1.),
                 global_cv=cal.before_cv, global_cv_after=cal.after_cv,
                 regional_cv_after=_finite_median(baseline_cv(corrected, np.zeros(corrected.shape[1]))))
    unit = np.ones(len(b))
    fits["drift"] = _summary(fit_acquisition_water(*inputs, gain=cal.gain, sigma=0.), side)
    fits["noise"] = _summary(fit_acquisition_water(*inputs, gain=unit, sigma=cal.sigma), side)
    combined = fit_acquisition_water(*inputs, gain=cal.gain, sigma=cal.sigma)
    fits["combined"] = _summary(combined, side)
    candidate = fits["combined"]["mean"]
    if candidate is not None:
        result["timing"] = {str(t): retime_fraction(candidate, te, tr, t2=(t, 1.5)) for t in TIMES}
    result["heldout"] = prediction_errors(*inputs, cal, linear, combined)
    result["extrapolation"] = prediction_errors(*inputs, cal, linear, combined, high=True)
    return result
