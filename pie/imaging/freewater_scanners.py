"""Signal, spatial support and tensor diagnostics for paired two-shell free water."""

import numpy as np

from .diffusion_repeats import bilateral_fraction, fit_counts
from .dwi_acquisition import TENSOR_EIGENVALUE_TOLERANCE
from .dwi_tensor_qc import tensor_measurements
from .freewater_qc import fit_multishell_checked
from .nigral_sampling import interior_mask
from .robust_water import fit_regularized_water, fit_robust_water, water_design


def unavailable_reason(record):
    """Decode missing visit metadata without guessing from a partial archive.

    The initial collector only wrote failed visits after image correction.
    That version stored the entire gradient and motion record and a false
    placement flag. Acquisition failures always have an explicit reason.
    """
    corrected = {"digest", "key", "b", "v", "te", "tr", "motion", "placed"}
    acquisition = {"key", "te", "tr", "placed", "issue"}
    fields = set(record)
    if "placed" not in fields or np.asarray(record["placed"]).item() is not False:
        raise ValueError("Expected an unavailable visit")
    if fields == corrected:
        return "placement"
    if "issue" in fields:
        reason = np.asarray(record["issue"]).item()
        if ((reason == "placement" and fields == corrected | {"issue"})
                or (reason == "acquisition" and fields == acquisition)):
            return reason
    raise ValueError("Inconsistent unavailable visit metadata")


def _median(x):
    values = np.asarray(x, float)
    valid = np.isfinite(values)
    return float(np.median(values[valid])) if valid.any() else None


def _baseline(signal, bvals):
    y, b = np.asarray(signal, float), np.asarray(bvals, float)
    if (y.ndim != 2 or not len(y) or b.shape != (y.shape[1],) or not np.isfinite(b).all()
            or (b < 0).any() or (b == 0).sum() < 3):
        raise ValueError("Need voxel by volume data and at least three true b0 frames")
    return y[:, b == 0]


def baseline_cv(signal, bvals):
    """Per-voxel sample coefficient of variation, including temporal instability."""
    data = _baseline(signal, bvals)
    good = np.isfinite(data).all(1) & (data.mean(1) > 0)
    out = np.full(len(data), np.nan)
    out[good] = data[good].std(1, ddof=1) / data[good].mean(1)
    return out


def relaxation_fraction(te, tr, *, fraction=.20, t1=(1.2, 4.), t2=(.07, 1.5)):
    """Illustrative equal-proton-density two-compartment signal fraction, times in seconds.

    The relaxation constants are tissue then water. This sensitivity calculation
    is not a participant-level calibration or a measurement of compartment T2.
    """
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    if (t1.shape != (2,) or t2.shape != (2,) or not 0 <= fraction <= 1
            or not np.isfinite([te, tr, *t1, *t2]).all() or not 0 <= te < tr
            or np.min(t1) <= 0 or np.min(t2) <= 0):
        raise ValueError("Invalid relaxation parameters or sequence timing")
    weights = np.array([1. - fraction, fraction]) * (-np.expm1(-tr / t1)) * np.exp(-te / t2)
    if weights.sum() <= 0:
        raise ValueError("No remaining signal")
    return float(weights[1] / weights.sum())


def _protocol(b, v):
    b = np.asarray(b, float)
    keep, _, design, water = water_design(b, v)
    if not keep.all() or not np.array_equal(np.unique(b), [0., 1000., 2000.]):
        raise ValueError("This comparison requires b = 0, 1000 and 2000")
    return design, water


def shell_holdout(bvals):
    """Every fifth acquisition separately within each shell, never a b0."""
    b = np.asarray(bvals, float)
    if b.ndim != 1 or not np.array_equal(np.unique(b), [0., 1000., 2000.]):
        raise ValueError("Expected two nonzero shells and true b0 frames")
    held = np.zeros(len(b), bool)
    for value in (1000, 2000):
        selected = np.flatnonzero(b == value)[4::5]
        if not len(selected):
            raise ValueError("Not enough directions to withhold")
        held[selected] = True
    return held


def signal_prediction(fit, design, water):
    """Predict in native signal units for a design returned by water_design."""
    tensor = np.asarray(fit["tissue_elements"], float)
    amplitude = np.asarray(fit["s0"], float)
    fraction = np.asarray(fit["f"], float)
    design, water = np.asarray(design, float), np.asarray(water, float)
    if (fraction.ndim != 1 or amplitude.shape != fraction.shape
            or tensor.shape != (len(fraction), 6) or design.shape != (len(water), 6)
            or water.ndim != 1):
        raise ValueError("Incompatible prediction arrays")
    tissue = np.exp(-1000. * tensor @ design.T)
    return amplitude[:, None] * (tissue + fraction[:, None] * (water - tissue))


def heldout_error(signal, bvals, bvecs, *, cv):
    """Paired predictive error in common valid voxels after withholding directions."""
    y, b, v = np.asarray(signal, float), np.asarray(bvals, float), np.asarray(bvecs, float)
    reference = _baseline(y, b).mean(1)
    design, water = _protocol(b, v)
    held = shell_holdout(b)
    inputs = y[:, ~held], b[~held], v[:, ~held]
    control = fit_robust_water(*inputs, loss="linear")
    candidate = fit_regularized_water(*inputs, baseline_cv=cv)
    common = (control["physical"] & candidate["physical"] & (reference > 0)
              & np.isfinite(y[:, held]).all(1))
    stats = dict(total=len(y), common=int(common.sum()), linear=int(control["physical"].sum()),
                 penalized=int(candidate["physical"].sum()), withheld=int(held.sum()))
    errors = []
    for fit in (control, candidate):
        pred = signal_prediction(fit, design[held], water[held])
        err = (pred[common] - y[common][:, held]) / reference[common, None]
        errors.append(np.sqrt((err**2).mean(1)))
    stats.update(linear_rmse=_median(errors[0]), penalized_rmse=_median(errors[1]),
                 change=_median(errors[1] - errors[0]))
    return stats


def _stratum(indices, cv, negative):
    n = int(indices.sum())
    return dict(n=n, cv=_median(cv[indices]) if n >= 3 else None,
                tensor_rate=float(negative[indices].mean()) if n >= 3 else None)


def _fit_record(fit, side, core):
    ok = fit["physical"]
    return dict(counts=fit["counts"], full=bilateral_fraction(fit["f"], ok, side),
                interior=bilateral_fraction(fit["f"][core], ok[core], side[core]))


def visit_diagnostics(signal, bvals, bvecs, side, counts):
    """Identical native voxels for each fit. No spatial filtering or outcome-based selection."""
    y, b, v = np.asarray(signal, float), np.asarray(bvals, float), np.asarray(bvecs, float)
    side, inside = np.asarray(side), interior_mask(counts)
    ref = _baseline(y, b)
    _protocol(b, v)
    if (side.shape != (len(y),) or inside.shape != side.shape
            or not np.array_equal(np.unique(side), [1, 2])):
        raise ValueError("Expected a side and occupancy for every bilateral observation")
    cv = baseline_cv(y, b)
    scale = _median(cv)
    if scale is None:
        raise ValueError("No usable baseline scale")
    reference = ref.mean(1)
    good = np.isfinite(reference) & (reference > 0)
    metrics = dict(cv=scale, nonpositive=float(np.mean(y <= 0)),
                   nonfinite=float(np.mean(~np.isfinite(y))),
                   baseline_change=_median(np.abs(ref[good, -1] - ref[good, 0]) / reference[good]))
    for shell in (1000, 2000):
        metrics[f"relative_{shell}"] = _median(y[good][:, b == shell].mean(1) / reference[good])

    single = b <= 1000
    dti = tensor_measurements(y[:, single], b[single], v[:, single])
    valid_input = ~dti["nonpositive_signal"] & ~dti["nonfinite_signal"]
    neg_dti = valid_input & (dti["raw_min_eigenvalue"] < -TENSOR_EIGENVALUE_TOLERANCE)
    dipy = fit_multishell_checked(y, b, v)
    dipy["counts"] = fit_counts(y, b, dipy)
    linear = fit_robust_water(y, b, v, loss="linear")
    penalized = fit_regularized_water(y, b, v, baseline_cv=scale)
    negative = np.array([diag["status"] in (1, 2, 3, 4) and not diag["error"]
                         for diag in dipy["diagnostics"]])
    negative &= (dipy["raw_min_eigenvalue"] < -TENSOR_EIGENVALUE_TOLERANCE)
    negative &= np.isfinite(y).all(1) & (y > 0).all(1)
    if int(negative.sum()) != dipy["counts"].get("tensor", 0):
        raise ValueError("Inconsistent tensor rejection classifications")
    residual = np.asarray([d["relative_rmse"] for d in dipy["diagnostics"]])
    metrics.update(dipy_rmse=_median(residual), tensor_rate=float(negative.mean()),
                   wls_tensor_rate=float(neg_dti.mean()))
    strata = dict(interior=_stratum(inside, cv, negative),
                  boundary=_stratum(~inside, cv, negative))
    for key in ("cv", "tensor_rate"):
        x, z = strata["interior"][key], strata["boundary"][key]
        metrics["boundary_minus_interior_" + key] = None if None in (x, z) else z - x
    fits = {name: _fit_record(fit, side, inside) for name, fit in
            (("dipy", dipy), ("linear", linear), ("penalized", penalized))}
    for name, item in fits.items():
        metrics[name + "_rejection"] = 1. - item["counts"].get("physical", 0) / len(y)
    d, p = dipy["physical"], penalized["physical"]
    transitions = dict(both=int((d & p).sum()), gained=int((~d & p).sum()),
                       lost=int((d & ~p).sum()), neither=int((~d & ~p).sum()))
    wls = dict(physical=int(dti["accepted"].sum()), tensor=int(neg_dti.sum()),
               input=int((~valid_input).sum()), other=int((valid_input & ~neg_dti & ~dti["accepted"]).sum()))
    return dict(metrics=metrics, fits=fits, strata=strata, wls=wls, transitions=transitions,
                predictive=heldout_error(y, b, v, cv=scale))
