"""Protocol checks for repeat studies of posterior nigral free-water signal."""
import numpy as np


def shell_inventory(bvals):
    """Count possible target measurements before checking axes or metadata."""
    b = np.asarray(bvals, dtype=float)
    if b.ndim != 1 or not b.size or not np.isfinite(b).all() or np.any(b < 0):
        raise ValueError("Expected a finite nonnegative vector of diffusion weights")
    counts = [int(np.count_nonzero(np.abs(b - level) <= 50.)) for level in (500., 1500.)]
    zero = np.flatnonzero(b == 0)
    return dict(n=len(b), zeros=len(zero), low=counts[0], high=counts[1],
                count_candidate=bool(len(zero) >= 2 and min(counts) >= 32))


def axis_support(vectors, *, tolerance_degrees=.5):
    """Count unique unoriented axes, conservatively joining near-collinear components."""
    v = np.asarray(vectors, float)
    if (v.ndim != 2 or v.shape[0] != 3 or not np.isfinite(v).all()
            or not 0 < tolerance_degrees < 90):
        raise ValueError("Invalid axis table or angular tolerance")
    norms = np.linalg.norm(v, axis=0)
    if not np.allclose(norms, 1, atol=.01, rtol=0):
        raise ValueError("Expected unit directions")
    if not v.shape[1]:
        return 0
    from scipy.sparse.csgraph import connected_components

    v = v / norms
    neighbors = np.abs(v.T @ v) >= np.cos(np.deg2rad(tolerance_degrees))
    return int(connected_components(neighbors, directed=False, return_labels=False))


def protocol_support(bvals, bvecs):
    """Raw angular support, before motion rotation. Alone this cannot qualify a study."""
    from .diffusion_repeats import check_gradients
    from .dwi_tensor_qc import check_tensor_design

    counts = shell_inventory(bvals)
    b, v = check_gradients((1, 1, 1, counts["n"]), bvals, bvecs)
    baseline = np.flatnonzero(b == 0)
    valid = counts["count_candidate"]
    for level, name in ((500, "low"), (1500, "high")):
        use = np.abs(b - level) <= 50.
        n = axis_support(v[:, use])
        try:
            check_tensor_design(b[use], v[:, use])
            rank = True
        except ValueError:
            rank = False
        valid = valid and n >= 32 and rank
        counts[name + "_axes"] = n
        counts[name + "_rank_ok"] = rank
    return dict(counts, sampling_ok=bool(valid),
                preferred_references=bool(len(baseline) >= 6 and np.ptp(baseline) >= .5 * (len(b)-1)))


def reference_comparison(signal, bvals, bvecs, sides, *, brain_references, full_schedule=None):
    """Fit the two outer shells with one or all b0s. Reserve b≈1000 for prediction.

    Use corrected intensities, once-rotated directions and independent
    spatial selection. Supply the original full schedule if b=250 frames
    were removed before registration. The first-reference model still
    shares motion correction and spatial support with the all-reference fit.
    """
    from .diffusion_repeats import check_gradients
    from .robust_water import fit_acquisition_water, fit_robust_water, fit_single_reference_water
    from .water_acquisition import _predict
    from .water_shells import region_result
    from .water_signal import InsufficientBaseline, calibrate_baselines

    y = np.asarray(signal, float)
    if y.ndim != 2 or not len(y) or len(sides) != len(y):
        raise ValueError("Expected paired voxel signals and side codes")
    b, v = check_gradients((1, 1, 1, y.shape[1]), bvals, bvecs)
    base = b == 0
    held = np.abs(b - 1000.) <= 50
    outer = (np.abs(b - 500.) <= 50) | (np.abs(b - 1500.) <= 50)
    if not (base | held | outer).all() or base.sum() < 3 or not held.any():
        raise ValueError("Require true repeated b0s and a separate intermediate shell")
    schedule = b if full_schedule is None else np.asarray(full_schedule, float)
    if schedule.ndim != 1:
        raise ValueError("Expected a one-dimensional schedule")
    keep = schedule != 250.
    if not np.array_equal(schedule[keep], b):
        raise ValueError("Original schedule does not match the selected acquisition")
    many = base | outer
    first = outer.copy()
    first[np.flatnonzero(base)[0]] = True
    args = y[:, many], b[many], v[:, many]
    fits = dict(one=fit_single_reference_water(y[:, first], b[first], v[:, first], sigma=0.),
                repeated=fit_robust_water(*args, loss="linear"))
    gains = {"one": (1., 0.), "repeated": (1., 0.)}
    calibration = None
    try:
        cal = calibrate_baselines(brain_references, schedule)
    except InsufficientBaseline:
        fits["calibrated"] = None
    else:
        gain = cal.gain[keep]
        fits["calibrated"] = fit_acquisition_water(*args, gain=gain[many], sigma=cal.sigma)
        gains["calibrated"] = gain[held], cal.sigma
        calibration = dict(sigma=cal.sigma, reference_voxels=cal.n_reference,
                           baseline_cv_before=cal.before_cv, baseline_cv_after=cal.after_cv)

    regions = {k: region_result(f, sides) if f is not None else None for k, f in fits.items()}
    ref = np.mean(y[:, base], axis=1)
    errors = {}
    for key, fit in fits.items():
        if fit is None:
            continue
        pred = _predict(fit, b[held], v[:, held], *gains[key])
        valid = (fit["physical"] & (ref > 0) & np.isfinite(ref)
                 & np.isfinite(y[:, held]).all(axis=1) & np.isfinite(pred).all(axis=1))
        err = np.full(len(y), np.nan)
        err[valid] = np.sqrt(np.mean((pred[valid] - y[valid][:, held])**2, axis=1)) / ref[valid]
        errors[key] = err
    tests = {}
    for key, comparator in (("repeated", "one"), ("calibrated", "repeated")):
        if key not in errors:
            tests[key] = None
            continue
        a, c = errors[key], errors[comparator]
        use = np.isfinite(a) & np.isfinite(c)
        tests[key] = dict(common=int(use.sum()), count=int(held.sum()),
                          rmse=float(np.median(a[use])) if use.any() else None,
                          comparator_rmse=float(np.median(c[use])) if use.any() else None)
    return dict(arms=regions, predictions=tests, calibration=calibration)


def reference_report(visits):
    """One observation per person for repeat differences and mean held-out error."""
    from .nigral_agreement import _median
    from .water_shells import arm_report

    arms = ("one", "repeated", "calibrated")
    result = arm_report([visit["arms"] for visit in visits], arms,
                        [("repeated", "one"), ("calibrated", "repeated")])
    result["predictions"] = {}
    for key in ("repeated", "calibrated"):
        values = [v["predictions"].get(key) or {} for v in visits]
        valid = sum(v.get("common", 0) for v in values)
        person = np.asarray([[v.get("rmse"), v.get("comparator_rmse")] for v in values],
                            dtype=float).reshape(-1, 2, 2).mean(1)
        a, c = person.T * 100
        result["predictions"][key] = dict(common_voxels=valid, rmse_percent=_median(a, 20261221),
                                          comparator_percent=_median(c, 20261221),
                                          change_pp=_median(a - c, 20261221))
    result["placement_failures"] = sum(v["arms"]["one"] is None for v in visits)
    return result


def coverage_audit(visits):
    """Explain loss of bilateral measurements without modifying the analysis set."""
    if not visits or len(visits) % 2:
        raise ValueError("Supply paired visit records")
    result = {}
    for method in ("one", "repeated", "calibrated"):
        lost = np.zeros(2, int)
        both = 0
        available = []
        for visit in visits:
            region = visit["arms"][method]
            if region is None:
                continue
            total, valid = (np.asarray(region[k]) for k in ("total", "valid"))
            if (any(v.shape != (2,) or v.dtype.kind not in "iu" for v in (total, valid))
                    or np.any(total < 1) or np.any(valid < 0) or np.any(valid > total)
                    or valid.sum() != region["counts"].get("physical", 0)
                    or total.sum() != sum(region["counts"].values())):
                raise ValueError("Inconsistent coverage counts")
            # Audit the registered threshold independently of the fitted values.
            failed = valid < np.maximum(3, .8 * total)
            if any(failed) != (region["mean"] is None):
                raise ValueError("Recorded acceptance conflicts with side coverage")
            lost += failed
            both += int(all(failed))
            available.append(np.min(valid / total))
        result[method] = dict(planned=len(visits), fitted=len(available),
                              left_only=int(lost[0])-both, right_only=int(lost[1])-both, both=both,
                              median_worse_side=float(np.median(available)) if available else None)
    return result
