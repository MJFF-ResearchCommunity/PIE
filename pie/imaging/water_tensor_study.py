"""Paired evidence for tensor validity, coverage and withheld-shell prediction."""
from collections import Counter

import numpy as np

from .diffusion_repeats import check_gradients
from .nigral_agreement import _median
from .robust_water import fit_acquisition_water
from .water_acquisition import _predict
from .water_repeatability import acquisition_agreement
from .water_shells import region_result
from .water_signal import calibrate_baselines
from .water_tensor import MIN_EIGENVALUE, fit_log_tensor_water, local_fraction_sd

METHODS = ("control", "strict_control", "log", "stabilized")


SENSITIVITY = (*METHODS, "weaker")


def _interior(fit):
    use = fit["physical"] & (fit["raw_min_eigenvalue"] > MIN_EIGENVALUE)
    reason = fit["reason"].copy()
    reason[fit["physical"] & ~use] = "singular"
    return dict(fit, physical=use, reason=reason, counts=dict(Counter(reason.tolist())))


def _fraction_summary(fit, sides, reference):
    out = region_result(fit, sides)
    ok, prior = fit["physical"], reference["physical"]
    bad = reference["reason"] == "tensor"
    eig = fit["raw_min_eigenvalue"]
    finite = eig[np.isfinite(eig)]
    out.update(gained=int((ok & ~prior).sum()), lost=int((prior & ~ok).sum()),
               from_tensor=int((bad & ok).sum()),
               near_singular=int(((finite >= 0) & (finite <= MIN_EIGENVALUE)).sum()),
               minimum=float(finite.min()) if len(finite) else None,
               median_eigenvalue=float(np.median(finite)) if len(finite) else None)
    return out


def _prediction_summary(fits, held, b, v, y, gain, sigma):
    def median(a):
        return float(np.median(a)) if len(a) else None

    denominator = y[:, b == 0].mean(axis=1)
    errors = {}
    for k, fit in fits.items():
        pred = _predict(fit, b[held], v[:, held], gain[held], sigma)
        use = (fit["physical"] & np.isfinite(pred).all(axis=1)
               & np.isfinite(y[:, held]).all(axis=1) & (denominator > 0))
        error = np.full(len(y), np.nan)
        error[use] = np.sqrt(np.mean((pred[use] - y[use][:, held])**2, axis=1)) / denominator[use]
        errors[k] = 100. * error
    results = {}
    for k in fits:
        common = np.isfinite(errors[k]) & np.isfinite(errors["control"])
        new = np.isfinite(errors[k]) & ~fits["control"]["physical"]
        results[k] = dict(common=int(common.sum()), gained=int(new.sum()),
                          rmse=median(errors[k][common]), reference=median(errors["control"][common]),
                          recovered=median(errors[k][new]))
    return results


def tensor_visit(signal, bvals, bvecs, sides, references, *, full_schedule=None, withhold=None, sensitivity=False):
    """Run the matched comparisons with the same measured baseline calibration.

    A withheld shell is excluded from fitting and included only for scoring.
    A full timeline may contain additional b=250 frames removed before alignment.
    """
    y = np.asarray(signal, float)
    if y.ndim != 2 or not len(y) or len(sides) != len(y):
        raise ValueError("Expected voxel signals and matching sides")
    b, v = check_gradients((1, 1, 1, y.shape[1]), bvals, bvecs)
    schedule = b if full_schedule is None else np.asarray(full_schedule, float)
    if schedule.ndim != 1 or not np.array_equal(schedule[schedule != 250.], b):
        raise ValueError("Invalid original schedule")
    held = np.zeros(len(b), bool)
    if withhold is not None:
        if not np.isscalar(withhold) or not 50 < withhold <= 2050 or not (b == withhold).any():
            raise ValueError("Require an observed nonzero shell to withhold")
        held = b == withhold
    cal = calibrate_baselines(references, schedule)
    gain = cal.gain[schedule != 250.]
    train = ~held
    args = y[:, train], b[train], v[:, train]
    kwargs = dict(gain=gain[train], sigma=cal.sigma)
    control = fit_acquisition_water(*args, **kwargs)
    fits = dict(control=control, strict_control=_interior(control),
                log=fit_log_tensor_water(*args, shape_strength=0., **kwargs),
                stabilized=fit_log_tensor_water(*args, shape_strength=2., **kwargs))
    if sensitivity:
        fits["weaker"] = fit_log_tensor_water(*args, shape_strength=.5, **kwargs)
    arms = {k: _fraction_summary(f, sides, control) for k, f in fits.items()}
    if sensitivity:
        for k, fit in fits.items():
            sd = local_fraction_sd(fit, *args[1:], **kwargs)
            arms[k].update(weak=int(np.count_nonzero(sd > .1)),
                           weak_gains=int(np.count_nonzero((sd > .1) & ~control["physical"])))
    pred = _prediction_summary(fits, held, b, v, y, gain, cal.sigma) if held.any() else None
    return dict(arms=arms, predictions=pred)


def _prediction_report(rows, method, seed):
    records = [row["predictions"][method] for row in rows]

    def paired(key):
        return np.array([r[key] for r in records], dtype=float).reshape(-1, 2).mean(1)

    a, b = paired("rmse"), paired("reference")
    change = _median(a-b, seed)
    return dict(common=sum(r["common"] for r in records), recovered=sum(r["gained"] for r in records),
                rmse=_median(a, seed), reference=_median(b, seed), change=change,
                recovered_rmse=_median(paired("recovered"), seed),
                passed=bool(change["complete"] == len(a) and change["median"] <= .5))


def tensor_report(rows, *, repeats, seed=20261221):
    """Ordered participant × condition × replicate records, retaining failed visits."""
    names = SENSITIVITY if rows and "weaker" in rows[0]["arms"] else METHODS
    if (type(repeats) is not int or repeats not in (1, 2) or len(rows) < 4*repeats
            or len(rows) % (2*repeats) or any(set(r["arms"]) != set(names) for r in rows)):
        raise ValueError("Incomplete ordered comparison panel")
    predictions = rows[0]["predictions"] is not None
    if ((predictions and repeats != 1)
            or any((r["predictions"] is not None) != predictions for r in rows)):
        raise ValueError("Inconsistent held-out prediction panel")

    def panel(k):
        return np.array([r["arms"][k]["mean"] for r in rows], float).reshape(-1, 2, repeats)

    base = panel("control")
    prior = np.isfinite(base).all(axis=(1, 2))
    methods = {}
    for k in names:
        x = panel(k)
        complete = np.isfinite(x).all(axis=(1, 2))
        counts = Counter()
        for row in rows:
            rec = row["arms"][k]
            if sum(rec["counts"].values()) != sum(rec["total"]) or (
                    rec["counts"].get("physical", 0) != sum(rec["valid"])):
                raise ValueError("Voxel totals changed")
            valid, total = (np.asarray(rec[field]) for field in ("valid", "total"))
            if (any(a.shape != (2,) or a.dtype.kind not in "iu" for a in (valid, total))
                    or (valid < 0).any() or (total < valid).any()
                    or not np.array_equal(total, row["arms"]["control"]["total"])
                    or (valid >= np.maximum(3, .8*total)).all() != (rec["mean"] is not None)
                    or (rec["mean"] is not None and not np.isfinite(rec["mean"]))):
                raise ValueError("Invalid bilateral result")
            if (rec["gained"] - rec["lost"] != valid.sum() - sum(row["arms"]["control"]["valid"])
                    or not 0 <= rec["from_tensor"] <= rec["gained"]
                    or ("weaker" in names and (not 0 <= rec["weak_gains"] <= rec["gained"]
                                               or not rec["weak_gains"] <= rec["weak"] <= valid.sum()))):
                raise ValueError("Invalid voxel transitions")
            counts.update(rec["counts"])
        stats = acquisition_agreement(x, base, seed=seed)
        values = [r["arms"][k] for r in rows]
        info = {key: sum(v[key] for v in values) for key in (
            "low", "high_limit", "from_tensor", "gained", "lost", "near_singular")}
        info.update(counts=dict(counts), visits=int(np.isfinite(x).sum()),
                    planned=len(x), complete=int(complete.sum()), gained_people=int((complete & ~prior).sum()),
                    lost_people=int((~complete & prior).sum()), agreement=stats,
                    improved_coverage=bool(complete.sum() > prior.sum() and not (prior & ~complete).any()
                                           and k in ("log", "stabilized", "weaker")))
        if "weaker" in names:
            for field in ("weak", "weak_gains"):
                info[field] = sum(v[field] for v in values)
        for field in ("minimum", "median_eigenvalue"):
            finite = [r[field] for r in values if r[field] is not None]
            info[field] = float((min if field == "minimum" else np.median)(finite)) if finite else None
        if predictions:
            info["predictions"] = _prediction_report(rows, k, seed)
        methods[k] = info
    return methods
