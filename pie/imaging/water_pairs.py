"""Subject-level paired tissue diagnostics. Fit validity never drives correspondence."""
import numpy as np
from scipy.stats import spearmanr

from .diffusion_repeats import bilateral_fraction
from .nigral_agreement import _median, scanner_agreement
from .water_geometry import mutual_voxels

SEED = 20261221
STRATA = ("stable", "recovered", "negative", "high", "low")
METRICS = ("cv", "relative_noise", "residual", "uncertain", "movement", "opposite")


def _values(inputs, name):
    y = np.asarray(inputs[name], float)
    if np.any(np.isinf(y)) or np.any((y < 0) | (y > 1)):
        raise ValueError("Expected fractions with NaN for unavailable estimates")
    return y


def _sample(data, name):
    keys = ("coords", "side", "f", "control", "negative", "sd")
    coords, side, f, ctrl, neg, sd = [data[name + "_" + k] for k in keys]
    if (any(np.shape(a) != (len(coords),) for a in (side, f, ctrl, neg, sd))
            or neg.dtype != bool or np.any(neg & np.isfinite(ctrl))
            or np.any(np.isfinite(f) & (np.isnan(sd) | (sd < 0)))):
        raise ValueError("Inconsistent voxel evidence")
    return (coords, data["affine"], side), _values(data, name + "_f"), _values(
        data, name + "_control"), neg, sd


def match_samples(first, second, name, transform):
    """Evaluate updated fits on anatomical matches from one registered pair."""
    if any(name + "_f" not in visit for visit in (first, second)):
        return None
    a, f, base, neg, sd = _sample(first, name)
    b, g, ref, bad, noise = _sample(second, name)
    positions, distances = mutual_voxels(a, b, transform)
    i, j = positions.T
    sides = a[2][i]
    valid = np.isfinite(f[i]) & np.isfinite(g[j])
    stable = np.isfinite(base[i]) & np.isfinite(ref[j])
    high = (sd[i] > .10) | (noise[j] > .10)
    groups = dict(stable=stable, recovered=~stable, negative=neg[i] | bad[j], high=high, low=~high)
    errors = np.abs(f[i] - g[j]) * 100
    stats = {}
    for group, subset in groups.items():
        keep = valid & subset
        n = [int(np.count_nonzero(keep & (sides == code))) for code in (1, 2)]
        stats[group] = dict(counts=n, median=float(np.median(errors[keep])) if keep.any() else None)
    values = [bilateral_fraction(y, valid, sides)["mean"] for y in (f[i], g[j])]
    return dict(strata=stats, shared=values, matched=len(i), valid=int(valid.sum()),
                coverage=2.*len(i)/(len(f)+len(g)),
                distance=float(np.median(distances)) if len(i) else None)


def difference(pair):
    return np.abs(100.*(pair[:, 1] - pair[:, 0]))


def compare_measurements(values, reference):
    """Preserve missing participants and compare errors only on the intersection."""
    a, b = np.asarray(values, float), np.asarray(reference, float)
    if a.shape != b.shape or np.isinf(b).any() or ((b < 0) | (b > 1)).any():
        raise ValueError("Expected two aligned measurement panels")
    result = scanner_agreement(a, seed=SEED)
    present, control = np.isfinite(a).all(1), np.isfinite(b).all(1)
    result.update(gained=int((present & ~control).sum()), lost=int((~present & control).sum()),
                  change_pp=_median(difference(a)-difference(b), SEED))
    return result


def stratum_report(matches, independent):
    """One median per person, no resampling of voxel pairs as independent people."""
    def extract(group, bilateral):
        values = []
        for item in matches:
            r = item["strata"][group] if item is not None else None
            values.append(r["median"] if r and (not bilateral or min(r["counts"]) >= 3) else None)
        return np.asarray(values, float)

    output = {}
    for label, required in (("any", False), ("three_per_side", True)):
        values = {key: extract(key, required) for key in STRATA}
        report = {k: _median(v, SEED) for k, v in values.items()}
        for arm, comparator in (("recovered", "stable"), ("negative", "stable"), ("high", "low")):
            report[arm + "_minus_" + comparator] = _median(values[arm] - values[comparator], SEED)
        output[label] = report
    totals = {k: sum(sum(m["strata"][k]["counts"]) for m in matches if m) for k in STRATA}
    values = [m["shared"] if m else [None, None] for m in matches]
    output.update(counts=totals, matched=sum(m["matched"] for m in matches if m),
                  valid=sum(m["valid"] for m in matches if m),
                  matched_region=compare_measurements(values, independent))
    for key in ("coverage", "distance"):
        output[key] = _median([m[key] if m else None for m in matches], SEED)
    return output


def _spearman(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Expected aligned quality and error vectors")
    keep = np.isfinite(a) & np.isfinite(b)
    rho = None
    if keep.sum() >= 3 and np.ptp(a[keep]) > 0 and np.ptp(b[keep]) > 0:
        rho = float(spearmanr(a[keep], b[keep]).statistic)
    return dict(planned=len(a), complete=int(keep.sum()), rho=rho)


def associations(pairs, errors, dice, coverage):
    """Relate independently recorded quality to absolute differences, within contrast."""
    result = {}
    for metric in METRICS:
        a = np.asarray([[r.get(metric) for r in pair] for pair in pairs], float)
        if a.shape != (len(errors), 2):
            raise ValueError("One visit-quality pair per person required")
        # A missing quality measurement cannot be replaced with the better scan.
        result[metric] = _spearman(a.max(1), errors)
    result.update(dice=_spearman(dice, errors), overlap=_spearman(coverage, errors))
    return result


def scanner_quality(visits):
    """Prisma first, then Skyra, with both runs required for person-level means."""
    if len(visits) < 8 or len(visits) % 4:
        raise ValueError("Incomplete two-scanner panel")
    result = {}
    for key in METRICS:
        x = np.asarray([r.get(key) for r in visits], float).reshape(-1, 2, 2).mean(2)
        result[key] = dict(prisma=_median(x[:, 0], SEED), skyra=_median(x[:, 1], SEED),
                           change=_median(x[:, 1]-x[:, 0], SEED))
    topup = [r.get("topup") for r in visits[:24]]
    valid = [v for v in topup if v]
    fields = {k: sorted(set(str(r.get(k)) for r in visits)) for k in (
        "software", "acceleration", "partial_fourier", "te", "tr")}
    result["settings"] = fields
    result["opposing"] = dict(planned=len(visits), compatible=sum(bool(r["grid"]) for r in visits))
    result["topup"] = dict(planned=len(topup), compatible=len(valid),
                           improved=sum(v["corrected"] > v["raw"] for v in valid),
                           raw=float(np.median([v["raw"] for v in valid])) if valid else None,
                           corrected=float(np.median([v["corrected"] for v in valid])) if valid else None)
    return result
