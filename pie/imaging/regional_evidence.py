"""Prespecified paired comparisons for the regional diffusion simulation."""
from collections import Counter

import numpy as np

from .regional_phantom import CONDITIONS

COMPARISONS = {
    "spatial": {"separate": ("fixed", "fractional"), "bg": ("fixed", "fractional")},
    "rotation": {"tilt_x": ("repeat",), "shift": ("repeat",), "tilt_y": ("repeat",)},
    "echo": {"variable_te": ("fixed_te",), "ideal_variable_te": ("ideal_fixed_te",)}
}
PRIMARY = ("separate", "bg", "tilt_x", "variable_te")
BASELINE = {"spatial": {"fixed", "fractional"}, "rotation": {"repeat", "single"},
            "echo": {"fixed_te", "ideal_fixed_te"}}


def _median(a):
    valid = a[np.isfinite(a)]
    return float(np.median(valid)) if valid.size else None


def _paired_loss(x):
    return np.where(np.isfinite(x), x, 100.).mean(axis=1)


def _interval(delta):
    if delta.shape != (48,) or not np.isfinite(delta).all():
        raise ValueError("Require all paired anatomy losses")
    draws = np.random.default_rng(2026122202).choice(delta, (10000, len(delta)))
    lo, a, b, hi = np.percentile(np.median(draws, 1), [.625, 2.5, 97.5, 99.375])
    return dict(reduction=float(np.median(delta)), ci95=[float(a), float(b)],
                ci9875=[float(lo), float(hi)])


def _metrics(rows, method):
    """Two acquisitions per case. Never use perturbation states to fit a baseline."""
    items = [r["methods"][method] for r in rows]
    records = [state for x in items for state in x["states"]]
    if any(len(x["states"]) != 3 for x in items):
        raise ValueError("Missing intervention")
    status = Counter(x["reason"] for x in records)

    def values(key):
        return np.array([record.get(key, np.nan) for record in records], float).reshape(48, 2, 3)

    f = values("f90")
    valid = np.isfinite(f)
    if not np.array_equal(valid.ravel(), [r["reason"] == "ok" for r in records]):
        raise ValueError("Status inconsistent with fraction")
    change = np.abs(f[:, 1, 0]-f[:, 0, 0])*100
    target = _paired_loss(np.abs((f[:, :, 1]-f[:, :, 0])*100-5))
    neighbor = _paired_loss(np.abs((f[:, :, 2]-f[:, :, 0])*100))
    result = dict(status=dict(status), complete=int(valid.all((1, 2)).sum()),
                  boundary=sum(r.get("boundary", False) for r in records),
                  positions=float(np.median(np.where(np.isfinite(change), change, 100.))),
                  target=float(np.median(target)), neighbor=float(np.median(neighbor)))
    diff = {"signal": values("signal")[:, :, 0]}
    for echo in ("90", "0"):
        k = "f"+echo
        truth = np.array([r["truth"+echo] for r in rows]).reshape(48, 2)
        bias = 100*(values(k)[:, :, 0]-truth)
        sd = 100*values("sd"+echo)[:, :, 0]
        good = np.isfinite(sd) & np.isfinite(bias)
        result[k] = dict(bias=_median(bias), median_sd=_median(sd),
                         intervals=int(good.sum()), unavailable=int((~good).sum()),
                         covered=int((good & (np.abs(bias) <= 1.96*sd)).sum()))
        diff[k] = np.abs(bias)
    losses = {}
    for k, x in diff.items():
        losses[k] = _paired_loss(x)
        both = np.isfinite(x).all(1)
        result.setdefault(k, {}).update(loss=float(np.median(losses[k])),
                                        paired_complete=int(both.sum()),
                                        complete_loss=_median(x[both].mean(1)))
    for key in ("gain", "cancellation", "target", "leakage", "outside_mass", "effective", "mismatch"):
        vals = np.array([r[key] for r in items if key in r])
        if vals.size:
            result.setdefault("spatial", {})[key] = _median(vals)
            if method == "fixed" and key == "target":
                result["coverage75"] = int((vals >= .75).sum())
    return result, losses, diff


def analyze(rows, family):
    methods = BASELINE[family] | set(COMPARISONS[family])
    if len(rows) != 288 or any(set(row["methods"]) != methods for row in rows):
        raise ValueError("Incomplete panel")
    report = {}
    for level in CONDITIONS:
        section = [r for r in rows if r["condition"] == level]
        if [(r["case"], r["position"]) for r in section] != [(i, j) for i in range(48) for j in range(2)]:
            raise ValueError("Missing, duplicated or reordered observations")
        metrics, losses, raw = {}, {}, {}
        for key in sorted(methods):
            metrics[key], losses[key], raw[key] = _metrics(section, key)
        comparisons = {}
        for method, controls in COMPARISONS[family].items():
            stats = metrics[method]
            gates = dict(completion=stats["complete"] >= 46, repeat=stats["positions"] <= 3.,
                         target=stats["target"] <= 1.5, neighbor=stats["neighbor"] <= 1.)
            paired = {}
            for control in controls:
                paired[control] = {}
                for metric in ("signal", "f90", "f0"):
                    delta = losses[control][metric]-losses[method][metric]
                    comparison = _interval(delta)
                    both = np.isfinite(raw[control][metric]+raw[method][metric]).all(1)
                    comparison.update(common=int(both.sum()), common_reduction=_median(delta[both]))
                    paired[control][metric] = comparison
                    if family == "echo":
                        if metric == "f0":
                            gates["zero"] = comparison["ci9875"][0] > 0
                        if metric == "f90":
                            gates["margin90"] = comparison["reduction"] >= -.5
                    elif metric in ("signal", "f90"):
                        gates[control+"_"+metric] = comparison["ci9875"][0] > 0
            primary = level == "routine" and method in PRIMARY
            comparisons[method] = dict(paired=paired, gates=gates,
                                       passed=bool(all(gates.values())) if primary else None)
        report[level] = dict(methods=metrics, comparisons=comparisons)
        if family == "rotation":
            report[level]["digital_maximum_error"] = max(r["digital"]["maximum_error"] for r in section)
    return report
