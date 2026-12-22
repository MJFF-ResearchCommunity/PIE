"""Person-level endpoints for anatomical simulation and repeat diffusion studies."""
from collections import Counter

import numpy as np

from .anatomical_phantom import STARTS
from .icv_reliability import _icc_a1
from .nigral_joint import ARMS


def estimate(values, *, level=.95):
    x = np.asarray(values, float)
    if x.ndim != 1 or np.isinf(x).any() or not 0 < level < 1:
        raise ValueError("Expected one finite or missing endpoint per person")
    x = x[np.isfinite(x)]
    out = dict(n=len(x), median=None, low=None, high=None)
    if len(x):
        out["median"] = float(np.median(x))
    if len(x) >= 2:
        r = np.random.default_rng(2026122231).choice(x, size=(10000, len(x)))
        alpha = (1.-level)/2
        out["low"], out["high"] = np.quantile(np.median(r, axis=1), [alpha, 1-alpha]).tolist()
    return out


def improved(summary, required):
    return summary["n"] >= required and summary["low"] is not None and summary["low"] > 0


def qc(records):
    for row in records:
        value = row["fraction"]
        if (value is None) != (row["reason"] != "ok") or (value is not None and not 0 <= value <= 1):
            raise ValueError("Invalid or unaccounted regional fraction")
    return dict(attempted=len(records), rejected=dict(Counter(r["reason"] for r in records
                                                             if r["fraction"] is None)),
                boundary=sum(r["boundary"] for r in records),
                limited_folds=sum(r["limits"] for r in records))


def repeat_summary(rows, people, *, arms=ARMS):
    if len(arms) < 2 or len(set(arms)) != len(arms):
        raise ValueError("Require a candidate and distinct controls")
    if len(rows) != people*2 or people < 2 or any(len(r) != 2 for r in rows):
        raise ValueError("Require all planned visits and hemispheres")
    results, losses = {}, {}
    for arm in arms:
        records = [side[arm] for row in rows for side in row]
        quality = qc(records)
        scores = 100.*np.array([r["fraction"] for r in records], float).reshape(people, 2, 2)
        values = scores.mean(axis=2)
        ok = np.isfinite(values).all(axis=1)
        icc = float(_icc_a1(values[ok])) if ok.sum() >= 2 else np.nan
        change = values[:, 1]-values[:, 0]
        losses[arm] = np.abs(change)
        absolute = estimate(losses[arm])
        by_side = np.abs(scores[:, 1]-scores[:, 0])
        results[arm] = dict(qc=quality, visits=int(np.isfinite(values).sum()), absolute=absolute,
                            signed=estimate(change), icc=icc if np.isfinite(icc) else None,
                            left=estimate(by_side[:, 0]), right=estimate(by_side[:, 1]),
                            side_average=estimate(by_side.mean(1)),
                            passed=bool(ok.all() and absolute["median"] <= 3 and absolute["high"] <= 5))
    comparisons = {k: estimate(losses[k]-losses[arms[0]], level=.975) for k in arms[1:]}
    return dict(people=people, methods=results, reductions=comparisons,
                improved=all(improved(c, people) for c in comparisons.values()))


def _endpoints(rows, name, arm):
    samples = [r["results"][name] for r in rows]
    records = [state[arm] for sample in samples for state in sample["states"]]
    quality = qc(records)
    f = 100.*np.array([r["fraction"] for r in records], float).reshape(-1, 2, 2, 3)
    truth = 100.*np.array([r["truth"] for r in rows]).reshape(-1, 2, 2)
    distances = []
    for row, sample in zip(rows, samples, strict=True):
        base = sample["states"][0][arm]
        if base["fraction"] is None:
            distances.append(np.nan)
        else:
            start = np.asarray(sample["start"])-row["center"]
            distances.append(np.linalg.norm(start+base["offset"]))
    d = np.array(distances).reshape(-1, 4)
    x = f[..., 0]
    losses = dict(center=d.mean(1), fraction=np.abs(x-truth).mean((1, 2)),
                  repeat=np.abs(x[:, 1]-x[:, 0]).mean(1))
    for i, key, delta in ((1, "target", 5.), (2, "neighbor", 0.)):
        losses[key] = np.abs(f[..., i]-x-delta).mean((1, 2))
        losses[key+"_independent"] = np.abs(f[:, 1, :, i]-x[:, 0]-delta).mean(1)
    return losses, dict(qc=quality, complete=int(np.isfinite(f).all(axis=(1, 2, 3)).sum()),
                        **{k: estimate(v) for k, v in losses.items()})


def simulation_summary(rows):
    expected = [(i, j, k) for i in range(100) for j in range(2) for k in range(2)]
    if [(r["case"], r["visit"], r["side"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered anatomical experiment")
    if (any(set(r["results"]) != set(STARTS) or any(len(s["states"]) != 3
            for s in r["results"].values()) or not 0 < r["truth"] < 1 for r in rows)
            or np.ptp(np.array([r["truth"] for r in rows]).reshape(-1, 4), axis=1).any()):
        raise ValueError("Missing comparisons or changed anatomy")
    summaries = {}
    for name in STARTS:
        results, losses = {}, {}
        for arm in ARMS:
            losses[arm], results[arm] = _endpoints(rows, name, arm)
        differences = {}
        for arm in ARMS[1:]:
            differences[arm] = {k: estimate(losses[arm][k]-losses["joint"][k], level=.975)
                                for k in ("fraction", "center", "repeat")}
        summaries[name] = dict(methods=results, reductions=differences)
    primary = summaries["qsm"]
    joint = primary["methods"]["joint"]
    separate, fixed = (primary["reductions"][k] for k in ARMS[1:])
    checks = dict(complete=joint["complete"] >= 95,
                  fraction=improved(separate["fraction"], 95),
                  center=improved(separate["center"], 95),
                  fixed=fixed["fraction"]["n"] >= 95 and fixed["fraction"]["median"] >= -.5)
    for key, cap in (("fraction", 2.), ("repeat", 3.), ("target", 1.), ("neighbor", 1.)):
        checks[key+"_limit"] = joint[key]["n"] >= 95 and joint[key]["median"] <= cap
    return dict(people=100, starts=summaries, checks=checks, passed=all(checks.values()))


def tissue_diagnostic(experiments):
    """Compare each simplified condition with the paired original experiment."""
    from .anatomical_phantom import CONDITIONS

    original = experiments["original"]
    if set(experiments) != set(CONDITIONS) or len(original) != 400:
        raise ValueError("Require the full factorial experiment")
    out = {}
    for name in ("manual", "qsm"):
        summaries = {}
        primary = _endpoints(original, name, "joint")[0]
        for key, rows in experiments.items():
            if any(any(before[k] != after[k] for k in ("case", "visit", "side", "truth", "center"))
                   or before["results"][name]["start"] != after["results"][name]["start"]
                   for before, after in zip(original, rows, strict=True)):
                raise ValueError("Unmatched counterfactual")
            results = {}
            for arm in ("joint", "separate"):
                values, metrics = _endpoints(rows, name, arm)
                keys = ("center", "fraction", "neighbor")
                results[arm] = {k: metrics[k] for k in keys}
                if arm == "joint" and key != "original":
                    results["reductions"] = {k: estimate(primary[k]-values[k]) for k in keys}
            summaries[key] = results
        out[name] = summaries
    return out
