"""Aggregate signed map measurements at person level with fixed coverage rules."""
from collections import Counter

import numpy as np


def interval(values):
    x = np.asarray(values, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Use finite person summaries only")
    result = dict(n=len(x), median=float(np.median(x)) if len(x) else None, lower=None, upper=None)
    if len(x) >= 2:
        draws = np.random.default_rng(20261226).choice(x, size=(10000, len(x)))
        result["lower"], result["upper"] = np.percentile(np.median(draws, 1), [2.5, 97.5]).tolist()
    return result


def map_summary(records, expected):
    if len(records) != expected or any(len(p) != 2 for p in records):
        raise ValueError("Keep all people and both sides")
    used = [p for p in records if all("failure" not in side for side in p)]
    answer = dict(people=expected, complete=len(used), peaks=len(used)*4,
                  failures=dict(Counter(x["failure"] for p in records for x in p if "failure" in x)))
    for key in ("primary", "raw", "shuffled"):
        rows = [[side[key] for side in pair] for pair in used]
        stats = {}
        for metric in ("held", "sphere", "reference", "separation", "radius", "distance",
                       "lateral", "anterior", "superior"):
            stats[metric] = np.array([np.mean([r[metric] for r in p]) for p in rows])
        stats.update(advantage=stats["held"]-stats["sphere"], vs_center=stats["held"]-stats["reference"])
        table = {k: interval(v) for k, v in stats.items()}
        for name in ("boundary", "whole", "outside", "posterior"):
            table[name] = sum(r[name] for p in rows for r in p)
        table["stable"] = (len(used) >= .9*expected and len(used) >= 2
                           and table["advantage"]["lower"] > 0 and table["separation"]["median"] <= 3.
                           and table["boundary"] <= .2*len(used)*4)
        table["posterior_support"] = (table["stable"] and table["posterior"] >= .75*len(used)*4
                                      and table["distance"]["median"] <= 2.)
        answer[key] = table
    answer["passed"] = answer["primary"]["posterior_support"] and not answer["shuffled"]["stable"]
    return answer


def window_sensitivity(previous, wide):
    """Pair each side and selection fold across the two locked search fields."""
    report = {}
    for arm in ("primary", "raw", "shuffled"):
        values, beyond, escaped, eligible = [], 0, 0, 0
        for small, large in zip(previous, wide, strict=True):
            if any("failure" in side for side in small+large):
                continue
            distances = []
            for s, t in zip(small, large, strict=True):
                a, b = np.asarray(s[arm]["peaks"]), np.asarray(t[arm]["peaks"])
                center = np.asarray(t["anchor"])
                edge = np.linalg.norm(a-center, axis=1) >= 5.5-1.e-9
                far = np.linalg.norm(b-center, axis=1) > 6.+1.e-9
                eligible += int(edge.sum())
                escaped += int((far & edge).sum())
                beyond += int(far.sum())
                distances.extend(np.linalg.norm(a-b, axis=1))
            values.append(np.mean(distances))
        report[arm] = dict(moved=interval(values), beyond=beyond, prior_edge=eligible, escaped=escaped)
    return report
