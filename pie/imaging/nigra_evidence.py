"""Participant-level comparison of individual and fixed-mask nigral segmentation."""
import numpy as np

from .individual_nigra import SIDES


def _summary(x):
    array = np.asarray(x, float)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite outcome")
    samples = np.random.default_rng(20261220).choice(array, (10000, len(array)))
    low, high = np.percentile(np.median(samples, axis=1), [2.5, 97.5])
    return dict(n=len(array), median=float(np.median(array)), ci=[float(low), float(high)])


def segmentation_report(results, *, describe_failures=False):
    """Equal weight per side within a person and paired participant bootstrap."""
    if set(results) != {"individual", "prior"} or any(len(x) != 100 for x in results.values()):
        raise ValueError("Incomplete held-out panel")
    report, values = {}, {}
    for method, rows in results.items():
        sides = {}
        dice = []
        failures = []
        for name, _ in SIDES:
            cases = [row[name] for row in rows]
            d = np.array([r["dice"] for r in cases])
            c = np.array([r["containment"] for r in cases])
            distance = np.array([r["mm"] for r in cases], float)
            present = np.array([r["present"] for r in cases], bool)
            if (not np.array_equal(np.isfinite(distance), present)
                    or np.any((distance < 0) | (d < 0) | (d > 1) | (c < 0) | (c > 1))
                    or np.any(~present & ((d != 0) | (c != 0)))):
                raise ValueError("Invalid side outcome")
            failures.append(np.column_stack((d < .6, ~present | (distance > 2.5), c < .75)))
            dice.append(d)
            sides[name] = dict(dice=_summary(d), containment=_summary(c),
                               mm=_summary(distance[present]) if present.any() else None,
                               present=int(present.sum()),
                               spatial=bool(present.all() and np.median(distance) <= 2.5
                                            and np.median(c) >= .75))
        misses = np.stack(failures, axis=1)
        successes = ~misses.any(axis=(1, 2))
        values[method] = np.mean(dice, axis=0)
        bilateral = _summary(values[method])
        complete = all(s["present"] == 100 for s in sides.values())
        report[method] = dict(sides=sides, bilateral=bilateral, successes=int(successes.sum()),
                              spatial=all(s["spatial"] for s in sides.values()),
                              overlap=bool(complete and bilateral["median"] >= .70
                                           and bilateral["ci"][0] >= .65))
        if describe_failures:
            names = ("dice", "mm", "posterior_containment")
            report[method]["descriptive"] = dict(
                fail_any=int((~successes).sum()),
                fail_both=int(misses.any(axis=2).all(axis=1).sum()),
                fail_either_side=dict(zip(names, misses.any(axis=1).sum(axis=0).tolist())),
            )
    gain = _summary(values["individual"] - values["prior"])
    report["gain"] = gain
    report["primary"] = report["individual"]["overlap"] and gain["ci"][0] > 0
    report["passed"] = report["primary"] and report["individual"]["spatial"]
    return report
