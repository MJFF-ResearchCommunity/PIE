"""Preregistered whole-person decisions for the multitissue comparison."""
import numpy as np

from .anatomical_evidence import _endpoints, estimate, improved, repeat_summary
from .anatomical_phantom import STARTS
from .multitissue_experiment import METHODS, NEW


def diagnostics(records):
    """Count usable fold diagnostics explicitly, including rejected tensor fits."""
    active = [r["active"] for r in records if r["active"] is not None]
    if any(n not in (0, 1, 2) for n in active):
        raise ValueError("Invalid number of active folds")
    f = [r["fraction"] for r in records if r["fraction"] is not None]
    return dict(active=sum(active), observed=2*len(active), planned=2*len(records),
                capped=sum(r["limits"] for r in records), valid=len(f),
                near_zero=sum(x <= 1.e-5 for x in f))


def empirical(rows, people):
    out = repeat_summary(rows, people, arms=METHODS)
    for arm in NEW:
        diag = diagnostics([s[arm] for row in rows for s in row])
        out["methods"][arm]["folds"] = diag
    return out


def verify_panel(rows, names):
    roster = [(i, v, h) for i in range(100) for v in (0, 1) for h in (0, 1)]
    if [(r["case"], r["visit"], r["side"]) for r in rows] != roster:
        raise ValueError("Missing, duplicated or mismatched anatomy records")
    for i, r in enumerate(rows):
        if (set(r["results"]) != set(names) or not 0 < r["truth"] < 1
                or r["truth"] != rows[i-i%4]["truth"] or r["center"] != rows[i-i%4+i%2]["center"]):
            raise ValueError("Incorrect starts or changed anatomy between visits")
        for entry in r["results"].values():
            if (len(entry["states"]) != 3 or
                    any(set(state) != set(METHODS) for state in entry["states"])):
                raise ValueError("Incomplete intervention comparison")


def score_start(rows, name):
    losses, results = {}, {}
    for arm in METHODS:
        losses[arm], results[arm] = _endpoints(rows, name, arm)
        if arm in NEW:
            baseline = [r["results"][name]["states"][0][arm] for r in rows]
            results[arm]["baseline"] = diagnostics(baseline)
    paired = {}
    for arm in METHODS[1:]:
        paired[arm] = {k: estimate(losses[arm][k]-losses[NEW[0]][k], level=.975)
                       for k in ("center", "fraction", "repeat", "target", "neighbor")}
    return dict(methods=results, reductions=paired)


def decisions(start):
    joint, stationary = (start["methods"][k] for k in NEW)
    paired = start["reductions"]
    checks = dict(complete=joint["complete"] >= 95)
    for key, cap in dict(fraction=2., repeat=3., target=1., neighbor=1.).items():
        value = joint[key]
        checks[key+"_limit"] = value["n"] >= 95 and value["median"] <= cap
    for name in METHODS[1:]:
        checks[name+"_matched"] = paired[name]["fraction"]["n"] >= 95
    for name in ("joint", "separate"):
        for k in ("center", "fraction"):
            checks[name+"_"+k] = improved(paired[name][k], 95)
    fixed = paired["fixed"]["fraction"]
    checks["fixed_tolerance"] = fixed["n"] >= 95 and fixed["median"] >= -.5
    movement = {k: improved(paired["stationary"][k], 95) for k in ("center", "fraction")}
    a, b = joint["neighbor"], stationary["neighbor"]
    movement["neighbor"] = min(a["n"], b["n"]) >= 95 and a["median"] <= b["median"]
    return dict(checks=checks, passed=all(checks.values()), movement_checks=movement,
                movement_passed=all(movement.values()))


def simulated(rows, panel):
    if panel not in ("challenge", "original", "negative"):
        raise ValueError("Unknown panel")
    names = ("qsm",) if panel == "negative" else STARTS
    verify_panel(rows, names)
    results = {k: score_start(rows, k) for k in names}
    output = dict(people=100, starts=results)
    if panel == "challenge":
        output.update(decisions(results["qsm"]))
    elif panel == "negative":
        base = results["qsm"]
        folds = base["methods"]["multitissue"]["baseline"]
        matched = base["reductions"]["separate"]["fraction"]
        checks = dict(activation=folds["observed"] == folds["planned"]
                      and folds["active"] <= .05*folds["planned"],
                      fraction=matched["n"] >= 95 and matched["median"] >= -.5)
        output.update(checks=checks, passed=all(checks.values()))
    return output
