"""Prespecified whole-scene and whole-person directional quality summaries."""
import numpy as np

from .anatomical_evidence import estimate, qc, repeat_summary
from .directional_phantom import CASES, CONDITIONS, rank_agreement
from .directional_training import METHODS


def activations(rows, human):
    folds = [fold for row in rows for fold in row["evidence"]]
    if any(len(row["evidence"]) != 2 for row in rows):
        raise ValueError("Incomplete training folds")
    total = len(folds)
    raw = [r["arms"]["multitissue"]["active"] for r in rows]
    new = [r["arms"]["weighted"]["active"] for r in rows]
    scores = dict(total=total, evidence=sum(f["supported"] for f in folds),
                  strength=sum(n for n in raw if n is not None),
                  strength_missing=2*raw.count(None), selected=sum(n for n in new if n is not None),
                  selected_missing=2*new.count(None))
    unit = 8 if human else 2
    for key in (("skill", "null_skill") if human else ("skill",)):
        scores[key] = estimate(np.median(np.array([x[key] for x in folds]).reshape(-1, unit), axis=1))
    if human:
        scores["shuffled"] = sum(r["null"] for r in folds)
    return scores


def simulation_report(records):
    if ([r["case"] for r in records] != list(CASES)
            or any(set(r["results"]) != set(CONDITIONS) for r in records)):
        raise ValueError("Missing, duplicate or mismatched simulated conditions")
    panels, checks = {}, {}
    for condition in CONDITIONS:
        rows = [r["results"][condition] for r in records]
        screen = activations(rows, False)
        rate = screen["evidence"]/screen["total"]
        if condition != "focal":
            checks[condition+"_evidence"] = (rate >= (.90 if condition == "tract" else .75)
                                             if condition in ("tract", "combined") else rate <= .05)
        directions = [r["high"] for r in rows]
        noise = dict(agreement=estimate([d["agreement"] for d in directions]),
                     detected=sum(d["directional"] for d in directions),
                     ratio=estimate([d["ratio"] for d in directions]))
        if condition == "variable":
            checks["dispersion"] = noise["agreement"]["n"] == 100 and noise["agreement"]["median"] >= .70
        if condition == "uniform":
            checks["specificity"] = noise["detected"] <= 10
        drop = {k: sum(r[k] for r in rows) for k in ("losses", "cells", "hits", "flags")}
        if condition in ("dropout", "combined"):
            if drop["losses"] != 400:
                raise ValueError("Unexpected number of injected plane-frames")
            checks[condition+"_loss"] = drop["hits"]/drop["losses"] >= .85
            checks[condition+"_false"] = (drop["flags"]-drop["hits"])/(drop["cells"]-drop["losses"]) <= .02
        losses, results = {}, {}
        truth = np.array([r["truth"] for r in rows])
        for method in METHODS:
            arms = [r["arms"][method] for r in rows]
            errors = 100.*np.abs(np.array([a["fraction"] for a in arms], float)-truth)
            results[method] = dict(error=estimate(errors), quality=qc(arms))
            losses[method] = errors
        paired = {m: estimate(losses[m]-losses["weighted"], level=.975) for m in METHODS[1:]}
        panels[condition] = dict(activation=screen, noise=noise, loss=drop, methods=results, reductions=paired)
    return dict(cases=len(records), conditions=panels, checks=checks, passed=all(checks.values()))


def _typical(values, count):
    return estimate(np.median(np.array(values, float).reshape(count, -1), axis=1))


def measured_report(visits, people):
    if len(visits) != 2*people or any(len(v["sides"]) != 2 for v in visits):
        raise ValueError("Every visit and side is required")
    sides = [s for v in visits for s in v["sides"]]
    screen = activations(sides, True)
    checks = dict(shuffled=screen["shuffled"]/screen["total"] <= .05)
    pairs = [[r["arms"] for r in v["sides"]] for v in visits]
    reliability = repeat_summary(pairs, people, arms=METHODS)
    for method in METHODS:
        fractions = [s["arms"][method]["fraction"] for s in sides]
        reliability["methods"][method]["near_zero"] = sum(x is not None and x <= .00001 for x in fractions)
    quality = {}
    for shell in ("low", "high"):
        values = [s["quality"][shell] for s in sides]
        results = {k: _typical([r[k] for r in values], people) for k in ("scale", "ratio", "skill")}
        for k in ("directional", "cells", "flagged", "dropout", "noisy", "before_dropout", "before_noisy"):
            results[k] = sum(r[k] for r in values)
        results["trials"] = len(values)
        results["affected"] = sum(any(side["quality"][shell]["flagged"] for side in v["sides"])
                                  for v in visits)
        results["bilateral"] = _typical([v["agreement"][shell] for v in visits], people)
        checks[shell+"_dropout"] = results["dropout"]/len(values) >= .85
        checks[shell+"_noisy"] = results["noisy"]/len(values) >= .8
        quality[shell] = results
    motion = []
    for j in (0, 1):
        group = visits[j::2]
        values = [v["motion"] for v in group]
        scales = [np.mean([s["quality"]["high"]["scale"] for s in v["sides"]]) for v in group]
        flags = [sum(s["quality"]["high"]["flagged"] for s in v["sides"]) for v in group]
        motion.append(dict(dispersion=rank_agreement(values, scales), loss=rank_agreement(values, flags)))
    return dict(people=people, quality=quality, activation=screen, checks=checks, motion=motion,
                diagnostics_passed=all(checks.values()), reliability=reliability)
