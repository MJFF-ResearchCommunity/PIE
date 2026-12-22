"""Whole-scene and whole-person results for diffusion coordinate prediction."""
from collections import Counter

import numpy as np

from .anatomical_evidence import estimate
from .coordinate_observations import rank_association
from .coordinate_transfer import MODELS, classify
from .pose_phantom import ANGLES, CONDITIONS, SOURCES


def score_summary(scores):
    votes = Counter(classify(s) for s in scores)
    return dict(n=len(scores), counts={k: votes[k] for k in (*MODELS, "unresolved")},
                skills={k: estimate([s[k] for s in scores]) for k in MODELS},
                margin=estimate([s["anatomy"]-s["scanner"] for s in scores]))


def simulation_summary(rows):
    grid = [(angle, flag) for angle in ANGLES for flag in (False, True)]
    if [r["case"] for r in rows] != list(range(100)):
        raise ValueError("Incorrect scene roster")
    for row in rows:
        runs = row["interventions"]
        if ([(r["angle"], r["reordered"]) for r in runs] != grid
                or any(set(r["scores"]) != set(SOURCES) for r in runs)
                or set(row["disturbance"]["scores"]) != set(CONDITIONS)
                or len(row["disturbance"]["agreement"]) != 2):
            raise ValueError("Missing intervention")
    panels, checks = [], {}
    for i, (angle, changed) in enumerate(grid):
        table = {k: score_summary([s["interventions"][i]["scores"][k] for s in rows]) for k in SOURCES}
        if angle == 60 and changed:
            for k in MODELS:
                checks[k] = table[k]["counts"][k] >= 80
            checks["null"] = table["null"]["counts"]["unresolved"] >= 95
        if not angle:
            checks["tie_"+str(int(changed))] = all(
                table[k]["counts"][m] == 0 for k in MODELS[:2] for m in MODELS[:2])
        panels.append(dict(angle=angle, reordered=changed, results=table))
    tests = [r["disturbance"] for r in rows]
    agreement = {k: estimate([np.median([a[k] for a in t["agreement"]]) for t in tests])
                 for k in ("noise", "motion")}
    if any(e["n"] != len(rows) for e in agreement.values()):
        raise ValueError("Missing simulated quality channel")
    models = {k: score_summary([x["scores"][k] for x in tests]) for k in CONDITIONS}
    changes = {k: estimate([t["scores"][k]["anatomy"]-t["scores"]["rotations"]["anatomy"]
                            for t in tests]) for k in CONDITIONS if k != "rotations"}
    quality = {k: v["median"] >= .7 for k, v in agreement.items()}
    quality.update(improved=changes["both"]["low"] > 0, correct=models["both"]["counts"]["anatomy"] >= 80)
    return dict(interventions=panels, checks=checks, passed=all(checks.values()),
                disturbance=dict(models=models, changes=changes, agreement=agreement,
                                 checks=quality, passed=all(quality.values())))


def _participants(pairs):
    values = [s["scores"]["primary"] for s in pairs if "primary" in s["scores"]]
    return dict(planned=len(pairs), **score_summary(values))


def _describe(pairs):
    visits = [v for pair in pairs for v in pair["visits"]]
    if any(len(p["visits"]) != 2 for p in pairs):
        raise ValueError("Expected pairs")
    background = [v["background"] for v in visits]
    missing = sum(row.count(None) for row in background)
    channels = {}
    for key in visits[0]["associations"]:
        summaries = []
        for pair in pairs:
            x = [v["associations"][key] for v in pair["visits"] if v["associations"][key] is not None]
            if x:
                summaries.append(np.median(x))
        valid = sum(v["associations"][key] is not None for v in visits)
        channels[key] = dict(scans=valid, typical=estimate(summaries))
    motion = {key: estimate([np.median([np.median(v["motion"][key]) for v in p["visits"]])
                             for p in pairs]) for key in visits[0]["motion"]}
    baseline = [rank_association([v["b0"] for v in visits[j::2]],
                                 [v["scale"] for v in visits[j::2]], required=3) for j in (0, 1)]
    return dict(correlations=channels, motion=motion, b0=baseline,
                fluctuation=estimate([np.median([v["b0"] for v in p["visits"]]) for p in pairs]),
                frames=sum(map(len, background)), unavailable=missing,
                complete=sum(None not in row for row in background))


def observed_summary(pairs, name):
    if len(pairs) != {"later": 7, "scanner": 20}[name] or any(len(p["sides"]) != 2 for p in pairs):
        raise ValueError("Incomplete paired inventory")
    expected = 60 if name == "later" else 50
    if any(len(v["dispersion"]) != expected or len(v["background"]) != expected
           for p in pairs for v in p["visits"]):
        raise ValueError("Missing high-shell frames")
    main = _participants(pairs)
    rotated = _participants([p for p in pairs if p["pose"] >= 15.])
    eligible = rotated["planned"] >= 5 and rotated["n"] == rotated["planned"]
    rotated.update(eligible=eligible, supported=eligible and rotated["margin"]["low"] > 0)
    failures = Counter(s["reason"] for p in pairs for s in p["sides"] if "reason" in s)
    schedules = {k: dict(angle=estimate([p[k] for p in pairs]), changed=sum(p[k] > 1. for p in pairs))
                 for k in ("scanner", "image")}
    sensitivity = {}
    for k in (("noise", "motion", "both") if name == "later" else ("noise",)):
        sensitivity[k] = estimate([p["scores"][k]["anatomy"]-p["scores"]["primary"]["anatomy"]
                                   for p in pairs if k in p["scores"]])
    return dict(primary=main, rotated=rotated, pose=estimate([p["pose"] for p in pairs]),
                extent=[min(p["pose"] for p in pairs), max(p["pose"] for p in pairs)],
                samples=estimate([np.mean([s["samples"] for s in p["sides"]]) for p in pairs if p["scores"]]),
                failed_sides=dict(failures), schedules=schedules, quality=_describe(pairs),
                changes=sensitivity)
