"""Whole-case evaluation of anatomical specificity and calibrated prediction sets."""
from collections import Counter

import numpy as np

from .anatomical_separation import METHODS
from .mixed_frames import frame_design, source_set
from .separation_phantom import NOMINAL, POSES, SCENES
from .signal_map_evidence import interval


def _paired(rows, a, b, accessor):
    return interval([accessor(row[a])-accessor(row[b]) for row in rows
                     if "failure" not in row[a] and "failure" not in row[b]])


def _alignment(rows, name):
    values, support = [], 0
    for row in rows:
        pairs = [a[name] for a in row.get("alignment", [])]
        common = [[v["aligned"], v["exchanged"]] for v in pairs if None not in v.values()]
        if common:
            values.append(np.mean(common, axis=0))
            support += len(common)
    return dict(comparisons=support, aligned=interval([a for a, b in values]),
                exchanged=interval([b for a, b in values]), gain=interval([a-b for a, b in values]))


def _gated(used, scene, radii, total):
    ready = used if radii is not None else []
    sets = [source_set(row["scenes"][scene]["pair"], NOMINAL, radii) for row in ready]
    calls = [s[0] for s in sets if len(s) == 1]
    label = dict(split="silent", noise="silent", unequal="mixed").get(scene, scene)
    errors = sum(c != label for c in calls)
    covered = sum(label in s for s in sets)
    return dict(singleton=len(calls), covered=covered, wrong=errors, calls=dict(Counter(calls)),
                error_rate=errors/len(calls) if calls else None, missing=total-len(sets),
                empty=sum(not s for s in sets), multiple=sum(len(s) > 1 for s in sets),
                passed=(covered >= 54 and len(calls) >= 42 and errors <= 3) if scene in NOMINAL else None)


def summarize(rows, radii):
    if len(rows) != 60:
        raise ValueError("Expected the held-out 60 cases")
    out = dict(designs={str(i): frame_design(POSES[:i]) for i in (1, 2, 3, 5)},
               overlap={k: _alignment(rows, k) for k in ("stn", "red")})
    supports = [v["omitted"] for row in rows for v in row.get("alignment", []) if "omitted" in v]
    if supports:
        out["support"] = dict(total=len(supports), stn=sum(v[0] for v in supports),
                              red=sum(v[1] for v in supports), both=sum(all(v) for v in supports))
    for method in METHODS:
        used = [r[method] for r in rows if "failure" not in r[method]]
        failed = Counter(r[method]["failure"] for r in rows if "failure" in r[method])
        table = dict(complete=len(used), failures=dict(failed))
        table["spatial"] = {k: interval([r["spatial"][k] for r in used])
                            for k in ("stn", "red", "nuclei", "band", "gain", "error", "target")}
        scenes = {}
        for key in SCENES:
            data = [r["scenes"][key] for r in used]
            values = {k: interval([v[k] for v in data]) for k in ("error", "prediction")}
            values["calls"] = dict(Counter(v["call"] for v in data))
            values["amplitudes"] = [interval([v["pair"][j] for v in data]) for j in range(2)]
            if method == "prior":
                values["legacy"] = dict(Counter(v["legacy"] for v in data))
            if method == "smooth":
                values["gated"] = _gated(used, key, radii, len(rows))
                values["error_reduction"] = _paired(
                    rows, "prior", "smooth", lambda m: m["scenes"][key]["error"])
            scenes[key] = values
        out[method] = dict(**table, scenes=scenes)
    candidate = out["smooth"]
    reductions = {k: _paired(rows, "prior", method, lambda m: m["spatial"][k])
                  for k, method in (("nuclei", "atlas"), ("band", "smooth"))}
    checks = {k: v["n"] >= 54 and v["lower"] > 0 for k, v in reductions.items()}
    common = [r for r in rows if all("failure" not in r[k] for k in METHODS)]
    gain, old = candidate["spatial"], out["prior"]["spatial"]
    checks.update(complete=len(common) >= 54,
                  target=bool(candidate["complete"] and .75 <= gain["target"]["median"] <= 1.25),
                  error=bool(candidate["complete"] and out["prior"]["complete"] and
                             gain["error"]["median"]-old["error"]["median"] <= .05))
    out["spatial"] = dict(reductions=reductions, checks=checks, complete=len(common),
                          passed=all(checks.values()))
    t = candidate["scenes"]
    checks = {k: t[k]["calls"].get(k, 0) >= n for k, n in (("anatomy", 48), ("scanner", 48), ("mixed", 42))}
    checks.update(complete=candidate["complete"] >= 54,
                  silent=candidate["complete"]-t["silent"]["calls"].get("silent", 0) <= 3,
                  error=all(t[k]["error"]["n"] and t[k]["error"]["median"] <= .06 for k in NOMINAL))
    out["joint"] = dict(checks=checks, passed=all(checks.values()))
    out["uncertainty"] = dict(passed=all(t[k]["gated"]["passed"] for k in NOMINAL))
    return out
