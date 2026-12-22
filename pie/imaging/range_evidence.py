"""Prediction-set coverage and paired decisions under changed source strength."""
from collections import Counter

import numpy as np

from .amplitude_range import AmplitudeRange, CLASSES
from .mixed_frames import source_set
from .separation_phantom import NOMINAL
from .signal_map_evidence import interval


def _counts(sets, label, expected, main):
    unique = {i: s[0] for i, s in enumerate(sets) if len(s) == 1}
    right = {i for i, name in unique.items() if name == label}
    wrong = len(unique)-len(right)
    covered = sum(label in s for s in sets)
    return right, dict(calls=dict(Counter(unique.values())), correct=len(right), covered=covered,
                       singleton=len(unique), wrong=wrong, missing=expected-len(sets),
                       error_rate=wrong/len(unique) if unique else None, empty=sum(not s for s in sets),
                       multiple=sum(len(s) > 1 for s in sets),
                       passed=(covered >= 54 and len(unique) >= 42 and wrong <= 3) if main else None)


def summarize_ranges(rows, fixed, flexible):
    if len(rows) != 60:
        raise ValueError("Need the full variable-strength panel")
    used = [r for r in rows if "failure" not in r]
    report = dict(complete=len(used), scenes={})
    region = AmplitudeRange()
    for key in (*CLASSES, "a75", "a25", "a90", "a10"):
        pairs = [r["scenes"][key]["pair"] for r in used]
        targets = [r["truth"][key] for r in used]
        old = [source_set(p, NOMINAL, fixed) for p in pairs] if fixed else []
        new = [region.compatible(p, flexible) for p in pairs] if flexible else []
        label = key if key in CLASSES else "mixed"
        a, previous = _counts(old, label, len(rows), key in CLASSES)
        b, updated = _counts(new, label, len(rows), key in CLASSES)
        errors = [np.abs(np.subtract(p, t)) for p, t in zip(pairs, targets, strict=True)]
        report["scenes"][key] = dict(nominal=previous, variable=updated, gained=len(b-a), lost=len(a-b),
                                     errors=[interval([v[i] for v in errors]) for i in range(2)],
                                     calls=dict(Counter(r["scenes"][key]["call"] for r in used)))
    for method in ("nominal", "variable"):
        report[method] = all(report["scenes"][k][method]["passed"] for k in CLASSES)
    mixed = report["scenes"]["mixed"]
    report["improved"] = report["variable"] and mixed["gained"]-mixed["lost"] >= 12
    return report
