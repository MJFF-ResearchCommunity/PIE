"""Paired human spatial controls with registered anatomical nuisance profiles."""
from collections import Counter

import numpy as np
from nibabel.affines import apply_affine

from .anatomical_separation import METHODS, separation_weights
from .nigral_origin import Geometry
from .origin_pairs import OFFSETS, OriginScan, fixed_filter
from .posterior_map import posterior_map
from .regional_signal import UnresolvedRegion
from .signal_map_evidence import interval


def prepare_side(sample, side, seed, atlas, *, template=None):
    scan = OriginScan.from_sample(sample, side, seed=seed)
    transform = sample["to_source"]
    region = posterior_map(sample["patch"], sample["source_grid"], side, transform)
    anchor = apply_affine(transform, region.center)
    columns, tracts = {}, {}
    for key, g in scan.fields.items():
        ras = Geometry(g.fractions, apply_affine(transform, g.xyz), g.planes)
        columns[key] = atlas.sample(ras, anchor+OFFSETS[key], side)
        if template is not None:
            tracts[key] = template.outside(ras, anchor+OFFSETS[key], side)
    if template is not None:
        return scan, columns, tracts
    return scan, columns


def _side(first, second, allow_empty):
    if len(first) != len(second) or len(first) not in (2, 3):
        raise ValueError("Mismatched tract information")
    a, ca = first[:2]
    b, cb = second[:2]
    scores = {method: {} for method in (*METHODS, "two_modes")}
    if len(first) == 3:
        scores["tract"] = {}
    for arm in ("high", "shuffled"):
        y, z = a.shells[arm].full, b.shells[arm].full
        filters = fixed_filter(y, a.fields, z, b.fields)
        for key in OFFSETS:
            if key != "center" and arm == "shuffled":
                continue
            metric = key if arm == "high" else arm
            scores["two_modes"][metric] = filters[key].get("two")
            if "tract" in scores:
                try:
                    w = separation_weights(a.fields[key], ca[key], allow_empty=allow_empty, tracts=first[2][key])
                    v = separation_weights(b.fields[key], cb[key], allow_empty=allow_empty, tracts=second[2][key])
                    scores["tract"][metric] = float((w @ y) @ (v @ z))
                except UnresolvedRegion:
                    scores["tract"][metric] = None
            for method in METHODS:
                try:
                    w = separation_weights(a.fields[key], ca[key], method, allow_empty=allow_empty)
                    v = separation_weights(b.fields[key], cb[key], method, allow_empty=allow_empty)
                    scores[method][metric] = float((w @ y) @ (v @ z))
                except UnresolvedRegion:
                    scores[method][metric] = None
    return scores


def spatial_pair(first, second, *, allow_empty=False):
    """Retain both hemispheres and fail a comparison if any shift is missing."""
    if len(first) != 2 or len(second) != 2:
        raise ValueError("Expected paired bilateral acquisitions")
    sides = [_side(a, b, allow_empty) for a, b in zip(first, second, strict=True)]
    results = {}
    for method in sides[0]:
        missing = [k for k in sides[0][method] if any(s[method][k] is None for s in sides)]
        if missing:
            results[method] = dict(missing=missing)
            continue
        metrics = {k: float(np.mean([s[method][k] for s in sides])) for k in sides[0][method]}
        displaced = [metrics[k] for k in OFFSETS if k != "center"]
        metrics["average"] = float(np.mean(displaced))
        for k in (*OFFSETS, "average", "shuffled"):
            if k != "center":
                metrics["vs_"+k] = metrics["center"]-metrics[k]
        results[method] = metrics
    return results


def spatial_summary(rows, expected):
    if expected < 2 or len(rows) != expected:
        raise ValueError("Incomplete panel")
    report = dict(people=expected, pose_pairs_identifiable=0)
    for method in rows[0]:
        use = [r[method] for r in rows if "missing" not in r[method]]
        missed = Counter(m for r in rows for m in r[method].get("missing", []))
        values = {k: interval([x[k] for x in use]) for k in use[0]} if use else {}
        passed = (len(use) >= .9*expected and values["vs_shuffled"]["lower"] > 0.
                  and values["vs_average"]["lower"] > 0.)
        report[method] = dict(complete=len(use), missing=dict(missed), passed=passed, **values)
    return report
