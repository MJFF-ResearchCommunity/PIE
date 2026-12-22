"""Acquire native, disjoint mixture fields and compare paired directional profiles."""
from dataclasses import dataclass

import numpy as np

from .coordinate_transfer import fsl_to_ras
from .nigral_origin import AngularShell, Geometry, normalize_shell, posterior_repeat_score, transferred_power
from .nigral_sampling import _rigid
from .posterior_map import posterior_map
from .regional_signal import UnresolvedRegion

OFFSETS = dict(center=np.zeros(3), left=[-3., 0., 0.], right=[3., 0., 0.],
               posterior=[0., -3., 0.], anterior=[0., 3., 0.],
               inferior=[0., 0., -3.], superior=[0., 0., 3.])
ARMS = ("high", "low", "shuffled")


def spatial_controls(prior, xyz, ijk, r):
    """Re-evaluate a registered prior at fixed sample coordinates."""
    fields = {}
    for key, offset in OFFSETS.items():
        # Corrections act on the source of physical observations in DWI RAS.
        delta = np.r_[r.T @ offset, 0.]
        fractions = prior.base if key == "center" else prior.evaluate(delta)
        fields[key] = Geometry(fractions, xyz, ijk[:, 2])
    return fields


@dataclass(frozen=True)
class OriginScan:
    fields: dict
    shells: dict

    @classmethod
    def from_sample(cls, sample, side, *, seed):
        transform, grid = _rigid(sample["to_source"]), sample["grid"]
        r = transform[:3, :3]
        region = posterior_map(sample["patch"], sample["source_grid"], side, transform)
        ijk = region.voxels(grid, sample["shape"])
        if not np.array_equal(ijk, sample[f"indices{side}"]):
            raise ValueError("Changed native measurements")
        prior, xyz, _ = region.design(ijk, grid)
        fields = spatial_controls(prior, xyz, ijk, r)
        b, v = sample["b"], sample["v"]
        values = sample[f"signal{side}"]
        shells = {}
        groups = np.rint(b/100.)
        nonzero = np.unique(groups[b > 50])
        if (len(nonzero) != 2 or np.any((b > 5) & (b <= 50)) or not (b <= 5).any()
                or not np.isfinite(b).all() or (b < 0).any() or v.shape != (3, len(b))
                or values.shape != (len(ijk), len(b))):
            raise ValueError("Expected two shells with aligned baselines")
        for name, label in zip(("low", "high"), nonzero, strict=True):
            use = groups == label
            y = normalize_shell(values[:, use], values[:, b <= 5])
            directions = r @ fsl_to_ras(v[:, use], grid)
            shells[name] = AngularShell.fit(y, directions)
            if name == "high":
                shuffle = np.random.default_rng(seed).permutation(directions, axis=1)
                shells["shuffled"] = AngularShell.fit(y, shuffle)
        return cls(fields, shells)


def compare_sides(first, second, arm):
    """Score one hemisphere in both transfer directions, never replacing failed controls."""
    f, s = first.shells[arm], second.shells[arm]
    a, b = first.fields["center"], second.fields["center"]
    report = dict(power=[], scores={})
    for args in ((f, a, s, b), (s, b, f, a)):
        try:
            report["power"].append(transferred_power(*args))
        except UnresolvedRegion as exc:
            report["power"].append(dict(failure=str(exc)))
    for key in OFFSETS:
        try:
            score = posterior_repeat_score(f.full, first.fields[key], s.full, second.fields[key])
        except UnresolvedRegion as exc:
            score = dict(failure=str(exc))
        report["scores"][key] = score
    return report


def _mean(values):
    return None if not values or None in values else float(np.mean(values))


def bilateral(sides):
    """One number per person. Missing sides, shifts or transfers fail closed."""
    if len(sides) != 2 or any(len(row["power"]) != 2 for row in sides):
        raise ValueError("Both sides and transfers required")
    readings = [m for row in sides for m in row["power"]]
    person = dict(share=_mean([r.get("share") for r in readings]))
    for zone in ("exterior", "interface", "core"):
        for kind in ("mode", "total", "n"):
            person[zone+"_"+kind] = _mean([r.get("zones", {}).get(zone, {}).get(kind) for r in readings])
    for kind in ("mode", "total"):
        ext, core = (person[z+"_"+kind] for z in ("exterior", "core"))
        person["change_"+kind] = core-ext if core is not None and ext is not None else None
    for method in ("raw", "one", "two"):
        person[method] = _mean([row["scores"]["center"].get(method) for row in sides])
    sham = _mean([row["scores"][k].get("two") for row in sides for k in OFFSETS if k != "center"])
    actual = person["two"]
    person["shifted"] = sham
    person["advantage"] = actual-sham if actual is not None and sham is not None else None
    return person


def fixed_filter(a, fields_a, b, fields_b):
    """Hold both exterior definitions fixed and change only the unmixing weights."""
    outside = (fields_a["center"], fields_b["center"])
    scores = {}
    for key in OFFSETS:
        try:
            scores[key] = posterior_repeat_score(a, fields_a[key], b, fields_b[key], exterior=outside)
        except UnresolvedRegion as exc:
            scores[key] = dict(failure=str(exc))
    return scores


def paired_location(sides):
    """Center minus shifted controls with left and right coded by anatomical side."""
    if len(sides) != 2 or any(set(row) != set(OFFSETS) for row in sides):
        raise ValueError("Both sides and all displacements required")
    if any("failure" in v for row in sides for v in row.values()):
        return None
    differences = {}
    for key in ("raw", "one", "two"):
        center = float(np.mean([r["center"][key] for r in sides]))
        metrics = dict(center=center)
        for name in ("lateral", "medial", "posterior", "anterior", "inferior", "superior"):
            positions = {"lateral": ("left", "right"), "medial": ("right", "left")}.get(name, (name, name))
            metrics[name] = center-.5*(sides[0][positions[0]][key]+sides[1][positions[1]][key])
        metrics["advantage"] = float(np.mean([v for k, v in metrics.items() if k != "center"]))
        differences[key] = metrics
    return differences
