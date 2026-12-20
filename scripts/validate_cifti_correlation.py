"""Registered precision selection and independent CIFTI tests."""
import argparse
from collections import Counter
from hashlib import md5, sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from analyse_fmri_validation import _icc31
from collect_icv_repeats import seal
from pie.imaging.cifti_correlation import audit_cifti
from pie.imaging.rest_audit import paired_patterns

PINS = {"rest": "195901555534d2a3c37b4e02f564b7ae2db713a70b04af3a9d26539c4b4aae5a",
        "lead": "f2f1fa7602141c856648a11e38ab723d923a0e87d207ed565c706151dccb1334",
        "multi": "2bcff0fc58e64aff0a44078b95969744b9f17ba0a564af5edc9c26fc31803d3b"}
N = {"rest": 28, "lead": 87, "multi": 34}


def load_manifest(base, study):
    raw = (base / f"manifest-{study}.json").read_bytes()
    if sha256(raw).hexdigest() != PINS[study]:
        raise ValueError("Manifest mismatch")
    return json.loads(raw)


def verified(base, key, items):
    path = base / key
    size, tag = items[key]
    if path.stat().st_size != size or md5(path.read_bytes()).hexdigest() != tag:
        raise ValueError("Derivative file changed")
    return path


def repeat_panel(rows, longitudinal):
    people = sorted({k[0] for k in rows})
    visits = (1, 2) if longitudinal else (1,)
    complete = [s for s in people if all((s, v, r) in rows for v in visits for r in (1, 2))]
    edges, fc = [], []
    for part in (1, 2):
        runs = (1, 2) if longitudinal else (part,)
        visit = part if longitudinal else 1
        sets = [[rows[s, visit, r] for r in runs] for s in complete]
        edges.append(np.stack([np.mean([o[0] for o in group], axis=0) for group in sets]))
        fc.append(pd.DataFrame([pd.DataFrame([o[1] for o in group]).mean(skipna=False)
                                for group in sets]).sort_index(axis=1).to_numpy())
    ok = np.isfinite(fc).all(axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        icc = _icc31(*(x[:, ok] for x in fc))
    good = icc[np.isfinite(icc)]
    return dict(paired_patterns(*edges), complete_features=int(ok.sum()), estimable=len(good),
                median_icc=float(np.median(good)) if len(good) else None)


def summarize(checks, name):
    data = [x[name] for x in checks]
    sums = {k: sum(r[k] for r in data) for k in ("edges", "exact", "mask", "outside", "passed")}
    maxima = {k: max((r[k] for r in data if r[k] is not None), default=None) for k in ("max_z", "max_r")}
    return {**sums, **maxima}


def assess(base, original, study, products):
    manifest = load_manifest(base, study)
    tables = load_manifest(original, "rest") if study == "lead" else manifest
    result = {"products": products, "planned": 2 * N[study], "passed": True, "atlases": {}}
    panels = {}
    for size in (156, 456):
        atlas = f"4S{size}Parcels"
        table, = [k for k in tables if atlas in k and k.endswith("dseg.tsv")]
        label = verified(original if study == "lead" else base, table, tables)
        seen, checks, issues, rows = set(), [], Counter(), {}
        for k in sorted(manifest):
            if atlas not in k or not k.endswith("timeseries.tsv"):
                continue
            person, visit, run = re.search(r"/(sub-\d+)/ses-(\d+)/func/.*_run-(\d+)_", k).groups()
            key = (person, int(visit), int(run))
            if key in seen:
                raise ValueError("Duplicate run")
            seen.add(key)
            ref = k.replace("mean_timeseries", "pearsoncorrelation_relmat")
            try:
                stats, z, means = audit_cifti(verified(base, k, manifest),
                                              verified(base, ref, manifest), label, products=products)
                if len(z) != size * (size-1) // 2:
                    raise ValueError("Wrong atlas size")
            except (ValueError, KeyError, FileNotFoundError) as exc:
                issues[type(exc).__name__] += 1
                continue
            checks.append(stats)
            rows[key] = (z, means)
        if len(seen) != N[study]:
            raise ValueError("Changed run sample")
        summary = {name: summarize(checks, name) for name in ("classic", "candidate")}
        summary.update(issues=dict(issues), planned=N[study],
                       gained=sum(c["candidate"]["passed"] and not c["classic"]["passed"] for c in checks),
                       lost=sum(c["classic"]["passed"] and not c["candidate"]["passed"] for c in checks))
        result["atlases"][atlas] = summary
        result["passed"] &= summary["candidate"]["passed"] == N[study]
        panels[atlas] = rows
    if result["passed"] and study != "rest":
        if set(panels["4S156Parcels"]) != set(panels["4S456Parcels"]):
            raise ValueError("Different paired samples across atlases")
        for atlas, rows in panels.items():
            summary = result["atlases"][atlas]
            summary["within"] = repeat_panel(rows, False)
            summary["between"] = repeat_panel(rows, True)
    return result


def choose(results):
    def exact(p):
        atlas = results[p]["atlases"].values()
        if any(r["issues"] or r["candidate"]["mask"] != N["rest"] for r in atlas):
            raise ValueError("Incomplete development data")
        return sum(r["candidate"]["exact"] for r in atlas)
    return max(("promoted", "single"), key=exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("study", choices=PINS)
    parser.add_argument("--lock")
    args = parser.parse_args()
    selection = args.work / "arithmetic.json"
    if args.study == "rest":
        trial = {p: assess(args.original, args.original, "rest", p) for p in ("promoted", "single")}
        seal(selection, dict(choice=choose(trial), development=trial))
    else:
        raw = selection.read_bytes()
        if sha256(raw).hexdigest() != args.lock:
            parser.error("Supply the locked arithmetic digest")
        choice = json.loads(raw)["choice"]
        result = assess(args.work, args.original, args.study, choice)
        seal(args.work / (args.study + "-results.json"), result)
