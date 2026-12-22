"""Register repeat scans without using fitted fractions and score planned contrasts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nigral_agreement import _median
from pie.imaging.water_geometry import register_baselines
from pie.imaging.water_pairs import (
    SEED, associations, compare_measurements, difference, match_samples, scanner_quality, stratum_report,
)
from pie.imaging.water_support import CALIBRATED, METHODS
from prepare_paired_dwi import signature
from score_water_sources import SIZE

PAIRS = {"prisma": (0, 1), "skyra": (2, 3), "cross_first": (0, 2), "cross_second": (1, 3)}


def match(item):
    directory, indices, locks, regions = item
    inputs = []
    for i, digest in zip(indices, locks, strict=True):
        path = directory / f"{i}.npz"
        if signature(path) != digest:
            raise ValueError("Changed sample after fitting")
        with np.load(path, allow_pickle=False) as v:
            inputs.append({k: v[k] for k in v.files})
    before, after = inputs
    result = dict(issue="unavailable", dice=None, regions={})
    if not all(bool(r["placed"]) for r in inputs):
        return result
    try:
        tx, dice = register_baselines(*(nib.Nifti1Image(v["mean"], v["affine"]) for v in inputs))
    except (ValueError, RuntimeError):
        return dict(result, issue="registration")
    if dice < .80:
        return dict(result, issue="overlap", dice=dice)
    matches = {k: match_samples(before, after, k, tx) for k in regions}
    return dict(dice=dice, issue="", regions=matches, transform=tx.tolist())


def _read(row, name, mask, method):
    return row["regions"].get(name, {}).get("arms", {}).get(mask, {}).get(method, {})


def _table(rows, name, mask, method):
    return np.asarray([r.get("mean") for r in (_read(v, name, mask, method) for v in rows)], float)


def counts(rows, name, mask, method):
    records = [_read(row, name, mask, method) for row in rows]
    return dict(measured=sum(r.get("mean") is not None for r in records),
                attempted=sum(sum(r.get("total", [])) for r in records),
                returned=sum(r.get("returned", 0) for r in records),
                checked=sum(r.get("checked", 0) for r in records),
                eligible=sum(r.get("eligible", 0) for r in records))


def aggregate(rows, primary, spatial, schedule, matches):
    results, total = {}, {}
    for name in spatial:
        total[name] = {}
        for mask in (("full", "interior", "fixed") if name == "individual" else ("full",)):
            methods = METHODS if name == primary and mask == "full" else CALIBRATED
            total[name][mask] = {k: counts(rows, name, mask, k) for k in methods}

    for label, indices in schedule.items():
        idx = np.asarray(indices)
        pairs = [[rows[i]["qc"] for i in pair] for pair in idx]
        items = matches[label]
        dice = [item["dice"] for item in items]
        reference = _table(rows, primary, "full", "weaker")[idx]
        study = {}
        for name in spatial:
            masks = {}
            full = _table(rows, name, "full", "weaker")[idx]
            for mask, methods in total[name].items():
                weaker = _table(rows, name, mask, "weaker")[idx]
                control = _table(rows, name, mask, "control")[idx]
                by_method = {}
                for method in methods:
                    values = _table(rows, name, mask, method)[idx]
                    report = compare_measurements(values, control)
                    report.update(vs_weaker_same_mask=_median(difference(values)-difference(weaker), SEED),
                                  vs_primary_weaker=_median(difference(values)-difference(reference), SEED),
                                  vs_full_weaker=_median(difference(values)-difference(full), SEED))
                    by_method[method] = report
                masks[mask] = by_method
            selected = [m["regions"].get(name) for m in items]
            study[name] = dict(masks=masks, support=stratum_report(selected, full))
        coverage = [(m["regions"].get(primary) or {}).get("coverage") for m in items]
        results[label] = dict(regions=study, dice=_median(dice, SEED),
                              issues=dict(Counter(r["issue"] for r in items if r["issue"])),
                              associations=associations(pairs, difference(reference), dice, coverage))
    return dict(totals=total, contrasts=results,
                missing_visits=dict(Counter(v["qc"]["issue"] for v in rows if not v["placed"])),
                calibration_failures=sum(bool(v["regions"].get(primary, {}).get("issue")) for v in rows))


def run(root, panel, jobs):
    rows = json.loads((root / f"fits_{panel}.json").read_bytes())
    if len(rows) != SIZE[panel]:
        raise ValueError("Wrong ordered panel length")
    bq = panel == "antwerp"
    primary = "atlas" if panel in ("antwerp", "baseline") else "individual"
    spatial = ("atlas",) if bq else ("atlas", "individual")
    steps = PAIRS if bq else {"pair": (0, 1)}
    schedule = {key: [(i+a, i+b) for i in range(0, len(rows), 4 if bq else 2)]
                for key, (a, b) in steps.items()}
    tasks = [(root / ("fitted_" + panel), pair, [rows[i]["digest"] for i in pair], spatial)
             for indices in schedule.values() for pair in indices]
    with ProcessPoolExecutor(jobs) as pool:
        result = iter(pool.map(match, tasks))
        matches = {label: [next(result) for _ in indices] for label, indices in schedule.items()}
    seal(root / f"matches_{panel}.json", matches)
    report = aggregate(rows, primary, spatial, schedule, matches)
    if bq:
        report["scanner_quality"] = scanner_quality([v["qc"] for v in rows])
    seal(root / f"results_{panel}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel", choices=SIZE)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    run(args.root, args.panel, args.jobs)
