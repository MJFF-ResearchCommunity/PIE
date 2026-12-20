"""Score sealed diffusion repeat measurements by person, protocol and scanner."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .collect_icv_repeats import seal
else:
    from collect_icv_repeats import seal
from pie.imaging.repeat_agreement import paired_errors


def summarize(data, runs):
    records = [p[r] for p in data for r in runs]
    total = sum(sum(x.get("total", [])) for x in records)
    valid = sum(sum(x.get("valid", [])) for x in records)
    stats = dict(scans=len(records), issues=dict(Counter(x["issue"] or "usable" for x in records)),
                 fitted=total, physical=valid, high=sum(x.get("high", 0) for x in records))
    for field in ("dice", "drift_r", "baseline_nrms"):
        available = [x[field] for x in records if x[field] is not None]
        stats[field] = np.percentile(available, [0, 50, 100]).tolist() if available else None
    return stats


def score(path, digest, study, *, replay=None, constrained=False):
    if constrained and replay is not None:
        raise ValueError("Separate constrained and signal pooling comparisons")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Measurement lock mismatch")
    obj = json.loads(raw)
    rows = [obj[k] for k in sorted(obj)]
    valladolid = study == "valladolid"
    runs = ({"higher": ["ses-02", "ses-04"], "lower": ["ses-01", "ses-03"]} if valladolid
            else {s: [s + "1", s + "2"] for s in ["Prisma", "Skyra"]})
    if (len(rows) != (11 if valladolid else 38)
            or any(set(r) != set(sum(runs.values(), [])) for r in rows)):
        raise ValueError("Incomplete roster")
    result = dict(lock=digest)
    if replay is not None:
        source_path, source_digest = replay
        original = source_path.read_bytes()
        if sha256(original).hexdigest() != source_digest:
            raise ValueError("Original acquisition lock mismatch")
        prior = json.loads(original)
        result["prior"] = source_digest
        result["exact_replays"] = sum(
            all(row.get(k) == v for k, v in prior[person][run].items())
            for person, panel in obj.items() for run, row in panel.items())
    for key, pair in runs.items():
        result[key] = summarize(rows, pair)
        if constrained:
            result[key]["boundary"] = sum(r[k].get("boundary", 0) for r in rows for k in pair)
            result[key]["interior_usable"] = sum(r[k].get("interior", {}).get("mean") is not None
                                                 for r in rows for k in pair)
        if replay is not None or constrained:
            result[key]["reasons"] = dict(sum((Counter(r[k].get("counts", {}))
                                               for r in rows for k in pair), Counter()))
    comparisons = {name: [[pair[0]], [pair[1]]] for name, pair in runs.items()}
    if not valladolid:
        comparisons["scanner"] = [runs["Prisma"], runs["Skyra"]]
        result["scanner"] = {}
    for name, (first, second) in comparisons.items():
        def vector(keys, statistic, interior=False):
            def estimate(row):
                return (row.get("interior", {}) if interior else row).get(statistic)

            return np.array([[estimate(r[k]) for k in keys] for r in rows], float).mean(axis=1)

        if replay is not None:
            for key in ("signal_mean", "signal_median"):
                x, y = vector(first, key), vector(second, key)
                stats = paired_errors(x, y)
                if "original" in stats:
                    stats["estimate"] = stats.pop("original")
                if name != "scanner":
                    stats["target_met"] = (stats["complete"] and stats["estimate"]["absolute"]["median"] <= .03
                                           and stats["estimate"]["absolute"]["ci95"][1] <= .05)
                result[name][key] = stats
            continue
        for field in (("agreement", "interior") if constrained else ("agreement",)):
            strict = field == "interior"
            stats = paired_errors(vector(first, "mean", strict), vector(second, "mean", strict),
                                  variant_first=vector(first, "median", strict),
                                  variant_second=vector(second, "median", strict))
            if name != "scanner":
                stats["target_met"] = (stats["complete"] and stats["original"]["absolute"]["median"] <= .03
                                       and stats["original"]["absolute"]["ci95"][1] <= .05)
            result[name][field] = stats
        if constrained and name != "scanner":
            result[name]["both_passed"] = all(result[name][k]["target_met"] for k in ("agreement", "interior"))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("study", choices=["valladolid", "antwerp"])
    cli.add_argument("digest")
    cli.add_argument("--original-lock", help="For a pooled replay, the prior study's measurement digest")
    cli.add_argument("--constrained", action="store_true")
    args = cli.parse_args()
    stem = args.study
    replay = None
    if args.original_lock:
        replay = args.root / (stem + "-measurements.json"), args.original_lock
        stem += "-pooled"
    if args.constrained:
        stem += "-constrained"
    metrics = score(args.root / (stem + "-measurements.json"), args.digest, args.study, replay=replay,
                    constrained=args.constrained)
    seal(args.root / (stem + "-results.json"), metrics)
