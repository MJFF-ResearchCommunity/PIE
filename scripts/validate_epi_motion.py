"""Prespecified technical contrasts. Keep failed pairs and average repeats by person."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nigral_agreement import _median
from pie.imaging.water_pairs import SEED, compare_measurements


def summarize(rows, common=None):
    arms = ("raw", "field", "composed")
    n = len(rows)
    if (not n or n % 2 or any(a["scanner"] != b["scanner"] or a["index"] % 2
                              or b["index"] != a["index"]+1 for a, b in zip(rows[::2], rows[1::2]))
            or len({a["index"] for a in rows}) != n):
        raise ValueError("Expected unique paired runs in acquisition order")

    def paired(values):
        return np.asarray(values, float).reshape(-1, 2)

    def person(values):
        return _median(paired(values).mean(1), SEED)

    def variability(x):
        results = {k: person(v*100) for k, v in x.items()}
        delta = x["composed"] - x["field"]
        results["change_pp"] = person(delta*100)
        results["improved_visits"] = int((delta < 0).sum())
        results["visits"] = {k: int(np.isfinite(v).sum()) for k, v in x.items()}
        change = results["change_pp"]
        results["target"] = bool(change["complete"] == n//2 and change["ci"] and change["ci"][1] < 0)
        return results

    before, after = [np.array([v["heldout"][k] for v in rows]) for k in ("raw", "corrected")]
    field_change = person(after-before)
    checks = [r.get("reference") for r in rows]
    validated = all(c is not None and c >= .99 for c in checks)
    distortion = dict(before=person(before), after=person(after), change=field_change,
                      pilot=sum(r["pilot"] for r in rows), improved=int((after > before).sum()),
                      check_count=sum(c is not None for c in checks), minimum=min(checks) if validated else None,
                      target=bool(validated and (after > before).mean() >= .8
                                  and field_change["ci"] and field_change["ci"][0] > 0))
    cv = variability({k: paired([v[k]["cv"] for v in rows]) for k in arms})
    estimates = {k: paired([r[k]["mean"] for r in rows]) for k in arms}
    errors = {k: compare_measurements(v, estimates["raw"]) for k, v in estimates.items()}
    errors["composed"]["vs_field"] = compare_measurements(
        estimates["composed"], estimates["field"])["change_pp"]
    motion = {k: person([r.get("motion", {}).get(k) for r in rows])
              for k in ("displacement_mm", "maximum_mm", "rotation_deg")}
    result = dict(people=n//2, distortion=distortion, motion=motion, primary=cv, errors=errors)
    if common is not None:
        if len(common) != n:
            raise ValueError("Common coverage incomplete")
        result["common"] = variability({k: paired([v["cv"][k] for v in common]) for k in arms})
        result["common"]["minimum_coverage"] = min(v["coverage"] for v in common)
    return result


def run(root, extra):
    rows = json.loads((root / "motion_records.json").read_bytes())
    fields = json.loads((root / "fields.json").read_bytes())
    if (len(rows) != 20 or sum(r["scanner"] == "Prisma" for r in rows) != 8
            or [r["index"] for r in rows] != [r["index"] for r in fields]):
        raise ValueError("Unexpected paired inventory")
    common = json.loads((root / "common_records.json").read_bytes()) if extra else None
    result = {}
    for scanner in ("all", "Prisma", "Skyra"):
        indices = [j for j, r in enumerate(rows) if scanner in ("all", r["scanner"])]
        result[scanner] = summarize([rows[j] for j in indices],
                                    [common[j] for j in indices] if extra else None)
    seal(root / ("common.json" if extra else "motion.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--common", action="store_true")
    args = parser.parse_args()
    run(args.root, args.common)
