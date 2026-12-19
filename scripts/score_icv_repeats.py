"""Locked ON-Harmony endpoints. The only release output is an aggregate report."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pie.imaging.icv_reliability import volume_stability


PANELS = {"repeat": ["first", "last"], "travel": ["philips", "siemens", "ge"]}


def read_locked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Input does not match locked record")
    return json.loads(data)


def comparator(study):
    work = study / "work" / "ds004712"
    with (work / "sessions.csv").open() as f:
        sessions = list(csv.DictReader(f))
    with (work / "fastsurfer_idps.csv").open() as f:
        estimates = list(csv.DictReader(f))
    by_id = {r["IMAGEID"]: float(r["eTIV"]) for r in estimates}
    values = {r["member_prefix"]: by_id.get(r["image_id"], np.nan) for r in sessions}
    if len(values) != len(sessions) or len(by_id) != len(estimates):
        raise ValueError("Duplicate eTIV identifiers")
    return values


def measurements(root, lock, old):
    roster = read_locked(root / "roster.json", lock["roster"])
    if len(roster) != 74 or len({r["sha256"] for r in roster.values()}) != 74:
        raise ValueError("A planned image is missing or duplicated")
    rows = []
    for w in (0, 1):
        directory = root / f"worker{w}"
        values = read_locked(directory / "measurements.json", lock[f"worker{w}"])
        if set(values) != {k for k, v in roster.items() if v["worker"] == w}:
            raise ValueError("Changed worker roster")
        for key, result in values.items():
            meta = roster[key]
            if result["input"] != meta["sha256"]:
                raise ValueError("Measurement on an unexpected input")
            for role in meta["roles"]:
                rows.append(dict(person=meta["person"], phase=meta["phase"], worker=w, role=role,
                                 total=result.get("total_mm3", np.nan) if "failure" not in result else np.nan,
                                 failed=result.get("failure", ""), old=old.get(meta["source"], np.nan)))
    d = pd.DataFrame(rows)
    if (len(d) != 78 or d.duplicated(["person", "role"]).any() or
            (d.groupby("person")[["phase", "worker"]].nunique() != 1).any().any()):
        raise ValueError("Unmatched participant panel")
    return d


def decision(kind, a):
    if kind == "repeat":
        if a["n"] != 9:
            return "inconclusive"
        ok = (a["median_pct"] <= 1 and a["median_ci95"][1] <= 2 and
              abs(a["pairs"][0]["mean_pct"]) <= 1 and a["within3"] == 9)
    elif kind == "travel":
        if a["n"] != 20:
            return "inconclusive"
        ok = (a["median_pct"] <= 3 and a["median_ci95"][1] <= 5 and
              a["within5"] >= 18 and a["max_pct"] <= 10 and
              all(abs(p["mean_pct"]) <= 3 for p in a["pairs"]))
    else:
        raise ValueError("Unregistered panel")
    return "pass" if ok else "fail"


def panel(kind, data):
    roles = PANELS[kind]
    d = data.loc[data.role.isin(roles)]
    tab = d.pivot(index="person", columns="role", values="total")[roles]
    prev = d.pivot(index="person", columns="role", values="old")[roles]
    complete = (np.isfinite(tab) & (tab > 0)).all(axis=1)
    tab, prev = tab.loc[complete], prev.loc[complete]
    history = (np.isfinite(prev) & (prev > 0)).all().all()
    meta = d.drop_duplicates("person").set_index("person").loc[tab.index]
    report = dict(expected=9 if kind == "repeat" else 20, available=len(tab),
                  issues=dict(Counter(d.failed[d.failed != ""])), decision="inconclusive")
    if len(tab) < 2:
        return report
    report.update(volume_stability(tab, comparator=prev if history else None,
                                   strata=meta.phase if kind == "travel" else None))
    report["decision"] = decision(kind, report["estimate"])
    if kind == "travel":
        spread = 100 * (tab.max(axis=1) - tab.min(axis=1)) / tab.mean(axis=1)
        for category in ("phase", "worker"):
            report[category] = {
                str(k): dict(n=len(s), median_pct=float(s.median()), max_pct=float(s.max()))
                for k, s in spread.groupby(meta[category])
            }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("lock", type=Path)
    args = p.parse_args()
    data = measurements(args.root, json.loads(args.lock.read_text()), comparator(args.study))
    print(json.dumps({k: panel(k, data) for k in PANELS}, indent=2, allow_nan=False))
