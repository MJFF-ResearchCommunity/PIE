"""Verify original scores and test displacement under a fixed exterior filter."""
import argparse
from pathlib import Path

from collect_icv_repeats import seal
from pie.imaging.origin_evidence import interval
from pie.imaging.origin_pairs import bilateral, paired_location
from pie.imaging.origin_phantom import CONDITIONS, STARTS
from prepare_joint_repeats import PANELS
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_nigral_origin import measure
from validate_origin_phantom import THRESHOLD, observations

PLAN = "8d8ca4c10ab55fcaed7aae68f3f96ff9e820c8708b66660aa283e56c959eddeb"
SIM = "52094efcf44778ebd22497e733854a9113ec27f4028acf91433c3cd8e013c600"
HUMAN = "2a0c30c2818abe42b4440c01d3fa48edf5f5ff32d43ca3a54b76e4cf92f2744e"


def compare(rows, primary):
    results = []
    for pair, previous in zip(rows, primary, strict=True):
        if [side.get("center", side) for side in pair] != previous:
            raise ValueError("Center score changed")
        results.append(None if any("failure" in side for side in pair) else paired_location(pair))
    return results


def simulation(rows, primary):
    report = {}
    for k in STARTS:
        table = {}
        for name in CONDITIONS:
            obs = compare([r[k][name] for r in rows], [r[k][name] for r in primary])
            keep = [x["two"] for x in obs if x is not None]
            n = sum(x["center"] >= THRESHOLD and x["advantage"] > 0 for x in keep)
            table[name] = dict(complete=len(keep), detected=n,
                               advantage=interval([x["advantage"] for x in keep]))
        table["passed"] = all(t["complete"] >= 90 and (
            t["detected"] >= 80 if name in ("target", "both") else t["detected"] <= 5
        ) for name, t in table.items())
        report[k] = table
    return report


def human(rows, primary):
    report = {}
    for name, count in PANELS.items():
        pairs = [x["high"] for x in primary[name]]
        original = [bilateral(pair) for pair in pairs]
        current = compare(rows[name], [[side["scores"]["center"] for side in p] for p in pairs])
        valid = [x for x in current if x is not None]
        metrics = {k: interval([x[k]["advantage"] for x in valid]) for k in ("raw", "one", "two")}
        metrics["directions"] = {k: interval([x["two"][k] for x in valid])
                                 for k in ("lateral", "medial", "anterior", "posterior", "inferior", "superior")}
        metrics["difference"] = interval([x["two"]["advantage"]-y["advantage"]
                                          for x, y in zip(current, original, strict=True)
                                          if x is not None and y["advantage"] is not None])
        metrics["passed"] = len(valid) >= .9*(count//2) and metrics["two"]["lower"] > 0
        report[name] = metrics
    return report


def run(out, source, frozen, visits):
    if signature(out/"filter.md") != PLAN:
        raise ValueError("Secondary plan changed")
    baseline = checked(out/"origin_human_records.json", HUMAN)
    known = checked(out/"origin_simulation_records.json", SIM)
    people = {k: measure(visits, k, controls=True) for k in PANELS}
    test = human(people, baseline)
    print("Verified human center scores", flush=True)
    cases = observations(out, source, frozen, controls=True)
    recovery = simulation(cases, known)
    seal(out/"filter_records.json", dict(people=people, cases=cases))
    seal(out/"filter.json", dict(human=test, simulation=recovery))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "frozen", "visits"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
