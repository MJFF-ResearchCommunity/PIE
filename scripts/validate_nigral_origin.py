"""Test spatial transfer and posterior specificity on the two locked panels."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.origin_evidence import panel_summary
from pie.imaging.origin_pairs import ARMS, OriginScan, compare_sides
from prepare_joint_repeats import PANELS, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_joint_repeats import LOCKS
from validate_origin_phantom import PLAN, THRESHOLD, summarize


def measure(visits, panel, *, controls=False):
    rows = checked(visits/(panel+"_inputs.json"), LOCKS[panel])
    validate_visits(rows, panel)
    records = []
    previous = None
    for i, row in enumerate(rows):
        path = visits/panel/f"{i}.npz"
        if signature(path) != row["digest"]:
            raise ValueError("Visit measurements changed")
        with np.load(path, allow_pickle=False) as sample:
            if not np.array_equal(sample["to_source"], row["mapping"]):
                raise ValueError("Registration mismatch")
            counts = np.unique(sample["b"][sample["b"] > 50], return_counts=True)
            nominal = ([500, 1500], [15, 60]) if panel == "later" else ([1000, 2000], [50, 50])
            if any(not np.array_equal(c, n) for c, n in zip(counts, nominal, strict=True)):
                raise ValueError("Shell mismatch")
            current = [OriginScan.from_sample(sample, side, seed=[20261223, PANELS[panel], i, side])
                       for side in (0, 1)]
        if i % 2:
            pairs = list(zip(previous, current, strict=True))
            if controls:
                from pie.imaging.origin_pairs import fixed_filter

                records.append([fixed_filter(a.shells["high"].full, a.fields, b.shells["high"].full, b.fields)
                                for a, b in pairs])
            else:
                records.append({arm: [compare_sides(a, b, arm) for a, b in pairs] for arm in ARMS})
        previous = current
    return records


def run(out, visits):
    if signature(out/"plan.md") != PLAN:
        raise ValueError("Analysis plan changed")
    simulated = summarize(json.loads((out/"origin_simulation_records.json").read_bytes()))
    if simulated != json.loads((out/"origin_simulation.json").read_bytes()):
        raise ValueError("Inconsistent phantom record")
    records, report = {}, {}
    for panel, n in PANELS.items():
        records[panel] = measure(visits, panel)
        report[panel] = panel_summary(records[panel], n//2, THRESHOLD)
        print("Completed", panel, n, flush=True)
    gradients = {report[k]["gradient"] for k in PANELS}
    report["gradient"] = gradients.pop() if len(gradients) == 1 else "unresolved"
    report["posterior_pass"] = simulated["t1"]["passed"] and all(report[k]["posterior_pass"] for k in PANELS)
    seal(out/"origin_human_records.json", records)
    seal(out/"origin_human.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("visits", type=Path)
    run(**vars(parser.parse_args()))
