"""Score locked anatomical simulations and isolated human diffusion visits."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.anatomical_evidence import repeat_summary, simulation_summary
from pie.imaging.nigral_joint import adjustment_diagnostics, measure_visit
from prepare_joint_repeats import PANELS, PLAN, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from simulate_anatomical_repeats import MECHANISM, PLAN as ANATOMY

LOCKS = {"later": "bad51ce1f940e75b1ae90d818be42447004b3754538696c0941ae6d1a11ed0ba",
         "scanner": "fb2b7620753fd4fb7ffc485e0779857d37c7925fd41cb59544d9e0129c1eed4e"}


def repeats(out, source, audit=False):
    if audit and signature(out / "mechanism.md") != MECHANISM:
        raise ValueError("Diagnostic plan differs")
    diagnostics = {}
    if signature(out / "repeats.md") != PLAN:
        raise ValueError("Repeat plan changed")
    summary = {}
    for panel, count in PANELS.items():
        rows = checked(source / (panel+"_inputs.json"), LOCKS[panel])
        validate_visits(rows, panel)
        results = []
        echoes, details = [], []
        for i, row in enumerate(rows):
            path = source / panel / f"{i}.npz"
            if signature(path) != row["digest"]:
                raise ValueError("Visit inputs differ")
            with np.load(path, allow_pickle=False) as sample:
                visit = measure_visit(sample)
                echoes.append(float(sample["echo"]))
                results.append(visit)
        seal(out / (panel+"_records.json"), results)
        if audit:
            for i, expected in enumerate(results):
                with np.load(source / panel / f"{i}.npz", allow_pickle=False) as sample:
                    details.extend(adjustment_diagnostics(sample, expected))
            counts = {key: sum(r[key] for r in details)
                      for key in ("translation", "dilation", "either", "valid", "zero", "one")}
            distances = [r["separation"] for r in details]
            diagnostics[panel] = dict(**counts, sides=len(details), folds=2*len(details),
                                      median_disagreement=float(np.median(distances)) if details else None)
        summary[panel] = repeat_summary(results, count//2)
        summary[panel]["echo_ms"] = [[min(echoes[j::2]), max(echoes[j::2])] for j in (0, 1)]
    seal(out / "reliability.json", summary)
    if audit:
        seal(out / "adjustments.json", diagnostics)


def simulation(out):
    if signature(out / "plan.md") != ANATOMY:
        raise ValueError("Simulation plan changed")
    rows = json.loads((out / "anatomy_records.json").read_bytes())
    seal(out / "anatomy.json", simulation_summary(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--visits", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.visits is None:
        simulation(args.out)
    else:
        repeats(args.out, args.visits, args.audit)
