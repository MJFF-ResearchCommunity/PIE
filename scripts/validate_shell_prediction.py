"""Evaluate the predeclared second-shell check on local diffusion neighborhoods."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.directional_phantom import SHELL_CASES, SHELL_CONDITIONS, acquisitions
from pie.imaging.multitissue_experiment import MultitissueComparison
from pie.imaging.posterior_map import posterior_map
from pie.imaging.shell_prediction import shell_predictions, summarize_predictions
from prepare_joint_repeats import PANELS, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_joint_repeats import LOCKS

PLAN = "47e68e58a080ef9ae2910f64cf818bcf551509752ee8727ccc96ba45353854ba"
RECORDS = dict(later="0fa95289c8ce021fb29f4b3a9856eebfffd33b47f727a420a364e8541d5ebe02",
               scanner="66fab40da6b5fa049cc94a5b1e518a0227e31f084842565d036474ceb82b72f4")


def simulated(out):
    rows = []
    for case in SHELL_CASES:
        conditions = {}
        for name, model, data, planes, *_ in acquisitions(case, shell_challenge=True):
            conditions[name] = shell_predictions(model, data, planes, (case,))
        if set(conditions) != set(SHELL_CONDITIONS):
            raise ValueError("Incomplete simulation conditions")
        rows.append(dict(case=case, conditions=conditions))
    if len(rows) != 100:
        raise ValueError("Incomplete case roster")
    summary = {c: summarize_predictions([s["conditions"][c] for s in rows], 2)
               for c in SHELL_CONDITIONS}
    checks = {c: summary[c]["accepted"] <= 10 for c in ("uniform", "variable", "dropout", "plane", "focal")}
    focal = summary["focal"]
    checks.update(halved=0 < focal["evidence"] and 2*focal["accepted"] <= focal["evidence"],
                  tract=summary["tract"]["accepted"] >= 180,
                  combined=summary["combined"]["accepted"] >= 150)
    seal(out / "challenge_records.json", rows)
    seal(out / "challenge.json", dict(conditions=summary, checks=checks, passed=all(checks.values())))


def observed(out, inputs):
    panels, summary = {}, {}
    for panel, name in enumerate(("later", "scanner")):
        index = checked(inputs / (name+"_inputs.json"), LOCKS[name])
        validate_visits(index, name)
        originals = checked(out / (name+"_records.json"), RECORDS[name])
        if len(originals) != PANELS[name]:
            raise ValueError("Incomplete original panel")
        visits = []
        for i, (item, previous) in enumerate(zip(index, originals, strict=True)):
            path = inputs / name / f"{i}.npz"
            if signature(path) != item["digest"]:
                raise ValueError("Input changed")
            halves = []
            with np.load(path, allow_pickle=False) as sample:
                for side in (0, 1):
                    region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
                    idx = region.voxels(sample["grid"], sample["shape"])
                    if not np.array_equal(idx, sample[f"indices{side}"]):
                        raise ValueError("Coordinates changed")
                    model = MultitissueComparison(region, idx, sample["grid"], sample["b"],
                                                  sample["v"], float(sample["echo"]))
                    halves.extend(shell_predictions(model, sample[f"signal{side}"], idx[:, 2],
                                                      (panel, i, side),
                                                      prior_evidence=previous["sides"][side]["evidence"]))
            visits.append(halves)
        panels[name] = visits
        pairs = [a+b for a, b in zip(visits[::2], visits[1::2], strict=True)]
        summary[name] = dict(all=summarize_predictions(pairs, 8),
                             first=summarize_predictions(visits[::2], 4),
                             second=summarize_predictions(visits[1::2], 4))
    seal(out / "shells_records.json", panels)
    seal(out / "shells.json", summary)


def run(out, *, inputs=None, simulation=False):
    if signature(out / "shells.md") != PLAN:
        raise ValueError("Second-shell registration differs")
    if inputs is None and not simulation:
        raise ValueError("Choose at least one panel")
    if inputs is not None:
        observed(out, inputs)
    if simulation:
        simulated(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--simulation", action="store_true")
    run(**vars(parser.parse_args()))
