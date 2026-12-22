"""Diagnose frozen sampling failures without changing any anatomical decisions."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nigral_manual import manual_header_views
from pie.imaging.qsm_evidence import reference_diagnostics
from prepare_nigral_shift import original, verified
from validate_ahead_nigra import source as ahead_source
from validate_ahead_rank import VIEWS
from validate_individual_nigra import digest
from validate_musus import reference
from validate_qsm_segmentation import FROZEN


def failure_counts(native, sampling):
    """Count people, retaining those with unilateral or missing data."""
    if len(native) != 100 or len(sampling) != 100:
        raise ValueError("All scheduled cases required")
    failures = []
    for person in native:
        pair = list(person["qsm"].values())
        if len(pair) != 2:
            raise ValueError("Missing side record")
        failures.append([any(s["dice"] < .60 for s in pair),
                         any(s["mm"] is None or s["mm"] > 2.5 for s in pair),
                         any(s["containment"] < .75 for s in pair)])
    fail = np.asarray(failures)
    passed = ~fail.any(1)
    report = dict(native=dict(zip(("dice", "center", "containment"), fail.sum(0).tolist(), strict=True)))
    for mm in ("20", "25"):
        def success(method):
            return np.array([p[mm][method] for p in sampling], float).min(axis=2) >= .75

        positions = success("qsm")
        good = positions.all(1)
        mask = success("mask_only").all(1)
        possible = success("ceiling").all(1)
        report[mm] = dict(centered_only_failed=int((~positions[:, 0] & positions[:, 1]).sum()),
                          offset_only_failed=int((positions[:, 0] & ~positions[:, 1]).sum()),
                          both_failed=int((~positions.any(1)).sum()),
                          selectable_failures=int((possible & ~good).sum()),
                          native_and_grid=int((passed & good).sum()), native_only=int((passed & ~good).sum()),
                          grid_only=int((~passed & good).sum()), neither=int((~passed & ~good).sum()),
                          ranking_gain=int((~mask & good).sum()), ranking_loss=int((mask & ~good).sum()))
    return report


def describe(data, truth, grid, prev):
    rows = {}
    for name, label in (("t1", "t1"), ("qsm", "labels")):
        rows[name] = reference_diagnostics(data[label], data["affine"], data["transform"], truth, grid)
        if [r["dice"] for r in rows[name]] != prev["dice"][name]:
            raise ValueError("Different native Dice")
    return rows


def summarize(examples):
    result = {}
    for key in ("t1", "qsm"):
        rows = [side for example in examples for side in example[key]]
        result[key] = {k: [float(f([r[k] for r in rows])) for f in (min, np.median, max)]
                       for k in rows[0]}
    return result


def run(out, prior, previous):
    plan = out / "release/registration/diagnostics.md"
    if digest(plan) != "6e13f49d90abad800ea36344af5200fc3e04600b112a08ad95888a8f6899d6f7":
        raise ValueError("Plan changed")
    for line in plan.read_text().splitlines()[-9:]:
        value, name = line.split()
        if digest(out / name) != value:
            raise ValueError("Baseline results changed")

    def records(name):
        return json.loads((out / (name+"_records.json")).read_bytes())

    result = failure_counts(records("native"), records("sampling"))
    frozen = verified(out, "frozen", FROZEN)
    folder = prior / "ahead"
    examples = []
    for i, (lock, old) in enumerate(zip(frozen["ahead"], records("ahead"), strict=True), 1):
        data = original(out / "frozen" / f"ahead{i}.npz", lock["digest"])
        with (ahead_source(folder, i) as (t1,), ahead_source(folder, i, qsm=True) as (qsm,),
              ahead_source(folder, i, labels=True) as (left, right)):
            truth, views = manual_header_views(t1, qsm, left, right)
        examples.extend(describe(data, truth, views[v]["affine"], item)
                        for v, item in zip(VIEWS, old, strict=True))
        del truth
    if len(examples) != 9:
        raise ValueError("Expected all three views of three people")
    result["ahead"] = summarize(examples)
    selection = verified(previous, "musus_selection",
                         "6da05b65b331b80ac7af455e68a03fd492cf8dad7ec577dd0a65e241a936b4d7")
    atlas = original(previous / "musus.npz", selection["digest"])
    truth, grid, _ = reference(previous, atlas)
    data = original(out / "frozen/musus.npz", frozen["musus"]["digest"])
    result["musus"] = summarize([describe(data, truth, grid, records("musus")[0][0])])
    seal(out / "diagnostics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "prior", "previous"):
        p.add_argument(name, type=Path)
    p.add_argument("--academic-research", action="store_true")
    args = p.parse_args()
    if not args.academic_research:
        p.error("MuSus-100 requires noncommercial research use")
    run(args.out, args.prior, args.previous)
