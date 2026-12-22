"""Run the registered anatomical source controls before the paired human study."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import require_grid
from pie.imaging.origin_phantom import CONDITIONS, STARTS, challenge
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from simulate_anatomical_repeats import INVENTORY
from validate_individual_nigra import cases, read


PLAN = "e24d88251a9f1f79c03191771d9024dc2b91950ab184037dddfa5de680d28e15"
THRESHOLD = .0016


def summarize(rows):
    if len(rows) != 100:
        raise ValueError("Need all 100 anatomical cases")
    report = {}
    for key in STARTS:
        summary = {}
        for cond in CONDITIONS:
            pairs = [r[key][cond] for r in rows]
            if any(len(x) != 2 for x in pairs):
                raise ValueError("Both sides required")
            ok = [x for x in pairs if all("failure" not in y for y in x)]
            table = dict(complete=len(ok))
            for k in ("raw", "one", "two"):
                v = np.array([np.mean([side[k] for side in x]) for x in ok])
                table[k] = dict(detected=int(np.sum(v >= THRESHOLD)),
                                median=float(np.median(v)) if len(v) else None)
            summary[cond] = table
        summary["passed"] = all(t["complete"] >= 90 and (
            t["two"]["detected"] >= 80 if k in ("both", "target") else t["two"]["detected"] <= 5
        ) for k, t in summary.items())
        report[key] = summary
    return report


def registered_anatomies(source, frozen, *, include=None):
    """Yield each verified manual anatomy with its frozen predictions."""
    roster = cases(source, "val")
    locks = checked(frozen/"frozen.json", INVENTORY)["ruijin"]
    with ZipFile(roster[0][0]) as archive:
        for i, ((_, key), record) in enumerate(zip(roster, locks, strict=True)):
            if include is not None and i not in include:
                continue
            path = frozen/"frozen"/f"{i}.npz"
            if signature(path) != record["digest"]:
                raise ValueError("Changed anatomical predictions")
            with np.load(path, allow_pickle=False) as full:
                predictions = dict(qsm=full["labels"], t1=full["t1"])
                affine = full["affine"]
            truth = read(archive, key, "QSM_mask")
            require_grid(truth)
            labels = np.asarray(truth.dataobj)
            if (not np.array_equal(affine, truth.affine) or not np.isfinite(labels).all()
                    or not np.array_equal(labels, labels.astype(np.uint8))):
                raise ValueError("Unexpected anatomical labels or affine")
            yield i, labels.astype(np.uint8), affine, predictions


def observations(out, source, frozen, *, controls=False):
    if signature(out/"plan.md") != PLAN:
        raise ValueError("Changed plan")
    rows = []
    for i, labels, affine, predictions in registered_anatomies(source, frozen):
        rows.append(challenge(i, labels, affine, predictions, controls=controls))
        if (i+1) % 10 == 0:
            print("Completed", i+1, flush=True)
    return rows


def run(out, source, frozen):
    rows = observations(out, source, frozen)
    seal(out/"origin_simulation_records.json", rows)
    seal(out/"origin_simulation.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "frozen"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
