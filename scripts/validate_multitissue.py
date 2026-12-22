"""Run the locked multitissue tests against verified study inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.anatomical_phantom import simulate_side
from pie.imaging.individual_nigra import require_grid
from pie.imaging.multitissue_evidence import empirical, simulated
from pie.imaging.multitissue_experiment import MultitissueComparison, TractVariation
from pie.imaging.nigral_joint import ARMS, measure_visit
from prepare_joint_repeats import PANELS, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from simulate_anatomical_repeats import BASELINE, INVENTORY
from validate_individual_nigra import cases, read
from validate_joint_repeats import LOCKS

PLANS = {"plan.md": "179e77c5edd7d43c85b9ed0322223481408352b7654f5bb8da1b81bbbc89ba35",
         "repeats.md": "6dda16e1fff72d2fd268cf4773fe129a6d259136de694d138beb65fb4b4baa32"}
CONTROLS = {"later": "49c876ca92d37b05ea62b7ee10a42437de83aa536ce174c22f79e68126e57e7c",
            "scanner": "977c74697c1de05420596b9e54c0737a4840ae30093d825dc07da8871e81dbb5",
            "original": BASELINE}


def verify_control(records, name):
    raw = (json.dumps(records, sort_keys=True, allow_nan=False)+"\n").encode()
    if sha256(raw).hexdigest() != CONTROLS[name]:
        raise ValueError("Frozen controls changed for "+name)
    print("Verified controls", name, CONTROLS[name], flush=True)


def old(record):
    return {k: record[k] for k in ARMS}


def visits(out, source):
    summaries = {}
    for name, n in PANELS.items():
        inputs = checked(source / (name+"_inputs.json"), LOCKS[name])
        validate_visits(inputs, name)
        results = []
        for i, row in enumerate(inputs):
            path = source / name / f"{i}.npz"
            if signature(path) != row["digest"]:
                raise ValueError("Modified visit")
            with np.load(path, allow_pickle=False) as sample:
                if (float(sample["echo"]) != row["echo"]
                        or not np.array_equal(sample["to_source"], row["mapping"])):
                    raise ValueError("Echo or mapping differs")
                results.append(measure_visit(sample, comparison=MultitissueComparison))
        verify_control([[old(s) for s in visit] for visit in results], name)
        seal(out / (name+"_records.json"), results)
        summaries[name] = empirical(results, n//2)
    seal(out / "reliability.json", summaries)


def anatomical(out, source, frozen):
    roster = cases(source, "val")
    locks = checked(frozen / "frozen.json", INVENTORY)["ruijin"]
    experiments = {name: [] for name in ("original", "challenge", "negative")}
    with ZipFile(roster[0][0]) as archive:
        for case, ((_, key), entry) in enumerate(zip(roster, locks, strict=True)):
            path = frozen / "frozen" / f"{case}.npz"
            if signature(path) != entry["digest"]:
                raise ValueError("Modified prediction")
            with np.load(path, allow_pickle=False) as frozen_case:
                predictions = dict(qsm=frozen_case["labels"], t1=frozen_case["t1"])
                affine = frozen_case["affine"]
            truth = read(archive, key, "QSM_mask")
            require_grid(truth)
            labels = np.asarray(truth.dataobj)
            if (not np.array_equal(truth.affine, affine) or not np.isfinite(labels).all()
                    or not np.array_equal(labels, labels.astype(np.uint8))):
                raise ValueError("Mismatched anatomical truth")
            labels = labels.astype(np.uint8)
            for visit in (0, 1):
                for side in (0, 1):
                    args = (case, visit, side, labels, affine, predictions)
                    original = simulate_side(*args, comparison=MultitissueComparison)
                    experiments["original"].append(original)
                    trials = simulate_side(*args, comparison=MultitissueComparison,
                                           variation=TractVariation(case, side))
                    for panel, row in trials.items():
                        experiments[panel].append(row)
            if (case+1) % 5 == 0:
                print("Processed", case+1, "anatomies", flush=True)
    controls = []
    for row in experiments["original"]:
        results = {k: dict(item, states=[old(x) for x in item["states"]])
                   for k, item in row["results"].items()}
        controls.append(dict(row, results=results))
    verify_control(controls, "original")
    for panel, rows in experiments.items():
        seal(out / (panel+"_records.json"), rows)
        seal(out / (panel+".json"), simulated(rows, panel))


def run(out, *, repeats=None, ruijin=None, frozen=None):
    if any(signature(out / name) != lock for name, lock in PLANS.items()):
        raise ValueError("Study registration changed")
    if (ruijin is None) != (frozen is None) or repeats is None and ruijin is None:
        raise ValueError("Supply repeats and/or both anatomical inputs")
    if repeats is not None:
        visits(out, repeats)
    if ruijin is not None:
        anatomical(out, ruijin, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    for key in ("repeats", "ruijin", "frozen"):
        parser.add_argument("--"+key, type=Path)
    run(**vars(parser.parse_args()))
