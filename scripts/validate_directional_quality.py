"""Check directional noise, regional artifacts and evidence on locked panels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.directional_evidence import measured_report, simulation_report
from pie.imaging.directional_observations import analyze_visit
from pie.imaging.directional_phantom import CASES, run_case
from pie.imaging.multitissue_experiment import METHODS as ORIGINAL
from prepare_joint_repeats import PANELS, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_joint_repeats import LOCKS
from diagnose_multitissue import RECORDS

PLANS = {"plan.md": "4f0ad047b647c44914b696853d5ee3abe53672e792fa02588e4bb1ffe4c8ce68",
         "repeats.md": "3314df25ddd9236dc2848eef51ce8e9b1e063688ab7c1fca1a366affd175e1ac"}
RIGID = "4d5d7e4bc2545e8a432823e4c4afd077cb962477fa860329e445c7937481e76a"
CONTROLS = "5e8c19b7b533be284393318f668d1e75e75b1d22e60547172007a6e98ef98d25"


def motion_record(name, j, locks, sources):
    later, transfer, previous = sources
    if name == "later":
        info = checked(later / "rigid" / str(j) / "record.json", locks[j])
        return info["mean_translation"]
    control = checked(transfer / "alignment" / str(j) / "control.json", locks[j])
    directory, number = (previous, j) if j < 22 else (transfer, j-22)
    info = checked(directory / "corrected" / str(number) / "movement.json", control["correction"])
    return info["motion_mm_mean"]


def check_original(rows, name):
    controls = [[{k: side["arms"][k] for k in ORIGINAL} for side in row["sides"]] for row in rows]
    digest = sha256((json.dumps(controls, sort_keys=True, allow_nan=False)+"\n").encode()).hexdigest()
    if digest != RECORDS[name]:
        raise ValueError("Earlier scan measurements did not reproduce")
    print("Verified controls", name, digest, flush=True)


def visits(out, source, later, transfer, previous):
    results = {}
    for panel, name in enumerate(("later", "scanner")):
        inputs = checked(source / (name+"_inputs.json"), LOCKS[name])
        validate_visits(inputs, name)
        motion = (checked(later / "later_rigid.json", RIGID) if panel == 0
                  else checked(transfer / "controls.json", CONTROLS))
        if len(motion) != len(inputs):
            raise ValueError("Incomplete motion panel")
        rows = []
        for i, row in enumerate(inputs):
            path = source / name / f"{i}.npz"
            if signature(path) != row["digest"]:
                raise ValueError("Visit digest changed")
            shift = motion_record(name, i, motion, (later, transfer, previous))
            with np.load(path, allow_pickle=False) as sample:
                if (float(sample["echo"]) != row["echo"]
                        or not np.array_equal(sample["to_source"], row["mapping"])):
                    raise ValueError("Echo time or anatomical transformation changed")
                rows.append(analyze_visit(sample, panel, i, shift))
        check_original(rows, name)
        seal(out / (name+"_records.json"), rows)
        results[name] = measured_report(rows, PANELS[name]//2)
    seal(out / "measured.json", results)


def run(out, *, inputs=None, simulation=False):
    if any(signature(out / name) != lock for name, lock in PLANS.items()):
        raise ValueError("Study registration differs")
    if inputs is None and not simulation:
        raise ValueError("Choose at least one study panel")
    if inputs is not None:
        visits(out, *inputs)
    if simulation:
        rows = []
        for case in CASES:
            rows.append(run_case(case))
            if len(rows) % 10 == 0:
                print("Simulated", len(rows), "scenes", flush=True)
        seal(out / "synthetic_records.json", rows)
        seal(out / "synthetic.json", simulation_report(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", nargs=4, type=Path, metavar=("VISITS", "LATER", "TRANSFER", "ORIGINAL"))
    parser.add_argument("--simulation", action="store_true")
    run(**vars(parser.parse_args()))
