"""Reproduce the registered joint estimator and uncertainty simulation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from collect_icv_repeats import seal
from pie.imaging.joint_experiment import trial
from pie.imaging.joint_evidence import PANELS, analyze, calibrate

PLAN = "2627c70e17446f55ce2412903948ef9e5654d18ab91bcb92503bda30b0dc6804"


CORRECTION = "8b2307bf1744b9c11e6509f799f3b1259b3620cebc6ba433559b55196e125236"


def run(out, phase, *, panel="primary", calibration_digest=None):
    if sha256((out/"release/registration/plan.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Wrong study protocol")
    if sha256((out/"release/registration/correction.md").read_bytes()).hexdigest() != CORRECTION:
        raise ValueError("Wrong translation protocol")
    out = out/panel
    out.mkdir(exist_ok=True)
    joint, multiplier = None, None
    if phase == "robust":
        lock = (out/"calibration.json").read_bytes()
        if sha256(lock).hexdigest() != calibration_digest:
            raise ValueError("Specify the frozen calibration digest")
        frozen = json.loads(lock)
        source = (out/"calibration_records.json").read_bytes()
        if frozen["panel"] != panel or sha256(source).hexdigest() != frozen["records_sha256"]:
            raise ValueError("Calibration records changed")
        multiplier = frozen["multiplier"]
        joint = json.loads((out/"joint_records.json").read_bytes())
    rows = []
    cases = PANELS[panel][0 if phase == "calibration" else 1]
    family = {"calibration": "robust", "combined": "rotation"}.get(phase, phase)
    for i, case in enumerate(cases):
        for level in ((1,) if phase == "calibration" else (1, 2)):
            for position in (0, 1):
                rows.append(trial(case, level, position, family))
        if (i+1) % 8 == 0:
            print(phase, i+1, flush=True)
    seal(out/(phase+"_records.json"), rows)
    if phase == "calibration":
        source = (out/"calibration_records.json").read_bytes()
        report = dict(calibrate(rows, panel), panel=panel, records_sha256=sha256(source).hexdigest())
    else:
        report = analyze(rows, phase, joint=joint, multiplier=multiplier, series=panel)
    seal(out/(phase+".json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("joint", "calibration", "robust", "combined"))
    parser.add_argument("--panel", choices=tuple(PANELS), default="primary")
    parser.add_argument("--calibration-digest")
    run(**vars(parser.parse_args()))
