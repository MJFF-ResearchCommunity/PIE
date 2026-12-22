"""Calibrate and compare nominal points and amplitude ranges on fresh simulations."""
import argparse
from pathlib import Path

from collect_icv_repeats import seal
from pie.imaging.amplitude_range import AmplitudeRange, CLASSES
from pie.imaging.separation_phantom import variable_observation
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from train_neighbor_atlas import load_atlas
from validate_origin_phantom import registered_anatomies
from validate_tissue_separation import REVISED, SUPPORT, split


MODEL = "19055c65b76b8f071a46a1c6842160ad40247630e14df816da55a1e2c2329f8c"
RECORDS = "0abd1d54c412fabe9c3c16fb1b5be5c2ff51c10b41d52c87ee66cc1a2e0a13de"
PLAN = "95eda62d583241c37b0d57f9ed0a8ca965b9e576360badb66f12191a7918cb5b"


def records(source, frozen, atlas, calibrate):
    indexes = split(calibrate)
    cases, rows = [], []
    for case, labels, affine, predictions in registered_anatomies(source, frozen, include=set(indexes)):
        cases.append(case)
        rows.append(variable_observation(case, labels, affine, predictions, atlas))
        if len(rows) % 10 == 0:
            print("Scored", len(rows), flush=True)
    if cases != indexes:
        raise ValueError("Changed variable-strength split")
    return dict(indices=cases, rows=rows)


def calibration(data):
    if data["indices"] != split(True) or len(data["rows"]) != 40:
        raise ValueError("Use the calibration subset only")
    used = [r["scenes"] for r in data["rows"] if "failure" not in r]
    radii = None
    if len(used) == 40:
        radii = AmplitudeRange().calibrate({k: [r[k]["pair"] for r in used] for k in CLASSES})
    return dict(complete=len(used), radii=radii)


def run(out, source, frozen, stage):
    if signature(out/"variable.md") != PLAN or signature(out/"support.md") != SUPPORT:
        raise ValueError("Changed follow-up plan")
    atlas = load_atlas(out)
    nominal = checked(out/"support_calibration.json", REVISED)
    if stage == "calibrate":
        data = records(source, frozen, atlas, True)
        seal(out/"range_calibration_records.json", data)
        seal(out/"range_calibration.json", calibration(data))
    else:
        from pie.imaging.range_evidence import summarize_ranges

        model = checked(out/"range_calibration.json", MODEL)
        if model != calibration(checked(out/"range_calibration_records.json", RECORDS)):
            raise ValueError("Changed range calibration")
        data = records(source, frozen, atlas, False)
        seal(out/"variable_records.json", data)
        seal(out/"variable.json", summarize_ranges(data["rows"], nominal["radii"], model["radii"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "frozen"):
        parser.add_argument(key, type=Path)
    parser.add_argument("stage", choices=("calibrate", "test"))
    run(**vars(parser.parse_args()))
