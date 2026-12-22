"""Repeat weak-source detection under controlled angular nuisance removals."""
import argparse
from pathlib import Path

from collect_icv_repeats import seal
from pie.imaging.separation_phantom import POSES
from pie.imaging.tract_challenge import challenge
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from train_neighbor_atlas import load_atlas
from validate_origin_phantom import registered_anatomies
from validate_tract_study import RECORDS, calibration, load_template, split


PLAN = "833f00f8b41a855ccaa952d920240bf3bb15bb925f52e54831c6b57e4892adea"
TEST = "9cc7957d194f5962cd88925f07dadb1a88e44e02e6cf1fa3c441508444d624a0"
ARMS = ("original", "no_exterior", "no_noise", "neither")
LOCK = "744545d1c1babaafb16ca34e3048c21fda79c6b2540f49e986b46dd453fb1b3a"
RAW = "d528c1fd06db2c24409d21c456980cfb3d23dc537572318c5226a66b679de9af"


def measure(out, prior, source, frozen, train):
    if signature(out/"ablation.md") != PLAN:
        raise ValueError("Changed intervention plan")
    label = "calibration" if train else "challenge"
    old = checked(out/(label+"_records.json"), RECORDS if train else TEST)
    atlas = load_atlas(prior)
    models = [load_template(out, k) for k in ("template", "stress")]
    ids = split(train)
    if old["indices"] != ids:
        raise ValueError("Changed partition")
    rows = []
    for case, labels, affine, masks in registered_anatomies(source, frozen, include=set(ids)):
        if case != ids[len(rows)]:
            raise ValueError("Changed roster")
        row = {}
        for k in ARMS:
            result = challenge(case, POSES, labels, affine, masks["qsm"], atlas, *models, intervention=k)
            if k == "original" and result != old["rows"][len(rows)]["original"]:
                raise ValueError("Original results changed")
            row[k] = result
        rows.append(row)
        if len(rows) % 10 == 0:
            print("Compared", len(rows), flush=True)
    if len(rows) != len(ids):
        raise ValueError("Incomplete roster")
    return dict(indices=ids, rows=rows)


def run(out, prior, source, frozen, stage):
    if stage == "calibrate":
        records = measure(out, prior, source, frozen, True)
        seal(out/"control_calibration_records.json", records)
        seal(out/"control_calibration.json", calibration(records, designs=ARMS))
    else:
        from pie.imaging.tract_evidence import intervention_summary

        limits = checked(out/"control_calibration.json", LOCK)
        if limits != calibration(checked(out/"control_calibration_records.json", RAW), designs=ARMS):
            raise ValueError("Changed intervention calibration")
        records = measure(out, prior, source, frozen, False)
        seal(out/"control_records.json", records)
        seal(out/"control.json", intervention_summary(records["rows"], limits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "source", "frozen"):
        parser.add_argument(key, type=Path)
    parser.add_argument("stage", choices=("calibrate", "test"))
    run(**vars(parser.parse_args()))
