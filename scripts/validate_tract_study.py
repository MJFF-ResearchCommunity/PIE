"""Run the fixed tract and acquisition comparisons on disjoint calibration and scoring partitions."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.separation_phantom import POSES
from pie.imaging.tract_challenge import challenge
from pie.imaging.tract_profiles import TractTemplate
from pie.imaging.weak_sources import choose_schedule, null_limits, ring
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from prepare_tract_study import verify
from train_neighbor_atlas import load_atlas
from validate_origin_phantom import registered_anatomies
from validate_tissue_separation import split


SCHEDULE = "ea2ccf31107fe7da94c945889569da9764f964f6d606b10df58774c95f99b04c"
GEOMETRY = "c8fad45013caa7f516f1e24f7437f6a11f6f2d85686b555b5fd3838c1a963f94"
CALIBRATION = "b0b6960f3f77e082098cbb9e3a42a3428d87ab769fd4afe7525cc90743bd22e8"
RECORDS = "b125266db8e25aee41e9c037f91152f078c03e633f4cdcd6cbb5e3473a45d0c8"


def load_template(out, key):
    verify(out)
    digests = checked(out/"geometry.json", GEOMETRY)["digests"]
    path = out/(key+".npz")
    if signature(path) != digests[key]:
        raise ValueError("Changed tract template")
    with np.load(path, allow_pickle=False) as data:
        return TractTemplate(**dict(data))


def locked_schedule(out):
    d = checked(out/"schedule.json", SCHEDULE)
    if d != choose_schedule():
        raise ValueError("Changed acquisition geometry")
    return d


def measure(out, prior, source, frozen, calibrating):
    d = locked_schedule(out)["selected"]
    designs = dict(original=POSES, selected=ring(d["count"], d["tilt"]))
    template, stress = [load_template(out, name) for name in ("template", "stress")]
    atlas = load_atlas(prior)
    ids = split(calibrating)
    rows, indexes = [], []
    for i, labels, affine, predictions in registered_anatomies(source, frozen, include=set(ids)):
        indexes.append(i)
        rows.append({k: challenge(i, poses, labels, affine, predictions["qsm"], atlas, template, stress)
                     for k, poses in designs.items()})
        if len(rows) % 10 == 0:
            print("Completed", len(rows), flush=True)
    if indexes != ids:
        raise ValueError("Unexpected study split")
    return dict(indices=ids, rows=rows)


def calibration(records, *, designs=("original", "selected")):
    if records["indices"] != split(True) or len(records["rows"]) != 40:
        raise ValueError("Use only the 40 calibration cases")
    limits = {}
    for name in designs:
        rows = [r[name]["tract"]["scenes"] for r in records["rows"] if "failure" not in r[name]]
        limits[name] = dict(complete=len(rows))
        if len(rows) == 40:
            for score in ("agreement", "norm"):
                limits[name][score] = null_limits(*[[r[k][score] for r in rows]
                                                     for k in ("silent", "anatomy", "scanner")]).tolist()
    return limits


def run(out, prior, source, frozen, stage):
    if stage == "calibrate":
        data = measure(out, prior, source, frozen, True)
        seal(out/"calibration_records.json", data)
        seal(out/"calibration.json", calibration(data))
    else:
        from pie.imaging.tract_evidence import evidence

        limits = checked(out/"calibration.json", CALIBRATION)
        if limits != calibration(checked(out/"calibration_records.json", RECORDS)):
            raise ValueError("Changed calibration")
        data = measure(out, prior, source, frozen, False)
        seal(out/"challenge_records.json", data)
        seal(out/"challenge.json", evidence(data["rows"], limits, locked_schedule(out)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "source", "frozen"):
        parser.add_argument(key, type=Path)
    parser.add_argument("stage", choices=("calibrate", "test"))
    run(**vars(parser.parse_args()))
