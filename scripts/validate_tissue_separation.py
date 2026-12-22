"""Run the locked calibration split and the separate anatomical test split."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.mixed_frames import calibrate_sources
from pie.imaging.separation_phantom import NOMINAL, observation
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from train_neighbor_atlas import load_atlas
from validate_origin_phantom import registered_anatomies


CALIBRATION = "72a5258ac024a86bbb8e115cd219962667d3bc604b8f15f8ddcb6e9a1bd21878"
CALIBRATION_ROWS = "a67244e043aa09da033008e5b49fb2f63d7b54bf56df0212254e9e482479575e"


SUPPORT = "dc970d0b88d6ad4d9854509a9c05b6dff86db10e5d1afb29b99a1331fd372d7d"


REVISED = "1d180aa9ce194d02f6790e4f80901dfaaf2e95058484f6c407afdcf0dd3169cf"
REVISED_ROWS = "ce533f63b77450063b47583398d8bf25734347197433be9185005e5856a82ab9"


def split(calibrate):
    order = np.random.default_rng(20261229).permutation(100)
    return sorted(int(i) for i in (order[:40] if calibrate else order[40:]))


def observe(out, source, frozen, calibrate, *, allow_empty=False):
    atlas = load_atlas(out)
    indexes = split(calibrate)
    cases, rows = [], []
    for index, labels, affine, predictions in registered_anatomies(source, frozen, include=set(indexes)):
        cases.append(index)
        rows.append(observation(index, labels, affine, predictions, atlas, allow_empty=allow_empty))
        if len(rows) % 10 == 0:
            print("Completed", len(rows), flush=True)
    if cases != indexes:
        raise ValueError("Changed analysis split")
    return dict(indices=cases, rows=rows)


def calibrate_model(records):
    if records["indices"] != split(True) or len(records["rows"]) != 40:
        raise ValueError("Use only the reserved calibration partition")
    used = [r["smooth"]["scenes"] for r in records["rows"] if "failure" not in r["smooth"]]
    radii = None
    if len(used) == 40:
        radii = calibrate_sources({k: [r[k]["pair"] for r in used] for k in NOMINAL}, NOMINAL)
    return dict(complete=len(used), radii=radii)


def run(out, source, frozen, stage):
    if stage == "support":
        if signature(out/"support.md") != SUPPORT:
            raise ValueError("Changed support plan")
        previous = checked(out/"calibration_records.json", CALIBRATION_ROWS)
        records = observe(out, source, frozen, True, allow_empty=True)
        for a, b in zip(previous["rows"], records["rows"], strict=True):
            for name in ("prior", "atlas", "smooth"):
                if "failure" not in a[name] and a[name] != b[name]:
                    raise ValueError("Support rule changed an existing result")
        seal(out/"support_calibration_records.json", records)
        seal(out/"support_calibration.json", calibrate_model(records))
    elif stage == "calibrate":
        records = observe(out, source, frozen, True)
        seal(out/"calibration_records.json", records)
        seal(out/"calibration.json", calibrate_model(records))
    else:
        from pie.imaging.separation_evidence import summarize

        locked = checked(out/"calibration.json", CALIBRATION)
        fits = checked(out/"calibration_records.json", CALIBRATION_ROWS)
        if calibrate_model(fits) != locked or set(split(False)).intersection(fits["indices"]):
            raise ValueError("Changed calibration or partitions overlap")
        if signature(out/"support.md") != SUPPORT:
            raise ValueError("Changed support plan")
        revised = checked(out/"support_calibration.json", REVISED)
        if calibrate_model(checked(out/"support_calibration_records.json", REVISED_ROWS)) != revised:
            raise ValueError("Changed uncertainty calibration")
        test = observe(out, source, frozen, False)
        seal(out/"test_records.json", test)
        seal(out/"separation.json", summarize(test["rows"], locked["radii"]))
        second = observe(out, source, frozen, False, allow_empty=True)
        for a, b in zip(test["rows"], second["rows"], strict=True):
            for name in ("prior", "atlas", "smooth"):
                if "failure" not in a[name] and a[name] != b[name]:
                    raise ValueError("Previously estimated response changed")
        seal(out/"support_records.json", second)
        seal(out/"support.json", summarize(second["rows"], revised["radii"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "frozen"):
        parser.add_argument(key, type=Path)
    parser.add_argument("stage", choices=("calibrate", "support", "test"))
    run(**vars(parser.parse_args()))
