"""Identify the roles of exterior leakage and noise in simulated false assignments."""
import argparse
from collections import Counter
from pathlib import Path

from collect_icv_repeats import seal
from pie.imaging.head_rotation import classify_pair
from pie.imaging.origin_phantom import STARTS
from pie.imaging.rotation_phantom import Background, pose_challenge
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_origin_phantom import registered_anatomies

PLAN = "d17c2547fe9f40ec8b76fc7dd1ca4121f4bd71a80acecc20b1835aaad17da789"
LOCK = "bf84314e86e3e34092d8489c21cc736c82b10a656c3e21121cc4ea973771128e"
SETTINGS = dict(original=Background(), noise_only=Background(exterior=0.), exterior_only=Background(noise=0.))


def summarize(rows):
    if len(rows) != 100:
        raise ValueError("Expected 100 complete anatomical records")
    report = {}
    for start in STARTS:
        table = {}
        for name in SETTINGS:
            calls = [classify_pair(row[name][start]) for row in rows]
            assigned = {i for i, call in enumerate(calls) if call in ("anatomy", "scanner")}
            if name == "original":
                prior = assigned
            table[name] = dict(counts=dict(Counter(calls)), assignments=len(assigned),
                               retained=len(prior & assigned), new=len(assigned-prior),
                               resolved=sum(calls[i] == "unresolved" for i in prior))
        report[start] = table
    q = report["qsm"]
    noise, exterior = q["noise_only"], q["exterior_only"]
    complete = all("missing" not in r["counts"] for k in STARTS for r in report[k].values())
    if q["original"]["assignments"] != 6:
        raise ValueError("Changed primary result")
    report.update(complete=complete,
                  necessary=complete and noise["resolved"] >= 5 and noise["assignments"] <= 5,
                  sufficient=complete and exterior["retained"] >= 5)
    return report


def run(out, source, frozen):
    if signature(out/"ablation.md") != PLAN:
        raise ValueError("Changed nuisance control plan")
    original = checked(out/"rotation_records.json", LOCK)["cases"]
    rows = []
    for case, labels, affine, predictions in registered_anatomies(source, frozen):
        row = {}
        for name, setting in SETTINGS.items():
            scores = pose_challenge(case, labels, affine, predictions, angles=(25,), background=setting)["25"]
            if name == "original" and scores != original[case]["25"]:
                raise ValueError("Original observations did not reproduce")
            row[name] = {k: [s.get("blank", s) for s in pair] for k, pair in scores.items()}
        rows.append(row)
        if (case+1) % 20 == 0:
            print("Compared", case+1, flush=True)
    seal(out/"ablation_records.json", rows)
    seal(out/"ablation.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "frozen"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
