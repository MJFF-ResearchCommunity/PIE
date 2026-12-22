"""Aggregate locked visit records with fixed denominators and participant resampling."""
import argparse
import json
from pathlib import Path

from collect_icv_repeats import seal
from measure_freewater_scanners import verify_order
from pie.imaging.freewater_evidence import paired_scanner_report
from prepare_paired_dwi import signature


def score(root, study, lock):
    path = root / f"measured-{study}.json"
    if signature(path) != lock:
        raise ValueError("Incorrect measurement digest")
    visits = json.loads(path.read_bytes())
    if [r["digest"] for r in visits] != json.loads((root / f"signals-{study}.json").read_bytes()):
        raise ValueError("Mismatched signal manifest")
    people = verify_order(visits, study)
    report = paired_scanner_report(visits)
    seal(root / f"report-{study}.json", report)
    return people, report


def run(root, original_lock, transfer_lock):
    people, original = score(root, "original", original_lock)
    if transfer_lock:
        overlap, transfer = score(root, "transfer", transfer_lock)
        if not overlap.issubset(people):
            raise ValueError("Unexpected overlap between scanner panels")
        gates = {k: json.loads((root / f"{k}.json").read_bytes())["passed"]
                 for k in ("manual", "simulation")}
        for name, report in (("original", original), ("transfer", transfer)):
            for key in ("agreement", "prediction"):
                gates[f"{name}_{key}"] = report[f"{key}_passed"]
        seal(root / "decision.json", dict(gates=gates, passed=all(gates.values()),
                                          shared_participants=len(overlap)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--original-lock", required=True)
    p.add_argument("--transfer-lock")
    args = p.parse_args()
    run(args.root, args.original_lock, args.transfer_lock)
