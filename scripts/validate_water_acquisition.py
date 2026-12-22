"""Score verified scanner panels with complete pairs and no pooling across panels."""
import argparse
import json
from pathlib import Path

from collect_icv_repeats import seal
from collect_water_acquisition import LOCKS, prior
from pie.imaging.water_repeatability import water_study
from prepare_paired_dwi import signature


def run(root, antwerp, previous, locks, controls):
    path = root / "controls.json"
    if signature(path) != controls:
        raise ValueError("Changed simulated controls")
    passed = json.loads(path.read_bytes())["passed"]
    rows = [line.split() for line in locks.read_text().splitlines()]
    selected = {key: digest for digest, key in rows}
    if len(rows) != len(LOCKS) or set(selected) != {f"visits-{s}.json" for s in LOCKS}:
        raise ValueError("Incomplete visit manifest")
    gates = {"simulation": passed}
    for study in LOCKS:
        path = root / f"visits-{study}.json"
        if signature(path) != selected[path.name]:
            raise ValueError("Changed visit table")
        records = json.loads(path.read_bytes())
        expected = prior(antwerp if study == "antwerp" else previous, study)
        if [v["key"] for v in records] != [v["key"] for v in expected]:
            raise ValueError("Missing or reordered person, scanner or run")
        if [v["digest"] for v in records] != json.loads((root / f"inputs-{study}.json").read_bytes()):
            raise ValueError("Visit and input digests disagree")
        report = water_study(records, repeats=2 if study == "antwerp" else 1)
        seal(root / f"results-{study}.json", report)
        gates[study + "_prediction"] = report["prediction_passed"]
        gates[study + "_agreement"] = report["agreement_passed"]
    primary = passed and gates["antwerp_prediction"] and gates["antwerp_agreement"]
    seal(root / "decision.json", dict(gates=gates, primary_passed=primary,
                                      transfer_passed=all(gates.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "antwerp", "previous"):
        p.add_argument(key, type=Path)
    p.add_argument("--locks", type=Path, required=True)
    p.add_argument("--controls", required=True)
    args = p.parse_args()
    run(args.root, args.antwerp, args.previous, args.locks, args.controls)
