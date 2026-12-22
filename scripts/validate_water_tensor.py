"""Recheck frozen baseline and scanner panels before comparing tensor estimators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from collect_water_baselines import collect
from measure_diffusion_repeats import templates
from measure_water_baselines import baseline_sample
from pie.imaging.water_tensor_study import tensor_report, tensor_visit
from prepare_paired_dwi import signature

LOCK = {
    "rigid.json": "5efbee14048c898454aaa072b0d14bcc02e2558343b4ae278f99b85abb0d9fd9",
    "baseline_records.json": "6ef4dec7f62e27a1afe5258c1e5146ebe5a6f4f7ad8f452d0e7b74dc88d075b7",
    "inputs-antwerp.json": "7f8697f9db3cbb28126a1454f10583ff19e0a0729b54dd34118664b4f6434940",
    "visits-antwerp.json": "b7d08030c69f65cec3596b00744070e0ac9aaa90f017e2723124984fc9994d52",
}


def locked(path):
    if signature(path) != LOCK[path.name]:
        raise ValueError("Changed acquisition or control manifest")
    return json.loads(path.read_bytes())


def verify_control(actual, prior):
    for k in ("counts", "valid", "total", "high"):
        if actual[k] != prior[k]:
            raise ValueError("Prior control counts changed")
    if "at_limit" in prior and actual["low"] + actual["high_limit"] != prior["at_limit"]:
        raise ValueError("Prior control extremes changed")
    for k in ("low", "high_limit"):
        if k in prior and actual[k] != prior[k]:
            raise ValueError("Prior extreme counts changed")
    for field in ("mean", "median"):
        x, y = actual[field], prior[field]
        if x != y and (x is None or y is None or not np.isclose(x, y, atol=1.e-10, rtol=0)):
            raise ValueError("Prior control fraction changed")


def baseline(item):
    task, previous = item
    _, sample = baseline_sample(task)
    if sample is None:
        raise ValueError("Prior placement changed")
    y, b, v, sides, refs, schedule = sample
    row = tensor_visit(y, b, v, sides, refs, full_schedule=schedule, withhold=1000., sensitivity=True)
    verify_control(row["arms"]["control"], previous["arms"]["calibrated"])
    return row


def scanner(item):
    path, digest, previous = item
    if signature(path) != digest or digest != previous["digest"]:
        raise ValueError("Changed scanner archive")
    with np.load(path, allow_pickle=False) as data:
        if not data["placed"] or str(data["key"]) != previous["key"]:
            raise ValueError("Unexpected placement or scan order")
        row = tensor_visit(*(data[k] for k in ("y", "b", "v", "side", "references")), sensitivity=True)
    verify_control(row["arms"]["control"], previous["fits"]["combined"])
    return row


def run(output, study, folder, refs, jobs):
    if study == "baseline":
        templates(refs)
        paths = collect(folder, jobs)
        locks = locked(folder / "rigid.json")
        prior = locked(folder / "baseline_records.json")
        if len(paths) != 14 or len(locks) != 14 or len(prior) != 14:
            raise ValueError("Incomplete baseline panel")
        tasks = [((folder, refs, i, p, locks[i]), prior[i]) for i, p in enumerate(paths)]
        method, repeats = baseline, 1
    else:
        locks = locked(folder / "inputs-antwerp.json")
        prior = locked(folder / "visits-antwerp.json")
        if len(locks) != 152 or len(prior) != 152:
            raise ValueError("Incomplete scanner panel")
        tasks = [(folder / "antwerp" / f"{i}.npz", digest, prior[i]) for i, digest in enumerate(locks)]
        method, repeats = scanner, 2
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(method, tasks):
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(tasks):
                print(len(rows), "of", len(tasks), flush=True)
    original = []
    for row in rows:
        arms = {k: {key: value for key, value in arm.items() if key not in ("weak", "weak_gains")}
                for k, arm in row["arms"].items() if k != "weaker"}
        pred = row["predictions"]
        original.append(dict(arms=arms, predictions={k: pred[k] for k in arms} if pred else None))
    seal(output / f"tensor_{study}_records.json", original)
    seal(output / f"tensor_{study}.json", tensor_report(original, repeats=repeats))
    seal(output / f"sensitivity_{study}_records.json", rows)
    seal(output / f"sensitivity_{study}.json", tensor_report(rows, repeats=repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("study", choices=("baseline", "antwerp"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.study == "baseline" and not args.refs:
        parser.error("Provide the template folder using --refs")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    run(args.output, args.study, args.source, args.refs, args.jobs)
