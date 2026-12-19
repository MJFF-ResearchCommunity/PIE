"""Prepare, measure and seal the ON-Harmony ICV experiment. Use private storage."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from pie.imaging.intracranial import read_icv_estimate, run_synthseg_icv


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def seal(path, obj):
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Existing record differs")
    else:
        with path.open("xb") as file:
            file.write(raw)
    print(path.name, sha256(raw).hexdigest(), flush=True)


def roster(study):
    manifest = study / "listing" / "sha256_local.txt"
    if digest(manifest) != "9fcfec24499356174af8a99180c292442691425f8793352dca672fe67405eb87":
        raise ValueError("Unrecognized source release")
    approved = {k: h for h, k in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    dataset = study / "data" / "ds004712"
    people = []
    for person in dataset.glob("sub-*"):
        scans = {p.parts[-3][4:]: p for p in person.glob("ses-*/anat/*_T1w.nii.gz")}
        phase = "A" if "NOT3GEM001" in scans else "B"
        key = sha256(("PIE-ICV-person-v1|" + person.name).encode()).hexdigest()
        people.append((phase, key, scans))
    if Counter(row[0] for row in people) != {"A": 10, "B": 10}:
        raise ValueError("Unexpected phase counts")
    result = {}
    for i, (phase, key, scans) in enumerate(sorted(people)):
        selected = {"NOT1ACH001": ["philips"], "OXF1PRI001": ["siemens"],
                    ("NOT3GEM001" if phase == "A" else "NOT4GEP001"): ["ge"]}
        if len(scans) == 11:
            end, = (s for s in scans if s.endswith("006"))
            selected.setdefault(end[:-3] + "001", []).append("first")
            selected[end] = ["last"]
        elif len(scans) != 6:
            raise ValueError("Unexpected visit count")
        for visit, roles in selected.items():
            image = scans[visit]
            name = image.relative_to(dataset).as_posix()
            uid = sha256(("PIE-ICV-scan-v1|" + name).encode()).hexdigest()[:24]
            h = digest(image)
            if h != approved["ds004712/" + name]:
                raise ValueError("Changed scan")
            result[uid] = dict(source=name, sha256=h, worker=i % 2, person=key, phase=phase, roles=roles)
    counts = Counter(role for r in result.values() for role in r["roles"])
    if (len(result) != 74 or len({r["sha256"] for r in result.values()}) != 74 or
            counts != dict(philips=20, siemens=20, ge=20, first=9, last=9)):
        raise ValueError("Incomplete or duplicated ICV design")
    return dict(sorted(result.items()))


def prepare(study, root):
    rows = roster(study)
    root.mkdir(exist_ok=True, parents=True)
    seal(root / "roster.json", rows)
    for number in (0, 1):
        folder = root / f"worker{number}"
        images = folder / "inputs"
        images.mkdir(exist_ok=True, parents=True)
        ledger = {}
        for key, row in rows.items():
            if row["worker"] != number:
                continue
            src = study / "data" / "ds004712" / row["source"]
            dst = images / (key + ".nii.gz")
            if not dst.exists():
                shutil.copyfile(src, dst)
            if digest(dst) != row["sha256"]:
                raise ValueError("Staging checksum failed")
            ledger[key] = row["sha256"]
        seal(folder / "inputs.json", ledger)
        print("worker", number, len(ledger), flush=True)


def measure(folder, worker, python):
    images = json.loads((folder / "inputs.json").read_text())
    if not images or len(set(images.values())) != len(images):
        raise ValueError("Missing inputs or collisions")
    records = {}
    for i, (key, checksum) in enumerate(sorted(images.items()), 1):
        src = folder / "inputs" / (key + ".nii.gz")
        if digest(src) != checksum:
            raise ValueError("Unexpected input")
        case = folder / "estimates" / key
        record = dict(input=checksum)
        completed = case / "complete.json"
        try:
            if completed.is_file():
                est = read_icv_estimate(case)
            else:
                if case.exists():
                    raise RuntimeError("Partial output requires a logged infrastructure review")
                est = run_synthseg_icv(src, case, python=python, threads=(6, 12)[worker])
            record.update(asdict(est), mask=digest(case / "synthseg.nii.gz"),
                          table=digest(case / "volumes.csv"))
            if completed.exists():
                if json.loads(completed.read_text()) != record:
                    raise ValueError("Changed measurement")
            else:
                with completed.open("x") as f:
                    json.dump(record, f, sort_keys=True, allow_nan=False)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            record["failure"] = type(exc).__name__
        records[key] = record
        print(worker, i, len(images), record.get("failure", "ok"), flush=True)
    seal(folder / "measurements.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="action")
    a = sub.add_parser("prepare")
    a.add_argument("study", type=Path)
    a.add_argument("root", type=Path)
    a = sub.add_parser("measure")
    a.add_argument("folder", type=Path)
    a.add_argument("--worker", required=True, choices=(0, 1), type=int)
    a.add_argument("--python", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.study, args.root)
    else:
        measure(args.folder, args.worker, args.python)
