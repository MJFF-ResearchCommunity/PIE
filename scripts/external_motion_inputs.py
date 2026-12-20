"""Manifest and blinded acquisition for the external motion study."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import re

from collect_icv_repeats import seal
from external_open_inputs import checked, listing

DATASET = "ds004332"
LIST_HASH = "73997c37f2d936628a2a64566099c5bf2c9fa8236fa25b27c9fb06f1fbd0e0fc"
SEQUENCES = {"t2tse": "T2w", "t1tirm": "T1w", "mprage": "T1w", "flair": "FLAIR"}
COUNTS = {"t2tse": 22, "t1tirm": 22, "mprage": 22, "flair": 10}


def token(value):
    return sha256(("PIE-external-motion-20261219|" + value).encode()).hexdigest()


def source_files(folder):
    path = folder / "list.json"
    if not path.exists():
        path.write_text(json.dumps(listing(DATASET), sort_keys=True))
    if sha256(path.read_bytes()).hexdigest() != LIST_HASH:
        raise ValueError("Source inventory changed")
    return json.loads(path.read_bytes())


def select(files):
    pairs, images = Counter(), {}
    for path, (size, digest) in sorted(files.items()):
        match = re.fullmatch(
            r"ds004332/(sub-[a-zA-Z0-9]+)/anat/\1_acq-(t2tse|t1tirm|mprage|flair)"
            r"pmcoff_rec-wore_run-0([12])_(T1w|T2w|FLAIR)\.nii", path)
        if not match:
            continue
        subject, seq, run, contrast = match.groups()
        if contrast != SEQUENCES[seq] or not re.fullmatch("[0-9a-f]{32}", digest):
            raise ValueError("Unexpected image metadata")
        person = token(subject)
        pairs[seq, person, int(run)-1] += 1
        images[token(path)] = dict(person=person, sequence=seq, motion=int(run)-1, path=path,
                                   size=size, md5=digest)
    people = {p for _, p, _ in pairs}
    if len(people) != 22 or len({v["md5"] for v in images.values()}) != 152:
        raise ValueError("Unexpected subject or image identity counts")
    for seq, n in COUNTS.items():
        selected = {p for s, p, _ in pairs if seq == s}
        if len(selected) != n or any(pairs[seq, p, r] != 1 for p in selected for r in (0, 1)):
            raise ValueError("Expected paired still and nod acquisitions")
    calibration = set(sorted(people)[:10])
    for row in images.values():
        row["partition"] = ("ranking" if row["sequence"] == "flair" else
                            "calibration" if row["person"] in calibration else "test")
    return images


def verify(path, row):
    if path.stat().st_size != row["size"] or md5(path.read_bytes()).hexdigest() != row["md5"]:
        raise ValueError("Changed image")
    return sha256(path.read_bytes()).hexdigest()


def fetch(folder, rows, jobs):
    scans = folder / "scans"
    scans.mkdir(exist_ok=True, mode=0o700)

    def one(key):
        row = rows[key]
        path = scans / (key + ".nii")
        if not path.exists():
            payload = checked(row["path"], (row["size"], row["md5"]))
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(payload)
            tmp.replace(path)
        return key, verify(path, row)

    results = {}
    with ThreadPoolExecutor(jobs) as pool:
        for key, digest in pool.map(one, sorted(rows)):
            results[key] = digest
            if len(results) % 10 == 0:
                print("Verified", len(results), flush=True)
    seal(folder / "images.json", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "fetch"))
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, mode=0o700, parents=True)
    files = source_files(args.folder)
    name = DATASET + "/dataset_description.json"
    meta = json.loads(checked(name, files[name]))
    if meta["License"] != "CC0" or not meta["DatasetDOI"].endswith("ds004332.v1.3.0"):
        raise ValueError("Unrecognized release")
    rows = select(files)
    path = args.folder / "selection.json"
    if args.action == "select":
        seal(path, rows)
    elif json.loads(path.read_bytes()) == rows:
        fetch(args.folder, rows, args.jobs)
    else:
        raise ValueError("Selection changed")


if __name__ == "__main__":
    main()
