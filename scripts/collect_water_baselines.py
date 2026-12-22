"""Check unique pre-intervention diffusion acquisitions in OpenNeuro ds006072."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re

from external_imaging_inputs import retrieve
from external_open_inputs import BASE, listing

LOCK = "034e5a1f37477585691463b2d76a07f53e34e74055d2638f901e11caf301a7e4"
SCHEDULE = "ds006072/session_data.csv"


def inventory(folder):
    path = folder / "ds006072.json"
    raw = path.read_bytes() if path.exists() else json.dumps(listing("ds006072"), sort_keys=True).encode()
    if hashlib.sha256(raw).hexdigest() != LOCK:
        raise ValueError("Changed acquisition inventory")
    if not path.exists():
        path.write_bytes(raw)
    return json.loads(raw)


def baseline_pairs(schedule, files):
    """Use baseline session numbers and image identity, not runs or replication IDs."""
    groups = {}
    for row in schedule:
        who = row["PatientName"]
        if not re.fullmatch(r"P[1-7]", who) or not re.fullmatch(who + r"_Baseline[0-9]+", row["SessionID"]):
            continue
        key = row["SessionNumber"]
        if not re.fullmatch("sub-" + who + "_ses-[0-9]+", key):
            raise ValueError("Inconsistent participant and session")
        prefix = "ds006072/" + key.replace("_", "/") + "/dwi/" + key + "_acq-ABCDdMRIb1500"
        images = sorted(k for k in files if k.startswith(prefix) and k.endswith("_dwi.nii"))
        if not images:
            continue
        for ext in (".nii", ".bval", ".bvec"):
            if len({files[k[:-4] + ext][1] for k in images}) != 1:
                raise ValueError("Inconsistent aliases or multiple acquisitions in a visit")
        groups.setdefault(who, []).append((int(key.split("-")[-1]), images))
    visits = []
    for person in sorted(groups):
        candidates = sorted(groups[person])
        if len(candidates) < 2 or candidates[0][0] == candidates[1][0]:
            raise ValueError("Missing an independent baseline visit")
        visits.extend(images for _, images in candidates[:2])
    if len({files[images[0]][1] for images in visits}) != len(visits):
        raise ValueError("Duplicate data across baseline sessions")
    return visits


def opposing(files, key):
    prefix = key.split("/dwi/")[0] + "/fmap/"
    return sorted(k for k in files if k.startswith(prefix) and k.endswith("_epi.json"))


def collect(folder, jobs, *, fetch=False):
    files = inventory(folder)

    def ensure(key):
        path = folder / key
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Unsafe path")
        if not fetch and not path.is_file():
            raise FileNotFoundError("Missing verification input")
        retrieve((BASE + key, path, *files[key], None))

    ensure(SCHEDULE)
    with (folder / SCHEDULE).open(newline="") as f:
        visits = baseline_pairs(csv.DictReader(f), files)
    if len(visits) != 14:
        raise ValueError("Unexpected visit count")
    keys = []
    for group in visits:
        key = group[0]
        keys.extend(key[:-4] + ext for ext in (".bval", ".bvec", ".json", ".nii"))
        keys.extend(k[:-4] + ".json" for k in group[1:])
        keys.extend(opposing(files, key))
    with ThreadPoolExecutor(jobs) as pool:
        for i, _ in enumerate(pool.map(ensure, keys)):
            if keys[i].endswith(".nii"):
                print("Verified acquisition", i + 1,
                      "of", len(keys), "objects", flush=True)
    for group in visits:
        if len(group) > 1:
            fields = ("AcquisitionTime", "PhaseEncodingDirection", "TotalReadoutTime",
                      "EchoTime", "RepetitionTime", "ReconMatrixPE", "SliceThickness")
            tables = [json.loads((folder / (k[:-4] + ".json")).read_bytes()) for k in group]
            if len({tuple(t[k] for k in fields) for t in tables}) != 1:
                raise ValueError("Acquisition sidecars disagree across aliases")
    return [folder / g[0] for g in visits]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    args.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    collect(args.folder, args.jobs, fetch=True)
