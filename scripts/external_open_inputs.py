"""Build an outcome-free inventory of two OpenNeuro snapshots, then fetch only selected public data."""
import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://s3.amazonaws.com/openneuro.org/"
AGE, SPINS = "ds003592", "ds003011"


def get(url):
    for wait in (1, 3, 6, 12):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError:
            time.sleep(wait)
    raise RuntimeError("Download failed")


def listing(dataset):
    params = {"prefix": dataset + "/", "list-type": "2"}
    files = {}
    while True:
        root = ET.fromstring(get(BASE + "?" + urllib.parse.urlencode(params)))
        for item in root.findall("{*}Contents"):
            name = item.findtext("{*}Key")
            files[name] = [int(item.findtext("{*}Size")), item.findtext("{*}ETag").strip('"')]
        if root.findtext("{*}IsTruncated") == "false":
            return files
        params["continuation-token"] = root.findtext("{*}NextContinuationToken")


def checked(name, specs):
    data = get(BASE + urllib.parse.quote(name))
    if len(data) != specs[0] or hashlib.md5(data).hexdigest() != specs[1]:
        raise ValueError("Published size or MD5 changed")
    return data


def inventory():
    files = {**listing(AGE), **listing(SPINS)}
    for dataset in (AGE, SPINS):
        key = dataset + "/dataset_description.json"
        if json.loads(checked(key, files[key]))["License"] != "CC0":
            raise ValueError("Unexpected license")
    key = AGE + "/participants.tsv"
    people = list(csv.DictReader(io.StringIO(checked(key, files[key]).decode()), delimiter="\t"))
    if len({p["participant_id"] for p in people}) != len(people):
        raise ValueError("Duplicate")
    bins, result = {}, []
    for p in people:
        sid = p["participant_id"]
        if not re.fullmatch("sub-[0-9]+", sid) or p["openneuro"] != "0" or p["sex"] not in ("M", "F"):
            continue
        base = f"{AGE}/{sid}/ses-1/anat/{sid}_ses-1_"
        paths = [base + s + ".nii.gz" for s in ("T1w", "FLAIR")]
        if all(s in files for s in paths):
            bins.setdefault((p["site"], p["sex"], p["agegroup"]), []).append((sid, paths))
    print("Candidate counts by cell", {str(k): len(v) for k, v in bins.items()})
    for (site, sex, age), rows in sorted(bins.items()):
        rows.sort(key=lambda entry: hashlib.sha256(("PIE-20261218-" + entry[0]).encode()).digest())
        for sid, paths in rows[:2]:
            result.append(dict(tag=f"F{len(result):02d}", study=AGE, person=sid, site=site, sex=sex, age=age,
                               objects={k: files[k] for k in paths}))
    if len(bins) != 8 or len(result) != 16:
        raise ValueError("Insufficient cells")
    for k in sorted(files):
        m = re.fullmatch(SPINS + r"/(sub-\d+)/ses-Y([12])(CMH|MRC|ZHH)/anat/\1_ses-Y\2\3_run-1_T1w.nii.gz", k)
        if m:
            result.append(dict(tag=f"S{len(result)-16:02d}", study=SPINS, person=m[1], year=int(m[2]), site=m[3],
                               objects={k: files[k]}))
    if len(result) != 34 or len({x["person"] for x in result[16:]}) != 3:
        raise ValueError("Unexpected SPINS panel")
    return result


def fetch(folder, items):
    def one(row):
        for k, specs in row["objects"].items():
            fname = row["tag"] + ("_T1w.nii.gz" if k.endswith("_T1w.nii.gz") else "_FLAIR.nii.gz")
            path = folder / fname
            if not path.exists():
                data = checked(k, specs)
                with path.open("xb") as f:
                    f.write(data)
            if hashlib.md5(path.read_bytes()).hexdigest() != specs[1]:
                raise ValueError("File changed")
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(one, items))
    print("Verified", len(items), "sessions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("inventory", "fetch"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    manifest = args.folder / "selection.json"
    if args.step == "inventory":
        chosen = inventory()
        with manifest.open("x") as f:
            json.dump(chosen, f, indent=2)
    else:
        fetch(args.folder / "scans", json.loads(manifest.read_text()))
    print("selection sha256", hashlib.sha256(manifest.read_bytes()).hexdigest())
