"""Recreate the outcome-blind ds000206 inventory and run PIE's existing T1 path."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from external_open_inputs import listing, checked, fetch
from external_sdsu_inputs import process
from external_travellers import FEATURES
from pie.imaging.srpbs import _voxel_hash
from pie.imaging.travelling import (select_travelling_t1, verify_travelling_selection,
                                    travelling_volumes)

DATASET = "ds000206"
SLOTS = ("CCF1", "DART1", "IOWA2", "JHU1", "MGH1", "UCI1", "UMN1", "UW1")


def inventory(files, meta):
    rows = []
    for k in sorted(meta):
        subject, session = k.split("/")[1:3]
        if not re.fullmatch("sub-THP[0-9]{4}", subject) or not k.endswith("_run-01_T1w.nii.gz"):
            continue
        if not session.startswith("ses-" + subject[4:]):
            raise ValueError("Subject and visit disagree")
        slot = session[4+len(subject[4:]):]
        if slot not in SLOTS:
            continue
        sidecar = k[:-7] + ".json"
        rows.append(dict(sub=subject, scanner=slot[:-1], day=int(slot[-1]), file=k,
                         objects={k: files[k]}, header_md5=files[sidecar][1], **meta[k]))
    data = pd.DataFrame(rows)
    people = sorted(data["sub"].unique())
    fields = ["Manufacturer", "ManufacturersModelName", "PulseSequenceType",
              "RepetitionTime", "FlipAngle", "MagneticFieldStrength"]
    selected = select_travelling_t1(data, people, identity=fields, minimum_scanners=8).selected
    if len(people) != 5 or len(rows) != 40 or len(selected) != 40:
        raise ValueError("Expected the complete 5 by 8 panel")
    # No demographic TSV is provided. Do not infer participant age or sex.
    out = []
    for i, row in enumerate(selected.to_dict("records")):
        tag = f"thp{i:03d}"
        out.append(dict(row, age=None, sex=None, tag=tag, staged="scans/" + tag + "_T1w.nii.gz"))
    return out


def make_manifest():
    files = listing(DATASET)
    desc = DATASET + "/dataset_description.json"
    if json.loads(checked(desc, files[desc]))["License"] != "CC0":
        raise ValueError("Review licence")
    meta = {}
    for k in sorted(files):
        if k.endswith("_run-01_T1w.nii.gz") and re.fullmatch("sub-THP[0-9]{4}", k.split("/")[1]):
            side = k[:-7] + ".json"
            meta[k] = json.loads(checked(side, files[side]))
    return inventory(files, meta)


def freeze(folder, expected):
    manifest = (folder / "inventory.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != expected:
        raise ValueError("OpenNeuro inventory mismatch")
    rows = json.loads(manifest)
    fetch(folder / "scans", rows)
    for r in rows:
        path = folder / r["staged"]
        r["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        r["voxel_sha256"] = _voxel_hash(path)
    if len({r["voxel_sha256"] for r in rows}) != 40:
        raise ValueError("Duplicate voxel arrays")
    return rows


def export(folder, digest):
    table = travelling_volumes(folder, digest, FEATURES)
    valid = np.isfinite(table[FEATURES]) & table[FEATURES].gt(0)
    print(json.dumps(dict(count=len(table), qc=table.qc_reason.value_counts().to_dict(),
                          unusable_features=int((~valid).sum().sum()))))
    target = folder / "features.csv"
    table.to_csv(target, mode="x", index=False)
    print(hashlib.sha256(target.read_bytes()).hexdigest())


def save(folder, name, rows):
    contents = json.dumps(rows, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with (folder / name).open("xb") as f:
        f.write(contents)
    print(len(rows), hashlib.sha256(contents).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["inventory", "freeze", "process", "export"])
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.step == "inventory":
        save(args.folder, "inventory.json", make_manifest())
    elif args.step == "freeze":
        save(args.folder, "selection.json", freeze(args.folder, args.sha256))
    elif args.step == "process":
        process(args.folder, verify_travelling_selection(args.folder, args.sha256))
    else:
        export(args.folder, args.sha256)
