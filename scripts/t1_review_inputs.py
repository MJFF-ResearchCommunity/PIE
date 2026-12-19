"""Outcome-blind MR-ART acquisition and PIE processing for the T1 QC study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd

from external_open_inputs import listing, checked, fetch
from external_sdsu_inputs import process
from pie.imaging.t1_reliability import t1_sharpness

STUDY = "ds004173"
DIGEST = "88286659db975e6957df8b75577acea5b22173958e5dc684f070418c424051c3"


def write_once(path, data):
    with path.open("xb") as f:
        f.write(data)
    print(path.name, sha256(data).hexdigest(), flush=True)


def files(folder):
    path = folder / "mrart-inventory.json"
    if not path.exists():
        write_once(path, json.dumps(listing(STUDY), sort_keys=True).encode())
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("MR-ART inventory changed")
    return json.loads(raw)


def inventory(f):
    scans = {}
    for key in sorted(f):
        if not key.endswith("_T1w.nii.gz"):
            continue
        match = re.fullmatch(r"ds004173/(sub-[a-zA-Z0-9]+)/anat/\1_acq-(standard|headmotion[12])_T1w.nii.gz", key)
        if not match:
            raise ValueError("Unexpected acquisition name")
        sub, task = match.groups()
        scans[sub, task] = key
    common = sorted([s for s, task in scans if task == "standard" and (s, "headmotion2") in scans],
                    key=lambda s: sha256(("PIE-T1-QC-v1|" + s).encode()).hexdigest())
    if len(common) != 147 or len(scans) != 436 or len({s for s,t in scans}) != 148:
        raise ValueError("MR-ART cohort mismatch")
    rows = []
    for i, ((s, t), path) in enumerate(scans.items()):
        rows.append(dict(sub=s, task=t, tag=f"qc{i:04d}", name=Path(path).name[:-7],
                         split="train" if s in common[:48] else "test",
                         etiv=s in common[48:68] and t != "headmotion1", objects={path:f[path]}))
    return rows


def measure(path):
    return asdict(t1_sharpness(path))


def main(step, folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    f = files(folder)
    rows = inventory(f)
    selected = [r for r in rows if r["etiv"]]
    print("Total, calibration, test, eTIV scans",len(rows),sum(r["split"]=="train" for r in rows),
          sum(r["split"]=="test" for r in rows),len(selected),flush=True)
    if step == "inventory":
        return
    desc = STUDY + "/dataset_description.json"
    if json.loads(checked(desc,f[desc]))["License"] != "CC0":
        raise ValueError("Check current access terms")
    chosen = selected if step=="process" else rows
    scans = folder / "scans"
    fetch(scans, chosen)
    if step == "process":
        process(folder, selected)
    elif step == "measure":
        with ProcessPoolExecutor(jobs) as pool:
            metrics = list(pool.map(measure,[scans/(r["tag"]+"_T1w.nii.gz") for r in rows]))
        frame = pd.DataFrame([dict(tag=r["tag"], **m) for r,m in zip(rows, metrics)])
        write_once(folder/"measurements.csv", frame.to_csv(index=False).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["inventory","fetch","process","measure"])
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    a=p.parse_args()
    main(a.step,a.folder,a.jobs)
