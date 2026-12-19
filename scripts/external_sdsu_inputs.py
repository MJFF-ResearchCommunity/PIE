"""Inventory, verify and process SDSU-TS. Metadata only in inventory mode."""
import argparse
import csv
import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from external_open_inputs import listing, checked, fetch
from external_process import log
from pie.imaging import fastsurfer as fs


def inventory():
    d = listing("ds005664")
    description = "ds005664/dataset_description.json"
    if json.loads(checked(description, d[description]))["License"] != "CC0":
        raise ValueError("License")
    p = "ds005664/participants.tsv"
    subjects = list(csv.DictReader(io.StringIO(checked(p, d[p]).decode()), delimiter="\t"))
    if len(subjects) != 9 or len(set(x["participant_id"] for x in subjects)) != 9:
        raise ValueError("Unexpected sample")

    def item(arg):
        i, x, site = arg
        pid = x["participant_id"]
        if not re.fullmatch("sub-ts[0-9]+", pid) or x["sex"] not in ("F", "M"):
            raise ValueError("Subject metadata")
        path = f"ds005664/{pid}/ses-{site}1/anat/{pid}_ses-{site}1_acq-mprage_T1w"
        meta, scan = path + ".json", path + ".nii.gz"
        info = json.loads(checked(meta, d[meta]))
        return dict(tag=f"D{i:02d}", sub=pid, scanner=site, age=float(x["age"]), sex=int(x["sex"] == "M"),
                    manufacturer=info["Manufacturer"], model=info["ManufacturersModelName"],
                    tesla=info["MagneticFieldStrength"], sidecar_md5=d[meta][1], objects={scan: d[scan]})
    tasks = [(x, site) for x in sorted(subjects, key=lambda y: y["participant_id"]) for site in ("cfmri", "sdsu")]
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(item, [(i, x, s) for i, (x, s) in enumerate(tasks)]))


def process(folder, subjects):
    sd = folder / "fs"
    tasks = []
    def finish(sid):
        if not fs.complete_segmentation(sd, sid):
            raise RuntimeError("missing segmentation")
        fs.finish_stats(sd, sid, threads=3)
        fs.talairach_etiv(sd, sid)
        log("T1 pipeline done", sid)
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(subjects), 4):
            batch = [row["tag"] for row in subjects[i:i+4]]
            inputs = [folder / "scans" / (tag + "_T1w.nii.gz") for tag in batch]
            log("queue", batch)
            fs.segment_batch(inputs, sd)
            for tag, path in zip(batch, inputs):
                if not (sd / tag / fs.SEG_FILE).exists():
                    log("missing in batch, single retry", tag)
                    try:
                        fs.segment(path, sd, tag)
                    except RuntimeError as exc:
                        log("segmentation error", tag, str(exc))
                        continue
                tasks.append((tag, pool.submit(finish, tag)))
    for tag, result in tasks:
        if result.exception():
            log("error", tag, str(result.exception()))
    log("done")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["inventory", "fetch", "process"])
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    path = a.folder / "selection.json"
    if a.step == "inventory":
        panel = inventory()
        print(len(panel), set((r["scanner"], r["manufacturer"], r["model"], r["tesla"]) for r in panel))
        with path.open("x") as f:
            json.dump(panel, f, indent=2)
        print(hashlib.sha256(path.read_bytes()).hexdigest())
    else:
        if hashlib.sha256(path.read_bytes()).hexdigest() != a.sha256:
            raise ValueError("Inventory mismatch")
        panel = json.loads(path.read_text())
        fetch(a.folder / "scans", panel)
        if a.step == "process":
            process(a.folder, panel)
