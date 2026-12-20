"""Lock independent UCLA predictions before joining the pinned MRIQC references."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd
import requests

from collect_icv_repeats import seal
from external_imaging_inputs import inputs, fingerprint
from validate_clinical_t1 import measure_one, calibration
from pie.imaging.clinical_t1 import audit_transfer
from pie.imaging.t1_reliability import fit_t1_review

BASE = "https://raw.githubusercontent.com/nipreps/mriqc/0.15.2/mriqc/data/csv/"
PROTOCOL = "UCLA/ds000030"


def predict(folder, source, jobs):
    cache = folder / "ucla-measures"
    cache.mkdir(exist_ok=True)
    tasks = []
    for name, (size, checksum) in sorted(inputs(folder, "ds000030").items()):
        path = folder / name
        if path.stat().st_size != size or fingerprint(path) != checksum:
            raise ValueError("Changed scan")
        tasks.append((path.parents[1].name.removeprefix("sub-"), path, cache))
    if len({item[0] for item in tasks}) != 265:
        raise ValueError("Nonunique target")
    with ProcessPoolExecutor(jobs) as pool:
        train = calibration(source, cache, pool)
        model = fit_t1_review(train)
        held = pd.DataFrame(pool.map(measure_one, tasks)).set_index("tag")
    if not held.index.is_unique or set(held.index) != {item[0] for item in tasks}:
        raise ValueError("Unexpected measurement IDs")
    ok = held[held.issue.eq("")]
    if pd.concat([train.voxel_digest, ok.voxel_digest]).duplicated().any():
        raise ValueError("Repeated voxel content")
    scores = audit_transfer(model, ok.assign(sub=PROTOCOL + "/" + ok.index, protocol=PROTOCOL),
                            target_protocol=PROTOCOL)
    frame = held[["issue", "sha256"]].join(scores)
    seal(folder / "ucla-predictions.json", dict(threshold=float(model.threshold),
         training=sorted(train.sha256), records=json.loads(frame.to_json(orient="index", double_precision=15))))


def table(name, digest, label, expected):
    response = requests.get(BASE + name, timeout=60)
    response.raise_for_status()
    if sha256(response.content).hexdigest() != digest:
        raise ValueError("Reference source changed")
    data = pd.read_csv(BytesIO(response.content), dtype={"subject_id": str})
    series = data.set_index("subject_id")[label]
    if not series.index.is_unique or set(series.index) != expected:
        raise ValueError("Reference coverage mismatch")
    return series


def evaluate(folder, digest):
    from pie.imaging.clinical_t1 import independent_review_summary
    raw = (folder / "ucla-predictions.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Prediction lock mismatch")
    obj = json.loads(raw)
    frame = pd.DataFrame.from_dict(obj["records"], orient="index")
    roster = {Path(n).parents[1].name.removeprefix("sub-") for n in inputs(folder, "ds000030")}
    grade = table("y_ds030.csv", "90304a998557c5a72016d5077921af96a7384da11ddcdcb7b389e71ca5120815",
                  "rater_1", roster)
    ghost = table("manual_qc/ds030_ghosts_x.csv",
                  "6b60d636304c04ff6f91bc91e5c94a96d0d9de0e2f23ef1ce0800d39cd6cef32", "ghost", roster)
    if not grade.isin([-1, 0, 1]).all():
        raise ValueError("Unrecognized quality label")
    frame["exclude"] = grade.lt(0)
    output = {"lock": digest, "threshold": obj["threshold"],
              "primary": independent_review_summary(frame, expected=roster)}
    groups = {"definite": grade.ne(0)}
    if ghost.isin([0, 1]).all():
        groups.update(ghost=ghost.eq(1), no_ghost=ghost.eq(0))
    else:
        output["annotation_issue"] = "Unavailable or nonbinary ghost indicators"
    for key, mask in groups.items():
        subset = set(mask.index[mask])
        if subset:
            output[key] = independent_review_summary(frame.loc[frame.index.isin(subset)], expected=subset)
    seal(folder / "ucla-results.json", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    way = cli.add_mutually_exclusive_group(required=True)
    way.add_argument("--calibration", type=Path)
    way.add_argument("--predictions-sha256")
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.calibration:
        predict(args.root, args.calibration, args.jobs)
    else:
        evaluate(args.root, args.predictions_sha256)
