"""Fit fixed anatomical samples, retaining method-specific missingness and coordinates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.water_support import score_visit, spatial_selections
from prepare_paired_dwi import signature
from prepare_water_sources import store

SIZE = dict(baseline=14, antwerp=152, original=40, transfer=20)
REPEAT = {
    "antwerp": "162b6c1e74a3dfc05f5bb4ab014b8753358059b2906e2d30caedcbf60a3c7883",
    "baseline": "75bfc31c5bd5a8b9d81a29947e7f4f1dfc9a5e8f2c5d1286e7b29ac2e227cee1",
}
ON = {
    "original": "e4f6fcb16f178005f2f5c4631b7b418b1d4d1dd470af98fc52d732611d594bb7",
    "transfer": "285e2efe08285fa98d97c190e867409d7ed78cca3c907d04ada46460292f198e",
}


def compare(current, previous):
    if current is None or previous is None:
        if current is not previous:
            raise ValueError("Calibration differs from previous study")
        return
    if current["total"] != previous["total"] or current["valid"] != previous["valid"]:
        raise ValueError("Different number of eligible voxels")
    for key in ("mean", "median"):
        a, b = current[key], previous[key]
        if a != b and (a is None or b is None or not np.isclose(a, b, atol=1.e-10, rtol=0)):
            raise ValueError("Different fitted region")


def fit_visit(job):
    folder, panel, i, info, old = job
    path = folder / panel / f"{i}.npz"
    if signature(path) != info["digest"]:
        raise ValueError("Prepared sample changed")
    with np.load(path, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    primary = "atlas" if panel in REPEAT else "individual"
    qc = dict(info["qc"])
    regions = {}
    arrays = dict(placed=bool(a["placed"]))
    if a["placed"]:
        arrays.update(affine=a["affine"], mean=a["mean"])
        for name in ("individual", "atlas"):
            prefix = "" if name == "individual" or panel == "antwerp" else "atlas_"
            if (prefix + "y") not in a or (name == "individual" and panel == "antwerp"):
                continue
            y, xyz, side = (a[prefix + k] for k in ("y", "coords", "side"))
            masks = (spatial_selections(xyz, side, a["affine"], a["mean"].shape, a["counts"])
                     if name == "individual" else None)
            item, signals = score_visit(y, a["b"], a["v"], side, a["refs"], a["schedule"],
                                        masks=masks, withhold=panel == "baseline",
                                        benchmark=name == primary)
            regions[name] = item
            arrays.update({name + "_" + k: v for k, v in dict(signals, coords=xyz, side=side).items()})
        if primary not in regions:
            raise ValueError("Lost original anatomical region")
        current = regions[primary]["arms"]["full"]
        if panel in REPEAT:
            for key in ("control", "weaker"):
                compare(current[key], old["arms"][key])
        else:
            compare(current.get("control"), old["fits"].get("combined"))
        qc.update(regions[primary]["qc"])
    elif panel in REPEAT or old["placed"]:
        raise ValueError("Unexpected missing record")
    record = folder / ("fitted_" + panel) / f"{i}.npz"
    return dict(qc=qc, placed=bool(a["placed"]), regions=regions, digest=store(record, arrays))


def run(folder, panel, previous, jobs):
    (folder / ("fitted_" + panel)).mkdir(mode=0o700, exist_ok=True)
    inputs = json.loads((folder / f"prepared_{panel}.json").read_bytes())
    name = f"sensitivity_{panel}_records.json" if panel in REPEAT else f"visits-{panel}.json"
    if signature(previous / name) != {**REPEAT, **ON}[panel]:
        raise ValueError("Incorrect reference manifest")
    prior = json.loads((previous / name).read_bytes())
    if len(inputs) != SIZE[panel] or len(prior) != SIZE[panel]:
        raise ValueError("Unexpected sample size")
    tasks = [(folder, panel, i, info, prior[i]) for i, info in enumerate(inputs)]
    results = []
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(fit_visit, tasks):
            results.append(row)
            if len(results) % 10 == 0:
                print(len(results), "of", len(tasks), flush=True)
    seal(folder / f"fits_{panel}.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("panel", choices=SIZE)
    p.add_argument("previous", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    run(args.folder, args.panel, args.previous, args.jobs)
