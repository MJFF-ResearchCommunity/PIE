"""Reproduce original QSM decisions and isolate simulated grid geometry effects."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import normalized_patch, require_grid
from pie.imaging.nigral_rank_metrics import side_containment
from pie.imaging.nigral_sampling import MANUAL
from pie.imaging.qsm_evidence import geometry_summary, sampling_grids
from pie.imaging.qsm_segmentation import project_qsm, segment_qsm
from predict_qsm_segmentation import fit_models
from prepare_nigral_shift import original, verified
from prepare_water_sources import store
from validate_individual_nigra import cases, digest, read
from validate_qsm_segmentation import FROZEN


def freeze(out, previous, files):
    locks = verified(out, "frozen", FROZEN)
    voxel, boundary = fit_models(out, previous)
    saved = out / "grids"
    saved.mkdir(exist_ok=True)
    rows = []
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock) in enumerate(zip(files, locks["ruijin"], strict=True)):
            old = original(out / "frozen" / f"{i}.npz", lock["digest"])
            affine = old["affine"]
            images = [normalized_patch(read(archive, key, c), affine) for c in ("T1", "QSM")]
            result = segment_qsm(*images, voxel_model=voxel, boundary_model=boundary)
            if not np.array_equal(result.labels, old["labels"]):
                raise ValueError("A frozen segmentation changed")
            shape = old["20_0_qsm"].shape
            data = dict(affine=affine)
            for name, grid in sampling_grids(affine, shape):
                try:
                    roi, _, _ = project_qsm(result, affine, shape, grid, np.eye(4))
                except ValueError as issue:
                    if str(issue) != "Missing or ambiguous posterior voxels":
                        raise
                    roi = np.zeros(shape, np.int16)
                if name in ("000", "111"):
                    prefix = "20_"+name[0]+"_"
                    if not np.array_equal(grid, old[prefix+"grid"]) or not np.array_equal(roi, old[prefix+"qsm"]):
                        raise ValueError("Changed initial geometry or choices")
                data[name] = roi
                data[name+"_grid"] = grid
            rows.append(store(saved / f"{i}.npz", data))
            if (i+1) % 20 == 0:
                print("Reproduced masks and projected eight positions", i+1, flush=True)
    seal(out / "grids.json", rows)


def run(out, source, previous, replay=False):
    plan = out / "release/registration/geometry.md"
    if digest(plan) != "517edd63c324b4f5c25c163643ac2dcaae1c0ee46e1f428f1b039f1988ba0d77":
        raise ValueError("Wrong analysis plan")
    for line in plan.read_text().splitlines()[-4:]:
        value, name = line.split()
        if digest(out / name) != value:
            raise ValueError("Changed original evidence")
    files = cases(source, "val")
    if not replay:
        freeze(out, previous, files)
    hashes = json.loads((out / "grids.json").read_bytes())
    prior = json.loads((out / "sampling_records.json").read_bytes())
    rows = []
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock, old) in enumerate(zip(files, hashes, prior, strict=True)):
            data = original(out / "grids" / f"{i}.npz", lock)
            manual = read(archive, key, "QSM_mask")
            require_grid(manual, data["affine"])
            truth = np.asarray(manual.dataobj)
            measurements = {}
            for name, grid in sampling_grids(data["affine"], data["000"].shape):
                if not np.array_equal(grid, data[name+"_grid"]):
                    raise ValueError("Target affine changed")
                sides = []
                for side, code in enumerate(MANUAL, 101):
                    count = np.count_nonzero(data[name] == side)
                    if count not in (0, 12):
                        raise ValueError("Changed selection volume")
                    sides.append(side_containment(data[name], grid, truth, manual.affine,
                                                  np.eye(4), side=side, code=code))
                measurements[name] = sides
            if [measurements[k] for k in ("000", "111")] != old["20"]["qsm"]:
                raise ValueError("Changed original endpoint")
            rows.append(measurements)
    seal(out / "geometry_records.json", rows)
    seal(out / "geometry.json", geometry_summary(rows, planned=100))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "previous"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
