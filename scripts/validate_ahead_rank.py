"""Reevaluate fixed posterior candidates on the three previously measured 7 T anatomies."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import normalized_patch
from pie.imaging.nigral_manual import manual_header_views
from pie.imaging.nigral_rank import soft_prediction, susceptibility_rank
from pie.imaging.nigral_transfer import resample_registered_t1, study_student
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_ahead_nigra import source
from validate_individual_nigra import digest
from validate_nigral_rank import choices, evaluate, trained, SCALES, METHODS

VIEWS = ("sform", "qform", "index")


def freeze(out, prior, student):
    import torch

    torch.set_num_threads(1)
    model, ref = study_student(load_student(student, WEIGHTS))
    ranker = trained(out)
    folder = prior / "ahead"
    path = prior / "ahead_predictions.json"
    if digest(path) != "0b9c3675b2500353421a1a1b76965682e2e3b69f4cfa5888b4e1c1669d10bc7c":
        raise ValueError("Different registration records")
    records = json.loads(path.read_bytes())
    target = out / "ahead"
    target.mkdir(exist_ok=True)
    locks = []
    for i, record in enumerate(records, 1):
        archive = folder / f"{i}.npz"
        if digest(archive) != record["digest"]:
            raise ValueError("Changed original sampling")
        with np.load(archive, allow_pickle=False) as arrays:
            tx = arrays["transform"]
            patches = []
            for use_qsm in (False, True):
                with source(folder, i, qsm=use_qsm) as (im,):
                    if tuple(im.shape) != tuple(arrays["shape"]) or not np.allclose(
                            im.affine, arrays["affine"], atol=.0001, rtol=0):
                        raise ValueError("Anatomical contrasts are not aligned")
                    aligned = resample_registered_t1(ref, im, tx)
                    patches.append(normalized_patch(aligned, ref.affine))
                    del aligned
            hard, soft = soft_prediction(model, patches[0])
            score = susceptibility_rank(ranker, *patches)
            data = choices(hard, ref.affine, soft, score)
            for key, value in data.items():
                if key.endswith(("_grid", "_full", "_core")) and not np.array_equal(value, arrays[key]):
                    raise ValueError("Baseline changed in transfer")
            data["transform"] = tx
            locks.append(store(target / f"{i}.npz", data))
    seal(out / "ahead_choices.json", locks)


def report(rows):
    if len(rows) != 3:
        raise ValueError("All scheduled cases required")
    result = {}
    for mm in SCALES:
        result[mm] = {}
        for key in METHODS:
            observations = np.array([[r[view][mm][key] for view in VIEWS] for r in rows], float)
            if observations.shape != (3, 3, 2, 2):
                raise ValueError("Missing reader position")
            worst = observations.min(axis=(2, 3))
            robust = worst.min(1)
            result[mm][key] = dict(passed=int((robust >= .75).sum()),
                                    by_header=dict(zip(VIEWS, (worst >= .75).sum(0).tolist())),
                                    worst=float(robust.min()) if np.isfinite(robust).all() else None,
                                    complete=int(np.isfinite(robust).sum()))
    return result


def assess(out, prior):
    old = prior / "headers_records.json"
    if digest(old) != "779f070e644749a6e7d4799c4d73db3ee68565557da7d155753b317b097a1f80":
        raise ValueError("Different baseline reference")
    controls = json.loads(old.read_bytes())
    rows = []
    folder = prior / "ahead"
    for i, lock in enumerate(json.loads((out / "ahead_choices.json").read_bytes()), 1):
        path = out / "ahead" / f"{i}.npz"
        if digest(path) != lock:
            raise ValueError("Changed prediction")
        with (source(folder, i) as (t1,), source(folder, i, qsm=True) as (qsm,),
              source(folder, i, labels=True) as (left, right)):
            truth, views = manual_header_views(t1, qsm, left, right)
        row = {}
        with np.load(path, allow_pickle=False) as data:
            for key in VIEWS:
                values = evaluate(data, truth, views[key]["affine"], data["transform"], (1, 2))
                for mm, size in SCALES.items():
                    previous = controls[key][i-1]["grid"][str(size)]["core"]
                    if values[mm]["core"] != [p["containment"] for p in previous["positions"]]:
                        raise ValueError("Changed previous containment")
                row[key] = values
        rows.append(row)
    seal(out / "ahead_records.json", rows)
    seal(out / "ahead.json", report(rows))


def run(out, prior, student, replay=False):
    if not replay:
        freeze(out, prior, student)
    assess(out, prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "student"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
