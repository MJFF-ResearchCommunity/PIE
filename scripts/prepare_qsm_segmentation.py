"""Generate subject-held-out spatial training features for two-contrast segmentation."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import CROP, normalized_patch, require_grid
from pie.imaging.nigral_rank import training_sample
from pie.imaging.nigral_sampling import MANUAL
from pie.imaging.qsm_segmentation import cross_fitted_samples
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_individual_nigra import cases, digest, independent_training, read

TRAINING = "10fd2f5bb8b35d9416b31bce9ce08bd0a61da8c7baa6cd3ed68b311d6bc90691"


def run(out, source, student, previous):
    out.mkdir(exist_ok=True, parents=True)
    if digest(previous / "training.json") != TRAINING:
        raise ValueError("Wrong development sample manifest")
    lock = json.loads((previous / "training.json").read_bytes())
    path = previous / "training.npz"
    if digest(path) != lock["digest"]:
        raise ValueError("Development input changed")
    with np.load(path, allow_pickle=False) as data:
        x = data["x"].reshape(195, 1280, 17)
        y = data["y"].reshape(195, 1280)
    val = cases(source, "val")
    train = independent_training(cases(source, "train"), val)
    ids = [k.split("/")[1] for _, k in train]
    if (len(set(ids)) != 195 or ids != load_student(student, WEIGHTS)["ids"]
            or set(ids).intersection(k.split("/")[1] for _, k in val)):
        raise ValueError("Changed or overlapping training roster")
    # Rebuild the exact original rows before using their case boundaries.
    rng = np.random.default_rng(20261221)
    cache = []
    with ZipFile(train[0][0]) as archive:
        for i, (_, key) in enumerate(train):
            image = read(archive, key, "QSM_mask")
            require_grid(image)
            truth = np.isin(image.dataobj[CROP], MANUAL)
            t1, qsm = [normalized_patch(read(archive, key, c), image.affine) for c in ("T1", "QSM")]
            a, b = training_sample(t1, qsm, truth, rng)
            if not np.array_equal(a, x[i]) or not np.array_equal(b, y[i]):
                raise ValueError("Voxel samples do not match case order")
            cache.append((t1, qsm, truth))
            if (i+1) % 25 == 0 or i == 194:
                print("Verified", i+1, flush=True)
    rows = {}
    for index, batch in cross_fitted_samples(x, y, cache.__getitem__):
        rows[index] = batch
        if len(rows) % 39 == 0:
            print("Cross-fitted", len(rows), flush=True)
    del cache
    features, labels, weights = [np.concatenate(a) for a in zip(*(rows[k] for k in range(195)))]
    value = store(out / "boundary.npz", dict(x=features, y=labels, weights=weights))
    seal(out / "development.json", dict(cases=195, folds=5, rows=len(labels), columns=features.shape[1],
                                        positives=int(labels.sum()), digest=value, first_stage=TRAINING))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "student", "previous"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
