"""Prepare and lock training features from the Ruijin development partition only."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import CROP, normalized_patch, require_grid
from pie.imaging.nigral_rank import training_sample
from pie.imaging.nigral_sampling import MANUAL
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_individual_nigra import cases, independent_training, read


def run(out, source, student):
    train = independent_training(cases(source, "train"), cases(source, "val"))
    state = load_student(student, WEIGHTS)
    if len(train) != 195 or [key.split("/")[1] for _, key in train] != state["ids"]:
        raise ValueError("Changed development panel")
    rng = np.random.default_rng(20261221)
    samples = []
    with ZipFile(train[0][0]) as archive:
        for i, (_, key) in enumerate(train, 1):
            manual = read(archive, key, "QSM_mask")
            require_grid(manual)
            truth = np.isin(manual.dataobj[CROP], MANUAL)
            affine = manual.affine
            del manual
            images = [normalized_patch(read(archive, key, c), affine) for c in ("T1", "QSM")]
            samples.append(training_sample(*images, truth, rng))
            if i % 10 == 0 or i == len(train):
                print("Development", i, flush=True)
    x, y = [np.concatenate(a) for a in zip(*samples)]
    out.mkdir(exist_ok=True, parents=True)
    digest = store(out / "training.npz", dict(x=x, y=y))
    seal(out / "training.json", dict(digest=digest, cases=len(train), rows=len(x), features=x.shape[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "student"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
