"""Freeze translated samples on the original Ruijin, Amsterdam and MuSus grids."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import normalized_patch
from pie.imaging.nigral_rank import soft_prediction, susceptibility_rank
from pie.imaging.nigral_recenter import recenter_bilateral
from pie.imaging.nigral_transfer import resample_registered_t1, study_student
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_ahead_nigra import source as ahead_source
from validate_individual_nigra import cases, digest, read
from validate_musus import source as musus_source
from validate_nigral_rank import choices, trained


def verified(root, key, checksum):
    path = root / (key + ".json")
    if digest(path) != checksum:
        raise ValueError("Changed original choices or outcomes")
    return json.loads(path.read_bytes())


def original(path, checksum):
    if digest(path) != checksum:
        raise ValueError("Different frozen selection")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def checked_choices(root):
    return (verified(root, "choices", "fa2bbeb6bfe113b7a95ce935abb207debd5fa3b8695a15014f4cf9e6e16c6a7c"),
            verified(root, "ahead_choices", "282626463621151ee5ddca7f4a25154669ec4c1d145a7e907296903fae143593"),
            verified(root, "musus_selection", "6da05b65b331b80ac7af455e68a03fd492cf8dad7ec577dd0a65e241a936b4d7"))


def shift(model, ranker, patches, affine, previous, path):
    hard, soft = soft_prediction(model, patches[0])
    score = susceptibility_rank(ranker, *patches)
    old = choices(hard, affine, soft, score)
    if not all(np.array_equal(old[k], previous[k]) for k in old):
        raise ValueError("Old anatomical choices differ")
    moved, updated, report = recenter_bilateral(hard, soft, score, affine)
    revised = choices(moved, affine, updated, score)
    data = {key: value for key, value in revised.items() if key.endswith("_assisted")}
    for key, value in revised.items():
        if key.endswith("_grid") and not np.array_equal(value, previous[key]):
            raise ValueError("The physical grid must not follow the translation")
    return dict(report, digest=store(path, data))


def run(out, source, student, prior):
    import torch

    torch.set_num_threads(1)
    folder = out / "moved"
    folder.mkdir(exist_ok=True)
    model, ref = study_student(load_student(student, WEIGHTS))
    ranker = trained(out)
    ruijin, ahead, musus = checked_choices(out)
    files = cases(source, "val")
    records = {"ruijin": [], "ahead": []}
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock) in enumerate(zip(files, ruijin, strict=True)):
            prev = original(out / "choices" / f"{i}.npz", lock)
            patches = [normalized_patch(read(archive, key, c), prev["affine"]) for c in ("T1", "QSM")]
            record = shift(model, ranker, patches, prev["affine"], prev, folder / f"{i}.npz")
            records["ruijin"].append(record)
            if (i+1) % 10 == 0:
                print("Prepared", i+1, flush=True)

    def aligned(image, transform):
        return normalized_patch(resample_registered_t1(ref, image, transform), ref.affine)

    for i, lock in enumerate(ahead, 1):
        prev = original(out / "ahead" / f"{i}.npz", lock)
        patches = []
        for use_qsm in (False, True):
            with ahead_source(prior / "ahead", i, qsm=use_qsm) as (im,):
                patches.append(aligned(im, prev["transform"]))
        record = shift(model, ranker, patches, ref.affine, prev, folder / f"ahead{i}.npz")
        records["ahead"].append(record)
    prev = original(out / "musus.npz", musus["digest"])
    images = [nib.load(musus_source(out, f"atlas/{k}.nii.gz")) for k in ("t1", "qsm")]
    patches = [aligned(image, prev["transform"]) for image in images]
    records["musus"] = shift(model, ranker, patches, ref.affine, prev, folder / "musus.npz")
    seal(out / "translated.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "student", "prior"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--academic-research", action="store_true")
    args = parser.parse_args()
    if not args.academic_research:
        parser.error("MuSus-100 is licensed for noncommercial research only")
    run(args.out, args.source, args.student, args.prior)
