"""Rebuild the original posterior samples and retain rejected coordinates for auditing."""
import argparse
import gc
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from collect_water_baselines import collect
from extract_freewater_support import WEIGHTS
from pie.imaging.dwi_support import extract_brain, map_brain
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.nigral_sampling import b0_to_source, project_posterior
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from prepare_paired_dwi import signature
from prepare_water_anatomy import shared_t1
from prepare_water_sources import store
from train_nigral_transfer import load_student

ORIGINAL = "a525d0d76c75fa44af2cf974ee0abf391356c9c474f75c66e8040977d3598bd1"
PLACEMENT = "5e4433899bc09b4b20e68317abceaf1b16e1c1d83db915e102463db039c0d5d5"


def checked(path, expected):
    if signature(path) != expected:
        raise ValueError("Unexpected input manifest " + path.name)
    return json.loads(path.read_bytes())


def prepare(out, previous, baseline, student, fsl):
    import torch

    torch.set_num_threads(1)
    directory = out / "support"
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    locked = checked(previous / "prepared_baseline.json", ORIGINAL)
    prior = checked(previous / "placement_records.json", PLACEMENT)
    paths = shared_t1(previous, baseline, collect(baseline, 1))
    model, template = study_student(load_student(student, WEIGHTS))
    records = []
    for i in range(0, 14, 2):
        path = paths[i]
        if path is None:
            if prior[i:i+2] != [None, None]:
                raise ValueError("Missing structural image")
            records.extend([None, None])
            continue
        if signature(path) != locked[i]["qc"]["t1"]:
            raise ValueError("Unexpected structural image")
        anatomy = nib.load(path)
        structural = extract_brain(anatomy, fsl, structural=True, scratch=out)
        patch, reg, _ = aligned_prediction(model, template, anatomy)
        for j in (i, i+1):
            file = previous / "baseline" / f"{j}.npz"
            if signature(file) != locked[j]["digest"]:
                raise ValueError("Changed prior visit")
            with np.load(file, allow_pickle=False) as inputs:
                image = nib.Nifti1Image(inputs["mean"], inputs["affine"])
                _, tx = rigid_alignment(image, anatomy)
                labels, qc = project_posterior(patch, template.affine, image.shape, image.affine,
                                               b0_to_source(reg, tx))
                if (not np.allclose(qc["centers"], prior[j]["original"]["centers"], atol=1.e-8, rtol=0)
                        or "coords" in inputs and not np.array_equal(np.argwhere(labels), inputs["coords"])):
                    raise ValueError("Original posterior locations did not reproduce")
                reference = map_brain(structural, anatomy, image, tx)
                digest = store(directory / f"{j}.npz", dict(labels=labels, reference=reference, tx=tx))
                records.append(digest)
                print(j+1, "of 14", flush=True)
        del structural
        gc.collect()
    seal(out / "support.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "baseline", "student", "fsl"):
        p.add_argument(key, type=Path)
    prepare(**vars(p.parse_args()))
