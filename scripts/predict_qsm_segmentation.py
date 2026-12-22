"""Freeze QSM segmentation and projected selections before opening evaluation labels."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import normalized_patch
from pie.imaging.nigral_rank import ranked_posterior, soft_prediction
from pie.imaging.nigral_reference import sample_count
from pie.imaging.nigral_transfer import resample_registered_t1, study_student
from pie.imaging.qsm_segmentation import fit_boundary, project_qsm, segment_qsm
from prepare_nigral_shift import checked_choices, original, verified
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_ahead_nigra import source as ahead_source
from validate_individual_nigra import cases, digest, read
from validate_musus import source as musus_source
from validate_nigral_rank import choices, SCALES, trained

DEVELOPMENT = "ce3a0f122a2337dd232042d1809ff65926966eaa93d28a1044cf035a15f7b85a"
STUDENT = "3c107834db88601f21fea534c1a93fcda8f7942fbeea9266f8b2d8aabfdececf"


def fit_models(out, previous):
    locks = verified(out, "development", DEVELOPMENT)
    data = original(out / "boundary.npz", locks["digest"])
    return trained(previous), fit_boundary(data["x"], data["y"], data["weights"])


def project(result, soft, affine, grid, shape):
    args = (affine, shape, grid, np.eye(4))
    new, full, _ = project_qsm(result, *args)
    other, _ = ranked_posterior(result.labels, *args, soft=soft, qsm_rank=result.voxel_score)
    if not np.array_equal(full, other["full"]):
        raise ValueError("New candidate pools disagree")
    count = sample_count(grid, 96.)
    for side in (101, 102):
        for roi in (other["assisted"], new):
            expected = count if np.sum(full == side) >= count else 0
            if np.sum(roi == side) != expected or np.any(full[roi == side] != side):
                raise ValueError("Selection violated volume or side")
    return full, other["assisted"], new


def freeze(path, models, patches, affine, old, expected=None):
    student, voxel, boundary = models
    hard, soft = soft_prediction(student, patches[0])
    if expected is not None and not np.array_equal(hard, expected):
        raise ValueError("Changed original T1 prediction")
    result = segment_qsm(*patches, voxel_model=voxel, boundary_model=boundary)
    base = choices(hard, affine, soft, result.voxel_score)
    if not all(np.array_equal(v, old[k]) for k, v in base.items()):
        raise ValueError("Original sampling decisions differ")
    data = dict(t1=hard, labels=result.labels, affine=affine, transform=old.get("transform", np.eye(4)))
    issues = {}
    for mm in SCALES:
        for j in range(2):
            prefix = f"{mm}_{j}_"
            grid = old[prefix+"grid"]
            previous = old[prefix+"assisted"]
            data[prefix+"grid"] = grid
            data[prefix+"prior"] = previous
            try:
                outputs = project(result, soft, affine, grid, previous.shape)
            except ValueError as error:
                # A missing anatomical side is a bilateral failure, never a T1 fallback.
                if str(error) not in ("Missing predicted side", "Empty posterior side",
                                      "Missing or ambiguous posterior voxels"):
                    raise
                issues[prefix] = str(error)
                outputs = [np.zeros_like(previous) for _ in range(3)]
            for key, value in zip(("full", "mask_only", "qsm"), outputs, strict=True):
                data[prefix+key] = value
    return dict(digest=store(path, data), issues=issues)


def run(out, source, student, prior, previous):
    import torch

    torch.set_num_threads(1)
    folder = out / "frozen"
    folder.mkdir(exist_ok=True)
    state = load_student(student, WEIGHTS)
    net, ref = study_student(state)
    models = (net, *fit_models(out, previous))
    print("Fitted both models", flush=True)
    ruijin, ahead, musus = checked_choices(previous)
    files = cases(source, "val")
    masks = original(student / "student-predictions.npz", STUDENT)
    if (masks["keys"].tolist() != [key for _, key in files]
            or set(state["ids"]).intersection(key.split("/")[1] for _, key in files)):
        raise ValueError("Wrong validation cases")
    records = {"ruijin": [], "ahead": [], "development": DEVELOPMENT}
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock) in enumerate(zip(files, ruijin, strict=True)):
            old = original(previous / "choices" / f"{i}.npz", lock)
            affine = old["affine"]
            if not np.array_equal(affine, masks["affines"][i]):
                raise ValueError("Different source affine")
            patches = [normalized_patch(read(archive, key, c), affine) for c in ("T1", "QSM")]
            row = freeze(folder / f"{i}.npz", models, patches, affine, old, masks["masks"][i])
            records["ruijin"].append(row)
            if (i+1) % 10 == 0:
                print("Frozen", i+1, flush=True)

    def aligned(image, transform):
        return normalized_patch(resample_registered_t1(ref, image, transform), ref.affine)

    if len(ahead) != 3:
        raise ValueError("Wrong transfer roster")
    for i, lock in enumerate(ahead, 1):
        old = original(previous / "ahead" / f"{i}.npz", lock)
        patches = []
        for use_qsm in (False, True):
            with ahead_source(prior / "ahead", i, qsm=use_qsm) as (im,):
                patches.append(aligned(im, old["transform"]))
        records["ahead"].append(freeze(folder / f"ahead{i}.npz", models, patches, ref.affine, old))
    old = original(previous / "musus.npz", musus["digest"])
    images = [nib.load(musus_source(previous, f"atlas/{k}.nii.gz")) for k in ("t1", "qsm")]
    patches = [aligned(im, old["transform"]) for im in images]
    records["musus"] = freeze(folder / "musus.npz", models, patches, ref.affine, old)
    seal(out / "frozen.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "student", "prior", "previous"):
        p.add_argument(name, type=Path)
    p.add_argument("--academic-research", action="store_true")
    args = p.parse_args()
    if not args.academic_research:
        p.error("MuSus-100 requires noncommercial research use")
    run(args.out, args.source, args.student, args.prior, args.previous)
