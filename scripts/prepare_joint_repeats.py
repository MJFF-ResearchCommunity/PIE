"""Reconstruct and lock single-visit inputs before fitting any regional fractions."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from align_nigral_transfer import corrected
from collect_icv_repeats import seal
from nigral_transfer_inputs import extension, inventory, t1_key
from pie.imaging.diffusion_repeats import check_gradients, signal_reader
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_repeats import assess_support
from pie.imaging.nigral_sampling import b0_to_source, project_posterior, verify_mm_grid
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from pie.imaging.posterior_map import posterior_map
from pie.imaging.regional_signal import UnresolvedRegion
from pie.imaging.robust_water import water_design
from pie.imaging.water_diagnostics import reference_level, signal_profile
from prepare_later_dwi import roster, structural_key
from prepare_nigral_support import checked
from prepare_paired_dwi import records, signature
from prepare_water_sources import store
from replication_inputs import tag
from train_nigral_transfer import load_student
from validate_nigral_transfer import read_control, verify_controls

CHECKPOINT = "4452f83716649b12e12c4e5743427f6e3f6811959cc4817e57f46bb86adc52b8"
PLAN = "49eb5d59d5fc279fb806673d2e15440013d3ff7266d3a62e174787e919936bc7"
PANELS = {"later": 14, "scanner": 40}


def verify_file(root, key, files):
    path = root / key
    size, digest = files[key]
    if path.stat().st_size != size or tag(path.read_bytes(), "-" in digest) != digest:
        raise ValueError("Unverified source object")
    return path


def lock(folder, j, image, b, v, echo, patch, affine, mapping, covered, source, t1, subset=None):
    keep = water_design(b, v)[0]
    if not keep.all() or not 0 < echo <= .5:
        raise ValueError("Unexpected gradient range or echo time")
    data = dict(b=b, v=v, echo=echo*1000, patch=patch, source_grid=affine, to_source=mapping,
                grid=image.affine, shape=image.shape[:3], covered=covered)
    read = signal_reader(image)
    for side in (0, 1):
        try:
            prior = posterior_map(patch, affine, side, mapping)
            idx = prior.voxels(image.affine, image.shape[:3])
        except UnresolvedRegion as exc:
            data[f"failure{side}"] = str(exc)
        else:
            data[f"indices{side}"] = idx
            data[f"signal{side}"] = read(tuple(idx.T))[:, slice(None) if subset is None else subset]
    digest = store(folder / f"{j}.npz", data)
    print("Locked", folder.name, j+1, flush=True)
    return dict(digest=digest, mapping=mapping.tolist(), source=source, t1=t1, echo=echo*1000)


def later(out, student, root, baseline, anatomy):
    import json

    files, visits, _ = roster(baseline)
    items = checked(root / "later_sources.json", "fe3e4d0d3ce926d2a55be1aedeba756027ebf6a1a919a487a53901357d80a754")
    rigid = checked(root / "later_rigid.json", "4d5d7e4bc2545e8a432823e4c4afd077cb962477fa860329e445c7937481e76a")
    samples = checked(root / "later_samples.json", "242841c474b2cc0f94335f2705e46cc7e0ed689b851c2459ddf7f31aee5b6607")
    model, ref = student
    for j, (group, item, record) in enumerate(zip(visits, items, rigid, strict=True)):
        key = group[0]
        name = structural_key(key.split("/")[1], files)
        t1 = (anatomy if (anatomy / name).exists() else root) / name
        if item["structural"] != signature(t1):
            raise ValueError("Incorrect T1")
        if j % 2 == 0:
            patch, reg, _ = aligned_prediction(model, ref, nib.load(t1))
        elif item["structural"] != items[j-1]["structural"]:
            raise ValueError("Shared structural scan differs")
        path = root / key
        schedule = np.loadtxt(verify_file(root, key[:-4]+".bval", files))
        echo = json.loads(verify_file(root, key[:-4]+".json", files).read_bytes())["EchoTime"]
        folder = root / "rigid" / str(j)
        info = checked(folder / "record.json", record)
        saved = root / "later" / f"{j}.npz"
        if (signature(path) != info["inputs"]["source"] or item["source"] != info["inputs"]["source"]
                or signature(folder / "processed.nii") != info["image"]
                or signature(folder / "directions.txt") != info["vectors"]
                or signature(saved) != samples[j]["digest"]):
            raise ValueError("Changed registered scan")
        image = nib.load(folder / "processed.nii")
        vectors = np.loadtxt(folder / "directions.txt")
        idx = np.flatnonzero(schedule != 250)
        b, v = check_gradients(image.shape, schedule[idx], vectors)
        with np.load(saved, allow_pickle=False) as old:
            tx = b0_to_source(reg, old["mapping"])
            labels, _ = project_posterior(patch, ref.affine, image.shape[:3], image.affine, tx)
            if (not np.array_equal(labels, old["labels"]) or not np.array_equal(image.affine, old["affine"])
                    or not np.array_equal(schedule, old["schedule"]) or not np.array_equal(idx, old["idx"])
                    or not np.array_equal(v, old["vectors"]) or image.header.get_xyzt_units()[0] != "mm"
                    or not np.array_equal(signal_reader(image)(labels > 0), old["y"])):
                raise ValueError("Independent registration or signal order differs")
            masks = {k: old[k] for k in ("baseline", "structural", "original")}
            profile = signal_profile(old["y"], b, reference_level(old["refs"]), low=500, high=1500)
            covered = assess_support(labels, masks, profile)["dual"]
        take = b != 1000
        if not np.array_equal(np.sort(b[take]), np.repeat([0, 500, 1500], [7, 15, 60])):
            raise ValueError("Unexpected repeat table")
        yield lock(out, j, image, b[take], v[:, take], echo, patch, ref.affine, tx, covered,
                   item["source"], item["structural"], take)


def scanner(out, student, root, previous):
    import json

    files = inventory(root, previous)
    scans = records(previous) + extension(root)
    visits = checked(root / "transfer-visits.json", "5a922a9fd0df4fffd1f5fed118f3e8d12427525864fc79d47f0ef787ea279a85")
    verify_controls(root, visits)
    model, ref = student
    for j, (row, visit) in enumerate(zip(scans, visits, strict=True)):
        path = row[2]
        if j % 2 and path.parts[-4] != scans[j-1][2].parts[-4]:
            raise ValueError("Scanner pair crossed subjects")
        control, digest, base = read_control(root, j, row)
        image, b, v, correction = corrected(row)
        if digest != visit["lock"] or correction != control["correction"]:
            raise ValueError("Mismatched correction")
        if not np.array_equal(np.sort(b), np.repeat([0, 1000, 2000], [len(b)-100, 50, 50])):
            raise ValueError("Unexpected scanner gradients")
        t1 = verify_file(root, t1_key(path), files)
        anatomy = nib.load(t1)
        verify_mm_grid(nib.load(path.with_suffix(".nii.gz")), image, base, anatomy, b, v)
        old = visit["individual"]
        patch, reg, _ = aligned_prediction(model, ref, anatomy, ref_to_t1=old["source_to_t1"])
        tx = b0_to_source(reg, control["b0_to_t1"])
        _, qc = project_posterior(patch, ref.affine, base.shape, base.affine, tx,
                                  brain=_b0_brain(np.asarray(base.dataobj)))
        if not np.allclose(qc["centers"], old["centers"], atol=1.e-7, rtol=0):
            raise ValueError("Independent posterior centers differ")
        echo = json.loads(path.with_suffix(".json").read_bytes())["EchoTime"]
        yield lock(out, j, image, b, v, echo, patch, ref.affine, tx, qc["in_brain"] >= .95,
                   signature(path.with_suffix(".nii.gz")), signature(t1))


def validate_visits(rows, panel):
    n = PANELS[panel]
    if (len(rows) != n or len({r["source"] for r in rows}) != n
            or len({r["digest"] for r in rows}) != n
            or len({np.asarray(r["mapping"], float).tobytes() for r in rows}) != n
            or len({r["t1"] for r in rows}) != (n if panel == "scanner" else n//2)
            or any((a["t1"] == b["t1"]) != (panel == "later")
                   for a, b in zip(rows[::2], rows[1::2], strict=True))):
        raise ValueError("Incorrect, duplicated or unpaired repeat inventory")


def run(out, transfer, previous, followup, baseline, anatomy):
    if signature(out / "repeats.md") != PLAN:
        raise ValueError("Repeat plan changed")
    torch.set_num_threads(1)
    student = study_student(load_student(transfer, CHECKPOINT))
    for name, func, paths in (("later", later, (followup, baseline, anatomy)),
                              ("scanner", scanner, (transfer, previous))):
        folder = out / name
        folder.mkdir(exist_ok=True)
        rows = list(func(folder, student, *paths))
        validate_visits(rows, name)
        seal(out / (name+"_inputs.json"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "transfer", "previous", "followup", "baseline", "anatomy"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
