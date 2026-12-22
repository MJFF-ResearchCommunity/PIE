"""Independent, left-only technical check against CIT168 reader means."""
import argparse
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import normalized_patch
from pie.imaging.nigral_rank import soft_prediction
from pie.imaging.nigral_rank_metrics import side_containment
from pie.imaging.nigral_transfer import aligned_prediction, resample_registered_t1, study_student
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_individual_nigra import digest
from validate_nigral_rank import choices, SCALES

# Pauli et al., OSF jkzwp, CIT168_Reinf_Learn_v1.1.0
FILES = {
    "CIT168_T1w_700um.nii.gz": ("z9mby", "8458c0e1f923c67c2034e19ca85f966d3372153a763daae1db38ed68b88475e5"),
    "labels.txt": ("6qrcb", "5e00265a7bbbdf242356345e0f6615d84791ada54aa9739539096aab3c1e1b41"),
    "obs-00_label_mean.nii.gz": ("m5k6y", "6cd3b6d6d8cdc443af1a564fb67f9ca418e0a692784e06dad023eed0eff3ab6f"),
    "obs-01_label_mean.nii.gz": ("7aj95", "da40762bb35af5f7a8910f074db2483227ac5ee1e3213f130282bc440ac03ee7"),
    "obs-02_label_mean.nii.gz": ("gwmpr", "7c4c380450fa82e2ac77c9c6cd80239a8cccb0c53bafdae8ee2d3087e5e1c999"),
}


def source(out, name):
    key, checksum = FILES[name]
    folder = out / "cit"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        part = path.with_suffix(".part")
        with urlopen(f"https://osf.io/download/{key}/", timeout=90) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 18)
        if digest(part) != checksum:
            raise ValueError("Unexpected CIT168 download")
        part.replace(path)
    if digest(path) != checksum:
        raise ValueError("Changed CIT168 source")
    return path


def prepare(out, student):
    import torch

    torch.set_num_threads(1)
    model, reference = study_student(load_student(student, WEIGHTS))
    t1 = nib.load(source(out, "CIT168_T1w_700um.nii.gz"))
    if (t1.ndim != 3 or not np.allclose(nib.affines.voxel_sizes(t1.affine), .7, rtol=0, atol=.0001)
            or t1.header.get_xyzt_units()[0] not in ("mm", "unknown")):
        raise ValueError("Changed template grid")
    try:
        patch, transform, similarity = aligned_prediction(model, reference, t1)
        aligned = resample_registered_t1(reference, t1, transform)
        check, soft = soft_prediction(model, normalized_patch(aligned, reference.affine))
        if not np.array_equal(patch, check):
            raise ValueError("Different T1 predictions")
        data = choices(patch, reference.affine, soft)
    except (ValueError, RuntimeError) as exc:
        print("Selection failed", str(exc)[:100], flush=True)
        return dict(issue="selection")
    data.update(transform=transform, shape=t1.shape, affine=t1.affine)
    return dict(issue="", similarity=similarity, digest=store(out / "cit.npz", data))


def reader_union(image, data):
    """Union of mutually exclusive native SNc and SNr frequency channels."""
    if (image.shape != (*data["shape"], 16)
            or not np.allclose(image.affine, data["affine"], rtol=0, atol=.0001)
            or image.header.get_xyzt_units()[0] not in ("mm", "unknown")):
        raise ValueError("Different reader and T1 grids or label count")
    values = np.zeros(image.shape[:3], np.float32)
    for index in (6, 8):
        field = np.asarray(image.dataobj[..., index], np.float32)
        if not np.isfinite(field).all() or field.min() < -1.e-5 or field.max() > 1.00001:
            raise ValueError("Invalid reader averages")
        values += field
        del field
    if values.max() > 1.00001 or values.max() <= 0:
        raise ValueError("Incompatible reader marginals")
    return np.clip(values, 0., 1., out=values)


def score(out, data):
    text = source(out, "labels.txt").read_text()
    names = dict(line.split() for line in text.splitlines() if line.strip())
    if len(names) != 16 or names["6"] != "SNc" or names["8"] != "SNr":
        raise ValueError("Unrecognized annotation order")
    results = {mm: {k: dict(readers=[], volumes=[]) for k in ("core", "soft", "full")} for mm in SCALES}
    for reader in range(3):
        image = nib.load(source(out, f"obs-{reader:02d}_label_mean.nii.gz"))
        values = reader_union(image, data)
        for mm, methods in results.items():
            for key, report in methods.items():
                scores = []
                for pos in (0, 1):
                    prefix = mm+"_"+str(pos)+"_"
                    grid, selection = data[prefix+"grid"], data[prefix+key]
                    voxel = float(abs(np.linalg.det(grid[:3, :3])))
                    if reader == 0:
                        report["volumes"].append(int((selection == 101).sum())*voxel)
                    scores.append(side_containment(selection, grid, values, image.affine,
                                                   data["transform"], side=101))
                report["readers"].append(scores)
        del values
    for methods in results.values():
        for report in methods.values():
            vals = [v for pair in report["readers"] for v in pair]
            worst = None if None in vals else min(vals)
            report.update(worst=worst, passed=bool(worst is not None and worst >= .75
                                                   and min(report["volumes"]) >= 96.-1.e-6))
    return results


def run(out, student, replay=False):
    path = out / "cit_selection.json"
    if not replay:
        seal(path, prepare(out, student))
    record = json.loads(path.read_bytes())
    report = dict(issue=record["issue"], grid={})
    if not record["issue"]:
        if digest(out / "cit.npz") != record["digest"]:
            raise ValueError("Frozen grid changed")
        with np.load(out / "cit.npz", allow_pickle=False) as data:
            report.update(similarity=record["similarity"], grid=score(out, data))
    seal(out / "cit.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("student", type=Path)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
