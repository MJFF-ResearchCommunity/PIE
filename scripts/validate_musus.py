"""Test fixed QSM-assisted placement on He et al.'s MuSus-100 anatomical atlas."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import WEIGHTS
from pie.imaging.individual_nigra import normalized_patch
from pie.imaging.nigral_manual import manual_sides
from pie.imaging.nigral_rank import soft_prediction, susceptibility_rank
from pie.imaging.nigral_transfer import aligned_prediction, resample_registered_t1, study_student
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_individual_nigra import digest
from validate_nigral_rank import choices, evaluate, trained

REVISION = "e564cdb9a61df41ee08086d77c1049588eaa8b6d"
BASE = f"https://raw.githubusercontent.com/SMILE-Lab-ShanghaiTech/MuSus-100_Atlas/{REVISION}/"
FILES = {
    "atlas/qsm.nii.gz": (6533297, "07d1e8613be07bd50890f3b4cd1621834d7df077"),
    "atlas/t1.nii.gz": (7282836, "3b1af5e0ef2a43b57286b905d39a25213f5b9a8c"),
    "label/DBN.nii.gz": (27245, "9b9755318b0acbf633ca3fff344f92c1ce43ddcc"),
    "label/DBN.txt": (1941, "3a82965c2e024fb12a9dbd1cc421bea38f8e3766"),
}


def source(out, name):
    size, blob = FILES[name]
    path = out / "musus" / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(BASE+name, timeout=60) as response:
            raw = response.read(size+1)
    identifier = hashlib.sha1(f"blob {size}\0".encode()+raw).hexdigest()
    if len(raw) != size or identifier != blob:
        raise ValueError("Atlas file changed")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return path


def prepare(out, student):
    import torch

    torch.set_num_threads(1)
    model, ref = study_student(load_student(student, WEIGHTS))
    t1, qsm = [nib.load(source(out, f"atlas/{k}.nii.gz")) for k in ("t1", "qsm")]
    if (t1.shape != qsm.shape or t1.ndim != 3 or not np.allclose(t1.affine, qsm.affine, atol=.0001, rtol=0)
            or any(x.header.get_xyzt_units()[0] not in ("unknown", "mm") for x in (t1, qsm))):
        return dict(issue="grid")
    ranker = trained(out)
    try:
        patch, tx, similarity = aligned_prediction(model, ref, t1)
        images = [normalized_patch(resample_registered_t1(ref, x, tx), ref.affine) for x in (t1, qsm)]
        hard, soft = soft_prediction(model, images[0])
        if not np.array_equal(patch, hard):
            raise ValueError("Selection mismatch")
        bundle = choices(hard, ref.affine, soft, susceptibility_rank(ranker, *images))
    except (ValueError, RuntimeError) as exc:
        print("Selection failed", str(exc)[:120], flush=True)
        return dict(issue="selection")
    bundle.update(transform=tx, affine=t1.affine, shape=t1.shape)
    return dict(issue="", similarity=similarity, digest=store(out / "musus.npz", bundle))


def reference(out, data):
    labels = source(out, "label/DBN.txt").read_text()
    for number, prefix in enumerate(("R-SNc", "L-SNc", "R-SNr", "L-SNr"), 161):
        if not re.search(r'^\s*'+str(number)+r'\s+.*"'+prefix, labels, re.M):
            raise ValueError("Changed MuSus label dictionary")
    manual = nib.load(source(out, "label/DBN.nii.gz"))
    if (manual.header.get_xyzt_units()[0] not in ("mm", "unknown")
            or manual.shape != tuple(data["shape"])
            or not np.allclose(manual.affine, data["affine"], atol=.0001, rtol=0)):
        raise ValueError("Reference geometry differs")
    raw = np.asanyarray(manual.dataobj)
    if (not np.isfinite(raw).all() or not np.array_equal(raw, np.rint(raw))
            or any(not np.any(raw == k) for k in range(161, 165))):
        raise ValueError("Invalid manual labels")
    merged = np.isin(raw, (162, 164)).astype(np.uint8) + 2*np.isin(raw, (161, 163)).astype(np.uint8)
    volume = nib.Nifti1Image(merged, manual.affine)
    truth, stats = manual_sides(volume, left=1, right=2, reference_shape=data["shape"],
                                reference_affine=data["affine"])
    return truth, manual.affine, stats


def run(out, student, replay=False):
    path = out / "musus_selection.json"
    if not replay:
        seal(path, prepare(out, student))
    record = json.loads(path.read_bytes())
    report = dict(issue=record["issue"], grid={})
    if not record["issue"]:
        if digest(out / "musus.npz") != record["digest"]:
            raise ValueError("Changed predictions")
        report["similarity"] = record["similarity"]
        with np.load(out / "musus.npz", allow_pickle=False) as data:
            try:
                truth, grid, stats = reference(out, data)
            except ValueError as exc:
                print("Annotation failed", str(exc)[:120], flush=True)
                report["issue"] = "reference"
            else:
                scores = evaluate(data, truth, grid, data["transform"], (1, 2))
                report["manual_mm3"] = stats["volumes"]
                for mm, methods in scores.items():
                    report["grid"][mm] = {}
                    for key, values in methods.items():
                        arr = np.asarray(values, float)
                        lowest = float(arr.min()) if np.isfinite(arr).all() else None
                        report["grid"][mm][key] = dict(positions=values, worst=lowest,
                                                       passed=bool(lowest is not None and lowest >= .75))
    seal(out / "musus.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("student", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--academic-research", action="store_true",
                   help="Use only for noncommercial research under MuSus-100 terms")
    args = p.parse_args()
    if not args.academic_research:
        p.error("Research-only source. Check MuSus-100 terms before use.")
    run(args.out, args.student, replay=args.replay)
