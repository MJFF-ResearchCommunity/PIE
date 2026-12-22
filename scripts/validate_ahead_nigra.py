"""Run the blinded whole-nigra evaluation on the three Alkemade et al. examples."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from external_imaging_inputs import retrieve
from extract_freewater_support import WEIGHTS
from pie.imaging.nigral_manual import paired_manual_sides, summarize_containment
from pie.imaging.nigral_transfer import study_student
from prepare_paired_dwi import signature
from train_nigral_transfer import load_student
from validate_manual_templates import score_anatomy, select_anatomy

# Original CC BY 4.0 release, https://doi.org/10.21942/uva.14216504.v2
ARCHIVES = {
    1: (26822651, 74059102, "ec903354446453519d421a00c99dea41"),
    2: (26822648, 97668154, "0b18c6c8f9b399466241f88d60818e57"),
    3: (26822645, 87564903, "a16a15df801e2ca1e0943e08142dd05a"),
}


@contextmanager
def source(folder, number, *, labels=False, qsm=False):
    """Read the named contrast or two original masks without extracting paths."""
    code, size, md5 = ARCHIVES[number]
    archive = folder / f"sub-{number}.tar.gz"
    retrieve((f"https://ndownloader.figshare.com/files/{code}", archive, size, md5, None))
    prefix = f"sub-{number}/ses-1/"
    head = f"sub-{number}_ses-1_acq-wb_"
    if labels:
        names = [prefix+"derivatives/"+head+f"mask-sn_hem-{side}.nii.gz" for side in ("l", "r")]
    else:
        contrast = "qsm" if qsm else "t1w"
        names = [prefix+"anat/wb/bet/"+head+f"mod-{contrast}_orient-std_brain.nii.gz"]
    with TemporaryDirectory(dir=folder) as tmp:
        paths = {}
        with tarfile.open(archive, "r|gz") as contents:
            for item in contents:
                if item.name not in names:
                    continue
                if not item.isfile() or item.name in paths or not 0 < item.size <= size:
                    raise ValueError("Unexpected or duplicate AHEAD source")
                path = Path(tmp) / f"image-{len(paths)}.nii.gz"
                with contents.extractfile(item) as raw, path.open("xb") as dst:
                    shutil.copyfileobj(raw, dst)
                paths[item.name] = path
        if set(paths) != set(names):
            raise ValueError("Missing required contrast or annotation")
        images = [nib.load(paths[name]) for name in names]
        if any(im.ndim != 3 or im.header.get_xyzt_units()[0] not in ("unknown", "mm") for im in images):
            raise ValueError("Unexpected geometry in anatomical release")
        yield images


def select(folder, number, model, reference):
    with source(folder, number) as (image,):
        data = dict(shape=np.asarray(image.shape), affine=image.affine)
        return select_anatomy(folder, str(number), image, data, model, reference)


def evaluate(folder, number, record):
    path = folder / f"{number}.npz"
    if signature(path) != record["digest"]:
        raise ValueError("Changed individual prediction")
    with np.load(path, allow_pickle=False) as bundle:
        data = {key: bundle[key] for key in bundle.files}
    try:
        with source(folder, number, labels=True) as (left, right):
            truth, stats = paired_manual_sides(left, right, reference_shape=data["shape"],
                                               reference_affine=data["affine"])
            return score_anatomy(record, data, truth, stats, left.affine)
    except ValueError as exc:
        print("Manual check failed", str(exc)[:120], flush=True)
        return dict(issue="reference")


def check_headers(out, records):
    """Secondary comparison after a failed exact-grid test, retaining all cases."""
    from pie.imaging.nigral_manual import manual_header_views

    if signature(out / "ahead_predictions.json") != "0b9c3675b2500353421a1a1b76965682e2e3b69f4cfa5888b4e1c1669d10bc7c":
        raise ValueError("Expected original frozen Amsterdam predictions")
    if signature(out / "ahead.json") != "ca4192e5b1c0c26798c3c3d295d5eb2cd33fc667bba1066d6c04b44ca224581c":
        raise ValueError("Expected initial strict-grid report")
    folder = out / "ahead"
    names = ("sform", "qform", "index")
    results = {name: [] for name in names}
    for number, record in zip(ARCHIVES, records, strict=True):
        path = folder / f"{number}.npz"
        if signature(path) != record["digest"]:
            raise ValueError("Prediction changed before header check")
        with np.load(path, allow_pickle=False) as bundle:
            data = {key: bundle[key] for key in bundle.files}
        try:
            with (source(folder, number) as (image,), source(folder, number, qsm=True) as (qsm,),
                  source(folder, number, labels=True) as (left, right)):
                if tuple(data["shape"]) != image.shape or not np.array_equal(data["affine"], image.affine):
                    raise ValueError("Anatomy changed after selection")
                truth, views = manual_header_views(image, qsm, left, right)
            complete = {}
            for key, view in views.items():
                case = score_anatomy(record, data, truth, view["stats"], view["affine"])
                complete[key] = dict(case, max_corner_mm=view["max_corner_mm"])
            del truth
        except ValueError as exc:
            print("Header evaluation failed", str(exc)[:120], flush=True)
            complete = {name: dict(issue="reference") for name in names}
        for key in names:
            results[key].append(complete[key])
    summary = dict(planned=len(ARCHIVES), interpretations={}, passing_all={})
    for key, rows in results.items():
        stats = summarize_containment(rows, planned=len(ARCHIVES))
        stats["max_corner_mm"] = max((r["max_corner_mm"] for r in rows if "max_corner_mm" in r), default=None)
        summary["interpretations"][key] = stats
    for mm in ("2.0", "2.5"):
        summary["passing_all"][mm] = {}
        for method in ("full", "fixed", "core"):
            count = sum(all(not c["issue"] and c["grid"][mm][method]["passed"] for c in group)
                        for group in zip(*results.values(), strict=True))
            summary["passing_all"][mm][method] = count
    seal(out / "headers_records.json", results)
    seal(out / "headers.json", summary)


def run(out, student, replay=False, headers=False):
    folder = out / "ahead"
    folder.mkdir(exist_ok=True)
    source_path = out / "ahead_predictions.json"
    if headers:
        return check_headers(out, json.loads(source_path.read_bytes()))
    if not replay:
        import torch

        torch.set_num_threads(1)
        model, reference = study_student(load_student(student, WEIGHTS))
        records = []
        for number in ARCHIVES:
            try:
                record = select(folder, number, model, reference)
            except (ValueError, RuntimeError) as exc:
                print("Anatomical input failed", str(exc)[:120], flush=True)
                record = dict(issue="anatomy")
            records.append(record)
        seal(source_path, records)
    records = json.loads(source_path.read_bytes())
    cases = [evaluate(folder, i, r) if "digest" in r else r
             for i, r in zip(ARCHIVES, records, strict=True)]
    seal(out / "ahead_records.json", cases)
    seal(out / "ahead.json", summarize_containment(cases, planned=len(ARCHIVES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--headers", action="store_true", help="Score only the registered header sensitivity")
    run(**vars(parser.parse_args()))
