"""Compare raw phase-axis placements with field-derived coordinate proxies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

from collect_icv_repeats import seal
from external_imaging_inputs import CHECK, fingerprint
from extract_freewater_support import WEIGHTS
from pie.imaging.epi_motion import StaticField
from pie.imaging.nigral_agreement import _median
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.nigral_phase import align_phase, distorted_points, posterior_centers
from pie.imaging.nigral_transfer import aligned_prediction, study_student
from pie.imaging.water_pairs import SEED
from prepare_paired_dwi import signature
from prepare_water_fields import planned
from train_nigral_transfer import load_student


def assess(image, t1, centers, meta, hz):
    raw = nib.Nifti1Image(np.asarray(image.dataobj[..., 0], np.float32), image.affine)
    aligned, original = rigid_alignment(raw, t1)
    candidate, check = align_phase(raw, aligned, original, centers, meta)
    before, after = [apply_affine(np.linalg.inv(tx), centers) for tx in (original, candidate)]
    # The field is used only after both raw-image predictions are fixed.
    field = StaticField.from_hz(hz, image.affine, meta)
    values, _ = field.sample(raw.dataobj)
    _, tx = rigid_alignment(nib.Nifti1Image(values, image.affine), t1)
    undistorted = apply_affine(np.linalg.inv(tx), centers)
    target = distorted_points(field, undistorted)
    return dict(original=float(np.linalg.norm(before-target, axis=1).mean()),
                adjusted=float(np.linalg.norm(after-target, axis=1).mean()),
                displacement=float(np.linalg.norm(target-undistorted, axis=1).mean()), **check)


def person(task):
    import torch

    torch.set_num_threads(1)
    folder, scanner, student, rows, out = task
    model, template = study_student(load_student(student, WEIGHTS))
    t1 = nib.load(folder / "T1_defaced.nii.gz")
    if t1.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Expected original T1 in millimeters")
    try:
        patch, transformation, _ = aligned_prediction(model, template, t1)
        centers = posterior_centers(patch, template.affine, transformation)
    except (ValueError, RuntimeError) as exc:
        return [dict(scanner=scanner, error=str(exc)[:120]) for _ in rows]
    results = []
    for i, row in enumerate(rows, 1):
        dwi = folder / f"DKI{i}_PA.nii.gz"
        field = out / "fields" / f"{row['index']}.npz"
        if signature(dwi) != row["image"] or signature(field) != row["digest"]:
            raise ValueError("Acquisition or field changed")
        im = nib.load(dwi)
        meta = json.loads((folder / f"DKI{i}_PA.json").read_bytes())
        with np.load(field, allow_pickle=False) as a:
            if (not np.array_equal(im.affine, a["affine"]) or meta["PhaseEncodingDirection"] != "j"
                    or meta["TotalReadoutTime"] != float(a["readout"])):
                raise ValueError("Incorrect field geometry")
            try:
                r = assess(im, t1, centers, meta, a["hz"])
            except (ValueError, RuntimeError) as exc:
                r = dict(error=str(exc)[:120])
            results.append(dict(scanner=scanner, **r))
    return results


def report(rows):
    result = {}
    for name in ("all", "Prisma", "Skyra"):
        subset = [r for r in rows if name in ("all", r["scanner"])]
        values = {}
        for k in ("original", "adjusted", "displacement"):
            values[k] = np.array([r.get(k) for r in subset], float).reshape(-1, 2).mean(1)
        values["change"] = values["adjusted"] - values["original"]
        stats = {k: _median(a, SEED) for k, a in values.items()}
        stats["at_limit"] = sum(r.get("at_limit", False) for r in subset)
        stats["failed_visits"] = sum("error" in r for r in subset)
        stats["improved"] = int((values["change"] < 0).sum())
        ci = stats["change"]["ci"]
        stats["target"] = bool(not stats["failed_visits"] and ci and ci[1] < 0)
        result[name] = stats
    return result


def run(out, raw, prior, acquisition, student, jobs):
    fields = out / "fields.json"
    if signature(fields) != "da95ecfe0120c863ad2d969d7c79eef82c412274985d13b7cdc44c56a7f931e6":
        raise ValueError("Unexpected field manifest")
    records = json.loads(fields.read_bytes())
    archive = raw / "BQMinded_data.zip"
    if fingerprint(archive) != CHECK:
        raise ValueError("Changed source archive")
    tasks = []
    with ZipFile(archive) as source:
        for i, (j, scanner, keys) in enumerate(planned(prior, acquisition)):
            pair = records[2*i:2*i+2]
            if [v["index"] for v in pair] != [j, j+1]:
                raise ValueError("Scan order changed")
            folder = raw / "BQMinded_data" / keys[0][0] / scanner
            for filename in ("T1_defaced.nii.gz", "DKI1_PA.json", "DKI2_PA.json"):
                path = folder / filename
                if zlib.crc32(path.read_bytes()) != source.getinfo(path.relative_to(raw).as_posix()).CRC:
                    raise ValueError("Unexpected anatomical input or phase metadata")
            tasks.append((folder, scanner, student, pair, out))
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for pair in pool.map(person, tasks):
            rows.extend(pair)
            print(len(rows), "of 20", flush=True)
    seal(out / "field_proxy_records.json", rows)
    seal(out / "field_proxy.json", report(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "raw", "prior", "acquisition", "student"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=3)
    run(**vars(p.parse_args()))
