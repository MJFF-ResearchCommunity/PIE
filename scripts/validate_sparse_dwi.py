"""Evaluate coverage and measured signals on the independent HHS linear sequences."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from external_imaging_inputs import retrieve
from external_open_inputs import BASE, listing
from extract_freewater_support import WEIGHTS
from pie.imaging import nigral_repeats, sparse_dwi
from pie.imaging.nigral_agreement import _median
from pie.imaging.nigral_repeats import prepare_sample
from pie.imaging.nigral_transfer import study_student
from pie.imaging.sparse_dwi import align_linear_runs, linear_protocol, sparse_signal
from pie.imaging.water_pairs import SEED
from prepare_paired_dwi import signature
from prepare_water_sources import store
from train_nigral_transfer import load_student
from validate_later_dwi import predict

HHS_LOCK = "01e24570f6c502311f12add4fb9c0ec4d5f64031cce1a0e20cbf9102bb75296b"


def verified_inventory(out, accession, digest):
    path = out / (accession + ".json")
    raw = path.read_bytes() if path.exists() else json.dumps(listing(accession), sort_keys=True).encode()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Source listing changed")
    if not path.exists():
        path.write_bytes(raw)
    return json.loads(raw)


def roster(files):
    people = sorted({k.split("/")[1] for k in files if k.endswith("_T1w.nii")})
    if len(people) != 22 or not all(re.fullmatch(r"sub-\d\d", p) for p in people):
        raise ValueError("Unexpected participant inventory")
    used, visits = set(), []
    for p in people:
        for visit in ("ses-01", "ses-02"):
            stem = f"ds005360/{p}/{visit}/"
            head = p + "_" + visit
            t1 = stem + "anat/" + head + "_T1w.nii"
            runs = [stem + "dwi/" + head + f"_acq-linear_run-{i}_dwi" for i in (1, 3)]
            for k in (t1, *(x+".nii" for x in runs)):
                if files[k][1] in used:
                    raise ValueError("Duplicate image in repeat panel")
                used.add(files[k][1])
            visits.append((t1, runs))
    return visits


def acquire(out, files, visit):
    t1, runs = visit
    for k in [t1] + [p+e for p in runs for e in (".bval", ".bvec", ".json", ".nii")]:
        retrieve((BASE + k, out / k, *files[k], None))
    inputs = []
    for p in runs:
        path = out / p
        meta = json.loads(path.with_suffix(".json").read_bytes())
        if "_acq-linear_" not in p or "spherical" in meta.get("SeriesDescription", "").lower():
            raise ValueError("Unexpected diffusion encoding")
        inputs.append((nib.load(path.with_suffix(".nii")), np.loadtxt(path.with_suffix(".bval")),
                       np.loadtxt(path.with_suffix(".bvec")), dict(meta, encoding="linear")))
    return out / t1, inputs


def report(rows):
    if len(rows) != 44:
        raise ValueError("Keep every HHS visit")
    result = dict(people=22, visits=44, issues=dict(Counter(r["issue"] for r in rows if r["issue"])),
                  reasons=dict(Counter(reason for r in rows for reason in r["reasons"])))
    flags = {}
    for key in ("original", "dual"):
        flags[key] = np.asarray([r[key] for r in rows], bool).reshape(-1, 2)
        result[key] = dict(visits=int(flags[key].sum()), pairs=int(flags[key].all(1).sum()))
    a, b = flags["original"], flags["dual"]
    smallest = np.asarray([min(r["volumes"]) if "volumes" in r else None for r in rows], float)
    adequate = (smallest.reshape(-1, 2) >= 96.-1.e-6) & b
    result.update(gained=int((b & ~a).sum()), lost=int((a & ~b).sum()),
                  minimum_mm3=float(np.nanmin(smallest)) if np.isfinite(smallest).any() else None,
                  adequate_visits=int(adequate.sum()), adequate_pairs=int(adequate.all(1).sum()),
                  technical_pass=bool(b.all() and adequate.all()),
                  gradient_changes=sum(r.get("cleared", 0) for r in rows),
                  protocols_checked=sum("support" in r for r in rows),
                  fully_sampled=sum(r.get("support", {}).get("sampling_ok", False) for r in rows))
    result["signal"] = {}
    for key in ("low", "high", "ratio"):
        y = np.asarray([r["signal"][key] if r["dual"] else None for r in rows], float).reshape(-1, 2)
        result["signal"][key] = _median(100*np.abs(y[:, 1]-y[:, 0]), SEED)
    return result


def run(out, student, fsl, replay=False):
    import torch

    torch.set_num_threads(1)
    files = verified_inventory(out, "ds005360", HHS_LOCK)
    root = out / "hhs"
    root.mkdir(exist_ok=True)
    if not replay:
        model, template = study_student(load_student(student, WEIGHTS))
    rows = []
    code = {path.name: signature(path) for path in (
        Path(__file__), Path(nigral_repeats.__file__), Path(sparse_dwi.__file__))}
    for i, visit in enumerate(roster(files)):
        path = root / f"{i}.npz"
        stamp = path.with_suffix(".json")
        if stamp.exists():
            lock = json.loads(stamp.read_bytes())
            if lock["index"] != i or lock["code"] != code:
                raise ValueError("Changed HHS checkpoint")
        elif replay:
            raise ValueError("Missing HHS checkpoint")
        else:
            t1, runs = acquire(out, files, visit)
            lock = dict(index=i, code=code, issue="")
            stage = "protocol"
            try:
                layout = linear_protocol(*runs)
                support = layout["support"]
                if (support["zeros"], support["low"], support["high"]) != (1, 6, 16):
                    raise ValueError("Changed HHS angular sampling")
                lock.update(support=support, cleared=layout["cleared"])
                stage = "structural"
                inputs = predict(model, template, t1, fsl, out)
                stage = "motion"
                image, table = align_linear_runs(*runs)
                stage = "placement"
                sample = prepare_sample(image, table["b"], np.arange(image.shape[-1]), table["rotated"], **inputs)
                lock.update(digest=store(path, sample))
                del inputs, image, sample
            except (ValueError, RuntimeError) as exc:
                print("Technical failure", stage, str(exc)[:130], flush=True)
                lock.update(issue=stage)
            seal(stamp, lock)
        if lock["issue"]:
            result = dict(original=False, dual=False, reasons=[lock["issue"]])
        else:
            if signature(path) != lock["digest"]:
                raise ValueError("Modified HHS sample")
            with np.load(path, allow_pickle=False) as sample:
                result = sparse_signal(sample)
        rows.append({**lock, **result})
        print(i+1, "of 44", flush=True)
    seal(out / "hhs_records.json", rows)
    seal(out / "hhs.json", report(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "student", "fsl"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
