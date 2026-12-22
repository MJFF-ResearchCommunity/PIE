"""Reconstruct native coordinates and b0 diagnostics for the frozen B-Q repeat panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import antwerp, gradients, uncompressed, verify
from pie.imaging.dwi import _b0_brain
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.water_geometry import heldout_topup, image_correlation, locate_samples
from prepare_paired_dwi import signature
from validate_water_tensor import locked


def store(path, contents):
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(contents):
                raise ValueError("Recomputed source archive differs")
            for key, value in contents.items():
                stored, current = old[key], np.asarray(value)
                if (stored.dtype != current.dtype or not np.array_equal(
                        current, stored, equal_nan=current.dtype.kind in "fc")):
                    raise ValueError("Recomputed source archive differs")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **contents)
    return signature(path)


def load_geometry(job):
    out, archive, table, i, digest, fsl = job
    folder = out / "antwerp"
    if signature(archive) != digest:
        raise ValueError("Frozen scan sample differs")
    with np.load(archive, allow_pickle=False) as prior:
        b, v = gradients(table)
        if not np.array_equal(prior["b"], b) or not np.array_equal(prior["v"], v):
            raise ValueError("Unexpected acquisition gradients")
        with uncompressed(out, table) as image:
            data = np.asarray(image.dataobj)
            pts = locate_samples(data, prior["y"])
            a = data[..., b == 0].astype(np.float32)
            affine = image.affine
        y, side, refs = prior["y"], prior["side"], prior["references"]
    forward = json.loads(table.with_suffix(".json").read_bytes())
    back = table.with_name(table.name[:5] + "b0_AP")
    opposite = json.loads(back.with_suffix(".json").read_bytes())
    reverse = nib.load(back.with_suffix(".nii.gz"))
    if (reverse.shape != (*a.shape[:3], 2) or (forward["PhaseEncodingDirection"],
            opposite["PhaseEncodingDirection"]) != ("j", "j-")
            or forward["TotalReadoutTime"] != opposite["TotalReadoutTime"]):
        raise ValueError("Incorrect reverse pair")
    mean = a.mean(axis=-1)
    mask = _b0_brain(mean)
    same = np.allclose(affine, reverse.affine, atol=1.e-4, rtol=0)
    diag = dict(grid=bool(same), opposite=None, topup=None, movement=None,
                software=forward.get("SoftwareVersions"), acceleration=forward.get("ParallelReductionFactorInPlane"),
                partial_fourier=forward.get("PartialFourier"), te=forward["EchoTime"], tr=forward["RepetitionTime"])
    if same:
        r = np.asarray(reverse.dataobj, np.float32)
        diag["opposite"] = 1. - image_correlation(mean, r.mean(axis=-1), mask)
        if i < 24:
            diag["topup"] = heldout_topup(nib.Nifti1Image(a, affine), reverse, forward, opposite,
                                          mask, fsl_dir=fsl, scratch=out)
    try:
        _, tx = rigid_alignment(*(nib.Nifti1Image(a[..., j], affine) for j in (0, -1)))
    except (ValueError, RuntimeError):
        diag["motion_failed"] = True
    else:
        world = nib.affines.apply_affine(affine, pts)
        delta = nib.affines.apply_affine(tx, world) - world
        diag["movement"] = float(np.linalg.norm(delta, axis=1).mean())
    result = dict(y=y, side=side, b=b, v=v, refs=refs, coords=pts, affine=affine,
                  mean=mean, schedule=b, placed=True)
    return dict(digest=store(folder / f"{i}.npz", result), qc=diag)


def run(out, raw, acquisition, fsl, jobs):
    (out / "antwerp").mkdir(mode=0o700, parents=True, exist_ok=True)
    hashes = locked(acquisition / "inputs-antwerp.json")
    records = locked(acquisition / "visits-antwerp.json")
    tables = antwerp(raw)
    verify(tables, "antwerp")
    print("Source archive verified", flush=True)
    tasks = []
    for i, row in enumerate(records):
        source = tables[tuple(row["key"].split("/"))]
        if row["digest"] != hashes[i]:
            raise ValueError("Input order does not match the frozen run")
        tasks.append((out, acquisition / "antwerp" / f"{i}.npz", source, i, hashes[i], fsl))
    if len(tasks) != 152:
        raise ValueError("Incomplete panel")
    results = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, result in enumerate(pool.map(load_geometry, tasks)):
            results.append(result)
            if i % 10 == 0:
                print(i + 1, "of", len(tasks), flush=True)
    seal(out / "prepared_antwerp.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "raw", "acquisition", "fsl"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    run(args.out, args.raw, args.acquisition, args.fsl, args.jobs)
