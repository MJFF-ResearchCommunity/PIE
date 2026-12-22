"""Prepare verified reverse-encoded pairs and held-out checks for the B-Q panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import antwerp, gradients, uncompressed, verify
from pie.imaging.dwi import _b0_brain
from pie.imaging.water_geometry import heldout_topup
from prepare_paired_dwi import signature
from prepare_water_sources import store
from validate_water_tensor import locked

LOCK = "42c6219a62c6fd8feccdcb04c182de0f1413d9784a106d9b7388edcd8048016f"


def planned(prior, acquisition):
    path = prior / "prepared_antwerp.json"
    if signature(path) != LOCK:
        raise ValueError("Changed reverse-pair inventory")
    prepared = json.loads(path.read_bytes())
    records = locked(acquisition / "visits-antwerp.json")
    pairs = []
    for j in range(0, len(records), 2):
        if not all(v["qc"]["grid"] for v in prepared[j:j+2]):
            continue
        scanner = "Prisma" if j % 4 == 0 else "Skyra"
        keys = [tuple(row["key"].split("/")) for row in records[j:j+2]]
        if keys != [(keys[0][0], scanner + n) for n in ("1", "2")]:
            raise ValueError("Incorrect repeat order")
        pairs.append((j, scanner, keys))
    if len({keys[0][0] for _, _, keys in pairs}) != 10 or len(pairs) != 10:
        raise ValueError("Expected ten distinct participants")
    return pairs


def field(task):
    folder, prior, fsl, i, prefix = task
    other = prefix.with_name(prefix.name[:5] + "b0_AP")
    back = nib.load(other.with_suffix(".nii.gz"))
    meta, rev = [json.loads(t.with_suffix(".json").read_bytes()) for t in (prefix, other)]
    if (meta["PhaseEncodingDirection"] != "j" or rev["PhaseEncodingDirection"] != "j-"
            or meta["TotalReadoutTime"] != rev["TotalReadoutTime"] or back.shape[-1] != 2):
        raise ValueError("Unexpected pair metadata")
    b, v = gradients(prefix)
    path = prior / "antwerp" / f"{i}.npz"
    row = json.loads((prior / "prepared_antwerp.json").read_bytes())[i]
    if signature(path) != row["digest"]:
        raise ValueError("Changed original samples")
    with uncompressed(folder, prefix) as image, np.load(path, allow_pickle=False) as scan:
        data = np.asarray(image.dataobj)
        a = data[..., b == 0].astype(np.float32)
        if (not np.array_equal(scan["b"], b) or not np.array_equal(scan["v"], v)
                or not np.array_equal(scan["mean"], a.mean(-1))
                or not np.array_equal(scan["y"], data[tuple(scan["coords"].T)])
                or not np.array_equal(image.affine, scan["affine"])
                or any(im.header.get_xyzt_units()[0] != "mm" for im in (image, back))):
            raise ValueError("Unexpected image or gradients")
        mask = _b0_brain(scan["mean"])
        stats, hz, reference = heldout_topup(
            nib.Nifti1Image(a, image.affine), back, meta, rev, mask,
            fsl_dir=fsl, scratch=folder, export_field=True)
        archive = folder / f"{i}.npz"
        digest = store(archive, dict(hz=hz, reference=reference, affine=image.affine, mask=mask,
                                     b=b, v=v, readout=meta["TotalReadoutTime"]))
    return dict(index=i, digest=digest, image=signature(prefix.with_suffix(".nii.gz")),
                heldout=stats, pilot=row["qc"]["topup"] is not None)


def run(out, raw, prior, acquisition, fsl, jobs):
    directory = out / "fields"
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    tables = antwerp(raw)
    verify(tables, "antwerp")
    tasks = [(directory, prior, fsl, j+k, tables[key])
             for j, _, keys in planned(prior, acquisition) for k, key in enumerate(keys)]
    print("Verified original images and paired acquisition order", flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        rows = []
        for result in pool.map(field, tasks):
            rows.append(result)
            seal(directory / f"{result['index']}.json", result)
    seal(out / "fields.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "raw", "prior", "acquisition", "fsl"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    run(**vars(p.parse_args()))
