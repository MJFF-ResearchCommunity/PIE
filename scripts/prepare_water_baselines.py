"""Verify native sampling and prepare an explicitly rigid-only secondary panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from collect_water_baselines import collect, inventory, opposing
from pie.imaging.dwi import preprocess
from pie.imaging.dwi_correction import validate_corrected_geometry
from pie.imaging.water_protocol import protocol_support
from prepare_paired_dwi import signature


def verify(folder, files, path):
    image = nib.load(path)
    b = np.loadtxt(path.with_suffix(".bval"))
    v = np.loadtxt(path.with_suffix(".bvec"))
    support = protocol_support(b, v)
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    if (image.shape != (120, 120, 75, 103) or image.header.get_xyzt_units()[0] != "mm"
            or not np.array_equal(np.sort(b), np.repeat([0., 250., 500., 1000., 1500.], [7, 6, 15, 15, 60]))
            or not np.array_equal(np.flatnonzero(b == 0), [0, 1, 34, 48, 68, 88, 102])
            or (support["low_axes"], support["high_axes"]) != (15, 60)
            or not support["low_rank_ok"] or not support["high_rank_ok"]
            or (metadata["PhaseEncodingDirection"], metadata["ReconMatrixPE"]) != ("j", 120)
            or metadata.get("B0FieldSource")):
        raise ValueError("Changed baseline protocol")
    fields = [json.loads((folder / k).read_bytes()) for k in opposing(files, path.relative_to(folder).as_posix())]
    if any(f.get("IntendedFor") or f.get("B0FieldIdentifier") or f["ReconMatrixPE"] == 120 for f in fields):
        raise ValueError("Reassess field eligibility before running this experiment")
    return image, b, v, support, len(fields)


def process(item):
    folder, path, index = item
    out = folder / "rigid" / str(index)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    image, b, v, support, fields = verify(folder, inventory(folder), path)
    args = dict(source=signature(path), fields=fields, support=support)
    result = out / "processed.nii"
    vectors = out / "directions.txt"
    lock = out / "record.json"
    keep = b != 250.
    if lock.exists():
        prior = json.loads(lock.read_bytes())
        if prior["inputs"] != args or prior["image"] != signature(result) or prior["vectors"] != signature(vectors):
            raise ValueError("Different processing cache")
    else:
        print("Rigid processing", index, flush=True)
        x = np.asarray(image.dataobj)[..., keep].astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Invalid input")
        processed = preprocess(dict(data=x, affine=image.affine, bvals=b[keep], bvecs=v[:, keep]))
        if not np.isfinite(processed["data"]).all():
            raise ValueError("Invalid aligned volume")
        aligned = nib.Nifti1Image(processed["data"], image.affine)
        aligned.header.set_xyzt_units("mm")
        validate_corrected_geometry(nib.Nifti1Image(x, image.affine), aligned, b[keep], processed["bvecs"])
        nib.save(aligned, result)
        np.savetxt(vectors, processed["bvecs"])
        seal(lock, dict(inputs=args, image=signature(result), vectors=signature(vectors),
                        mean_translation=processed["motion_mm_mean"], max_rotation=processed["rotation_deg_max"]))
    return signature(lock)


def prepare(folder, jobs):
    items = collect(folder, jobs)
    with ProcessPoolExecutor(jobs) as pool:
        hashes = list(pool.map(process, [(folder, path, i) for i, path in enumerate(items)]))
    seal(folder / "rigid.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    prepare(args.folder, args.jobs)
