"""Recheck baseline variability on identical valid support without changing region fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from collect_icv_repeats import seal
from measure_diffusion_repeats import uncompressed
from pie.imaging.epi_motion import StaticField, common_baseline_cv
from prepare_paired_dwi import signature
from prepare_water_fields import planned

LOCK = "17e45128c702e9161a14273c558abc5ed88eac4c4eba6bb4b07cae1d2d727e79"


def visit(task):
    out, prefix, row, source = task
    i = row["index"]
    fields = out / "fields" / f"{i}.npz"
    motion = out / "motion" / f"{i}.npz"
    if (i != source["index"] or signature(fields) != source["digest"]
            or signature(motion) != row["digest"]
            or signature(prefix.with_suffix(".nii.gz")) != source["image"]):
        raise ValueError("Inputs or saved transforms differ")
    with np.load(fields, allow_pickle=False) as a, np.load(motion, allow_pickle=False) as b:
        field = StaticField.from_hz(a["hz"], a["affine"], dict(
            PhaseEncodingDirection="j", TotalReadoutTime=float(a["readout"])))
        mask = binary_erosion(a["mask"], iterations=2)
        poses = b["poses"][a["b"][a["b"] != 2800] == 0]
        if not np.array_equal(poses[0], np.eye(4)):
            raise ValueError("Motion reference changed")
        with uncompressed(out, prefix) as image:
            raw = np.asarray(image.dataobj)[..., a["b"] == 0].astype(np.float32)
        data = {"raw": raw, "field": np.empty_like(raw), "composed": np.empty_like(raw)}
        for j, tx in enumerate(poses):
            for name in ("field", "composed"):
                correction = tx if name == "composed" and j else None
                values, valid = field.sample(raw[..., j], fixed_to_moving=correction)
                if np.any(b[name+"_support"] & ~valid):
                    raise ValueError("Inconsistent support")
                data[name][..., j] = values
        for name, volume in data.items():
            x = volume[mask].astype(float)
            if row[name]["cv"] is not None and not np.isclose(
                    np.median(x.std(axis=1, ddof=1)/x.mean(axis=1)), row[name]["cv"], rtol=0, atol=1.e-12):
                raise ValueError("Baseline CV changed")
        return common_baseline_cv(data, mask, b["field_support"] & b["composed_support"])


def run(out, raw, prior, acquisition, jobs):
    if (signature(out / "motion_records.json") != LOCK
            or signature(out / "fields.json") != "da95ecfe0120c863ad2d969d7c79eef82c412274985d13b7cdc44c56a7f931e6"):
        raise ValueError("Changed primary results")
    records, fields = [json.loads((out / name).read_bytes()) for name in ("motion_records.json", "fields.json")]
    paths = [raw / "BQMinded_data" / key[0] / scanner / f"DKI{k+1}_PA"
             for _, scanner, keys in planned(prior, acquisition) for k, key in enumerate(keys)]
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(visit, [(out, *args) for args in zip(paths, records, fields, strict=True)]))
    seal(out / "common_records.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "raw", "prior", "acquisition"):
        p.add_argument(key, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    run(**vars(p.parse_args()))
