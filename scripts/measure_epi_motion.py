"""Compare uncorrected, static-field and composed correction on locked B-Q pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from collect_icv_repeats import seal
from collect_water_acquisition import references
from measure_diffusion_repeats import templates, uncompressed
from pie.imaging.diffusion_repeats import posterior_samples
from pie.imaging.epi_motion import StaticField, correct_static_series, motion_summary
from pie.imaging.water_support import score_visit
from prepare_paired_dwi import signature
from prepare_water_fields import planned
from prepare_water_sources import store
from score_water_sources import compare


def score(image, v, schedule, indices, mask, support, raw):
    b = schedule[indices]
    base = np.asarray(image.dataobj)[..., b == 0][mask].astype(float)
    mean = base.mean(axis=1)
    record = dict(cv=None, mean=None, issue="")
    if support[mask].all() and (mean > 0).all():
        record["cv"] = float(np.median(base.std(axis=1, ddof=1)/mean))
    qc, sample = posterior_samples(image, b, v, template=nib.load(raw / "T2w.nii.gz"),
                                   template_mask=nib.load(raw / "desc-brain_mask.nii.gz"))
    record.update(dice=qc["dice"])
    if sample is None:
        return dict(record, issue="placement")
    y, _, _, side, region = sample
    if not support[region].all():
        return dict(record, issue="unsupported tissue")
    fitted, _ = score_visit(y, b, v, side, references(image, b), schedule, benchmark=False,
                            frame_indices=indices)
    result = fitted["arms"]["full"].get("weaker")
    if result is None:
        return dict(record, issue="calibration")
    return dict(record, mean=result["mean"], issue="" if result["mean"] is not None else "fits",
                estimate=result)


def visit(item):
    out, raw, prefix, scanner, row, old, sample, expected = item
    i = row["index"]
    field_path = out / "fields" / f"{i}.npz"
    if (signature(field_path) != row["digest"] or signature(sample) != expected
            or signature(prefix.with_suffix(".nii.gz")) != row["image"]):
        raise ValueError("Changed image, field or raw samples")
    with uncompressed(out, prefix) as image, np.load(field_path, allow_pickle=False) as a:
        if not np.array_equal(a["affine"], image.affine):
            raise ValueError("Changed field grid")
        b, v = a["b"], a["v"]
        indices = np.flatnonzero(b != 2800)
        mask = binary_erosion(a["mask"], iterations=2)
        if mask.sum() < 1000:
            raise ValueError("Empty evaluation mask")
        hdr = image.header.copy()
        hdr.set_data_dtype(np.float32)
        data = np.asarray(image.dataobj)[..., indices].astype(np.float32)
        series = nib.Nifti1Image(data, image.affine, hdr)
        with np.load(sample, allow_pickle=False) as archive:
            points = nib.affines.apply_affine(image.affine, archive["coords"])
            if not np.array_equal(archive["y"][:, indices], data[tuple(archive["coords"].T)]):
                raise ValueError("Frozen comparison order changed")
        field = StaticField.from_hz(a["hz"], image.affine, {
            "PhaseEncodingDirection": "j", "TotalReadoutTime": float(a["readout"])})
        raw_score = score(series, v[:, indices], b, indices, mask, np.ones(mask.shape, bool), raw)
        compare(raw_score.get("estimate"), old["regions"]["atlas"]["arms"]["full"]["weaker"])
        result = dict(index=i, scanner=scanner, raw=raw_score, pilot=row["pilot"],
                      heldout=row["heldout"], error="")
        try:
            corrected = correct_static_series(series, b[indices], v[:, indices], field,
                                              raw_is_uncorrected=True, last_b0_check=a["reference"],
                                              mask=a["mask"])
        except (ValueError, RuntimeError) as exc:
            failed = dict(cv=None, mean=None, issue="correction")
            return dict(result, field=failed, composed=failed, error=str(exc)[:200])
        result["reference"] = corrected["agreement"]
        result["motion"] = motion_summary(corrected["poses"], points)
        result["digest"] = store(out / "motion" / f"{i}.npz", {
            key: corrected[key] for key in ("rotated", "poses", "field_support", "composed_support")})
        for name in ("field", "composed"):
            vectors = v[:, indices] if name == "field" else corrected["rotated"]
            im = nib.Nifti1Image(corrected[name], image.affine, hdr)
            result[name] = score(im, vectors, b, indices, mask, corrected[name+"_support"], raw)
    return result


def run(out, raw, prior, acquisition, jobs):
    templates(raw)
    (out / "motion").mkdir(mode=0o700, exist_ok=True)
    previous = prior / "fits_antwerp.json"
    if signature(previous) != "2bee63ba7584164d19eff38f4cc7e9f90d7866a141d1f7ba96bbc528cbbc8cf5":
        raise ValueError("Changed original fits")
    old = json.loads(previous.read_bytes())
    prepared = json.loads((prior / "prepared_antwerp.json").read_bytes())
    planned_rows = planned(prior, acquisition)
    fields = json.loads((out / "fields.json").read_bytes())
    if [r["index"] for r in fields] != [j+k for j, _, _ in planned_rows for k in (0, 1)]:
        raise ValueError("Unexpected scan list")
    tasks = []
    for j, scanner, keys in planned_rows:
        for k, key in enumerate(keys):
            i = j+k
            p = raw / "BQMinded_data" / key[0] / scanner / f"DKI{k+1}_PA"
            tasks.append((out, raw, p, scanner, fields[len(tasks)], old[i],
                          prior / "antwerp" / f"{i}.npz", prepared[i]["digest"]))
    with ProcessPoolExecutor(jobs) as pool:
        rows = []
        for item in pool.map(visit, tasks):
            seal(out / "motion" / f"{item['index']}.json", item)
            rows.append(item)
    seal(out / "motion_records.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "raw", "prior", "acquisition"):
        p.add_argument(key, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    run(**vars(p.parse_args()))
