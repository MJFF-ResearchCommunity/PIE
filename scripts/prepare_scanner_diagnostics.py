"""Rebuild the small compatible panel with saved fields, poses and gradients."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from collect_icv_repeats import seal
from external_imaging_inputs import CHECK, fingerprint
from measure_diffusion_repeats import templates, uncompressed
from pie.imaging.diffusion_repeats import _placement
from pie.imaging.dwi_support import brain_agreement, contrast_support, map_brain
from pie.imaging.epi_motion import StaticField
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.water_diagnostics import reference_level, regional_fit, signal_profile
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from prepare_water_fields import planned
from prepare_water_sources import store
from score_water_sources import compare


def anatomical_check(folder, fixed, masks, center):
    t1 = nib.load(folder / "T1_defaced.nii.gz")
    supplied = nib.load(folder / "T1_BrainMask.nii.gz")
    values = np.asarray(supplied.dataobj)
    if (t1.shape != supplied.shape or not np.isin(values, (0, 1)).all()
            or not np.allclose(t1.affine, supplied.affine, rtol=0, atol=1.e-4)):
        raise ValueError("Invalid structural brain reference")
    _, tx = rigid_alignment(fixed, t1)
    reference = map_brain(values.astype(bool), t1, fixed, tx)
    grid = np.indices(fixed.shape).reshape(3, -1).T
    dist = np.linalg.norm(nib.affines.apply_affine(fixed.affine, grid) - center, axis=1)
    near = dist.reshape(fixed.shape) <= 20
    return {name: brain_agreement(masks[name], reference, near) for name in ("original", "vote")}


def measure(where, raw, folder, image, a, m, old, fsl):
    affine = image.affine
    if not np.array_equal(affine, a["affine"]):
        raise ValueError("Field grid changed")
    field = StaticField.from_hz(a["hz"], affine, dict(
        PhaseEncodingDirection="j", TotalReadoutTime=float(a["readout"])))
    schedule, v, poses = a["b"], m["rotated"], m["poses"]
    idx = np.flatnonzero(schedule != 2800)
    b = schedule[idx]
    series = np.empty((*image.shape[:3], len(idx)), np.float32, order="F")
    observed = np.ones(series.shape[:3], bool)
    for pos, frame in enumerate(idx):
        y = np.asarray(image.dataobj[..., int(frame)], np.float32)
        series[..., pos], valid = field.sample(y, fixed_to_moving=poses[pos] if pos else None)
        observed &= valid
    if not np.array_equal(observed, m["composed_support"]):
        raise ValueError("Corrected grid support changed")
    zeros = series[..., b == 0]
    base = zeros.mean(axis=-1, dtype=np.float32)
    fixed = nib.Nifti1Image(base, affine)
    low = nib.Nifti1Image(series[..., b == 700].mean(-1), affine)
    masks, _ = contrast_support(fixed, low, fsl, scratch=where.parent)
    mask = masks["original"]
    labels, dice = _placement(fixed, mask, nib.load(raw / "T2w.nii.gz"),
                              nib.load(raw / "desc-brain_mask.nii.gz"))
    region = labels >= 100
    if dice != old["dice"] or not observed[region].all():
        raise ValueError("Changed atlas placement or unavailable imaging data")
    coords, side, y = np.argwhere(region), labels[region] % 10, series[region]
    refs = zeros[binary_erosion(mask)]
    estimate, qc, _ = regional_fit(y, schedule, idx, v, side, refs)
    compare(estimate, old["estimate"])
    xyz = nib.affines.apply_affine(affine, coords)
    center = np.mean([xyz[side == k].mean(axis=0) for k in (1, 2)], axis=0)
    structural = anatomical_check(folder, fixed, masks, center)
    signal = signal_profile(y, b, reference_level(refs), low=700, high=1200)
    shift = np.median(np.abs(field.shift[region])) * np.linalg.norm(affine[:3, field.axis])
    digest = store(where, dict(mean=base, mask=mask, affine=affine, coords=coords, side=side,
                               schedule=schedule, idx=idx, v=v, refs=refs, y=y))
    return dict(digest=digest, signal=signal, qc=qc, brain=structural, shift_mm=float(shift))


def run(out, raw, alignment, prior, acquisition, fsl):
    templates(raw)
    scenarios = planned(prior, acquisition)
    fields = checked(alignment / "fields.json", "da95ecfe0120c863ad2d969d7c79eef82c412274985d13b7cdc44c56a7f931e6")
    rows = checked(alignment / "motion_records.json", "17e45128c702e9161a14273c558abc5ed88eac4c4eba6bb4b07cae1d2d727e79")
    common = checked(alignment / "common_records.json", "5bc857c05599aceb1ab9113255a1fd3eeacd0291a08efb262eb31fdec739afdc")
    original = checked(prior / "fits_antwerp.json", "2bee63ba7584164d19eff38f4cc7e9f90d7866a141d1f7ba96bbc528cbbc8cf5")
    if len(scenarios) != 10 or len(fields) != len(rows) or len(rows) != 20 or len(common) != 20:
        raise ValueError("Changed panel size")
    archive = raw / "BQMinded_data.zip"
    if fingerprint(archive) != CHECK:
        raise ValueError("Changed source archive")
    target = out / "scans"
    target.mkdir(exist_ok=True)
    records = []
    with ZipFile(archive) as source:
        for j, scanner, keys in scenarios:
            folder = raw / "BQMinded_data" / keys[0][0] / scanner
            for name in ("T1_defaced.nii.gz", "T1_BrainMask.nii.gz"):
                path = folder / name
                if zlib.crc32(path.read_bytes()) != source.getinfo(path.relative_to(raw).as_posix()).CRC:
                    raise ValueError("Structural inputs changed")
            for k in range(2):
                z, i = len(records), j+k
                motion, field = rows[z], fields[z]
                p = folder / f"DKI{k+1}_PA"
                a = alignment / "fields" / f"{i}.npz"
                m = alignment / "motion" / f"{i}.npz"
                if (i != motion["index"] or i != field["index"] or scanner != motion["scanner"]
                        or signature(a) != field["digest"] or signature(m) != motion["digest"]
                        or signature(p.with_suffix(".nii.gz")) != field["image"]):
                    raise ValueError("Changed order, source, poses or field")
                compare(motion["raw"].get("estimate"), original[i]["regions"]["atlas"]["arms"]["full"]["weaker"])
                path = target / f"{i}.npz"
                stamp = path.with_suffix(".json")
                lock = signature(Path(__file__))
                if stamp.exists():
                    row = json.loads(stamp.read_bytes())
                    if row["code"] != lock or row["digest"] != signature(path) or row["index"] != i:
                        raise ValueError("Changed checkpoint")
                else:
                    with uncompressed(out, p) as image, np.load(a) as data, np.load(m) as pose:
                        result = measure(path, raw, folder, image, data, pose, motion["composed"], fsl)
                    row = dict(result, scanner=scanner, index=i, code=lock, motion=motion["motion"],
                               global_cv=common[z]["cv"]["composed"], raw=motion["raw"]["mean"],
                               control=motion["composed"]["estimate"])
                    seal(stamp, row)
                records.append(row)
                print(len(records), "of 20", flush=True)
    seal(out / "scanner_inputs.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "raw", "alignment", "prior", "acquisition", "fsl"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
