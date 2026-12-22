"""Estimate an image-scale noise index from registered b0 SNR values, one block at a time."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from collect_icv_repeats import seal
from pie.imaging.acquisition_noise import (
    assess_rf_off, block_summary, check_linkage, relative_sd,
)
from validate_massive_acquisition import read_table, SESSIONS, SETS
from validate_noise_variation import verify


def lookup(path):
    import xlrd

    sheet = xlrd.open_workbook(str(path)).sheet_by_name("Lookup")
    labels = sheet.row_values(0)
    if (labels[1:4] != ["Scan order", "Session NR", "Set NR"] or labels[8] != "B-value"
            or labels[28] != "SNR method 1" or sheet.nrows != 8001):
        raise ValueError("Unexpected release or headers")
    rows = sorted((sheet.row_values(i) for i in range(1, sheet.nrows)), key=lambda r: r[1])
    if [r[1] for r in rows] != list(range(1, 8001)):
        raise ValueError("Missing or duplicated acquisition positions")
    blocks = []
    for index in range(1, 73):
        subset = [r for r in rows if r[3] == index]
        group = {(r[2], r[5], r[6]) for r in subset}
        if len(group) != 1:
            raise ValueError("Ambiguous set identity")
        session, phase, polarity = group.pop()
        if (session != (index-1)//4+1 or polarity not in ("pos", "neg")
                or phase not in ("A", "P") or len(subset) != (120 if session <= 8 else 104)):
            raise ValueError("Unrecognized acquisition grouping")
        b = np.array([r[8] for r in subset], float)
        snr = np.array([r[28] for r in subset if r[8] == 0], float)
        if (not np.isfinite(b).all() or (b < 0).any() or not np.isfinite(snr).all()
                or (snr <= 0).any() or len(snr) < 2 or b[0] != 0):
            raise ValueError("No usable b0 SNR reference")
        name = SESSIONS[int(session)-1]+"-"+phase+polarity[0]
        blocks.append(dict(name=name, session=int(session), index=index, b=b.tolist(),
                           b0_snr=snr.tolist(), median_snr=float(np.median(snr))))
    if {row["name"] for row in blocks} != {s+"-"+k for s in SESSIONS for k in SETS}:
        raise ValueError("Incomplete phase or polarity coverage")
    return blocks


def baseline_means(data):
    y = np.asarray(data, float)
    if y.ndim != 4 or not y.shape[-1] or not np.isfinite(y).all() or np.min(y) < 0:
        raise ValueError("Invalid baseline images")
    mask = y[..., 0] > threshold_otsu(y[..., 0])
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("No connected foreground")
    selected = 1+np.argmax(np.bincount(labels.ravel())[1:])
    interior = ndimage.binary_erosion(labels == selected, iterations=1)
    if not interior.any():
        raise ValueError("No foreground after erosion")
    return y[interior].mean(axis=0)


def observe(z, block):
    image = nib.Nifti1Image.from_bytes(z.read(block["name"]+".nii"))
    b = np.asarray(block["b"])
    if image.shape != (96, 96, 56, len(b)):
        raise ValueError("Wrong signal shape")
    signals = baseline_means(np.asarray(image.dataobj)[..., b == 0])
    ratios = signals / np.asarray(block["b0_snr"])
    return dict(means=signals.tolist(), index_value=float(ratios[0]), ratio_cv=relative_sd(ratios))


def summarize(blocks):
    s = np.array([r["session"] for r in blocks])
    snr = np.array([r["median_snr"] for r in blocks])
    early, late = (float(np.median(np.median(snr[subset].reshape(-1, 4), 1)))
                   for subset in [s <= 8, s > 8])
    report = dict(volumes=sum(len(r["b"]) for r in blocks), blocks=len(blocks),
                  snr=block_summary(snr, s), early=early, late=late, protocol_change=late/early-1,
                  schedule_passes=sum(r["schedule"] for r in blocks))
    if not all("index_value" in r for r in blocks):
        report["reason"] = "Missing or incompatible schedules or baseline measurements"
        return report
    target = np.array([r["index_value"] for r in blocks])
    cv = float(np.median([r["ratio_cv"] for r in blocks]))
    report.update(index=block_summary(target, s), median_ratio_cv=cv, consistent=cv <= .05)
    for name in ("ordinal", "spectral", "baseline"):
        metrics = check_linkage([r[name] for r in blocks], target, s)
        metrics["passes"] = bool(len(blocks) == 72 and cv <= .05 and all(
            metrics[k] is not None and metrics[k] >= .70 for k in ("overall", "within")))
        report[name] = metrics
    return report


def run(out, raw, table, prior):
    hashes = verify(out, [raw/"DTIraw.zip", raw/"bmatfiles-all.zip", raw/"noise.zip", table, prior])
    blocks = lookup(table)
    with ZipFile(raw/"bmatfiles-all.zip") as z:
        for row in blocks:
            b, _ = read_table(z, row["name"])
            diff = np.abs(b-np.array(row["b"]))
            row.update(schedule=bool(np.max(diff) <= 20 and np.array_equal(b == 0, np.array(row["b"]) == 0)),
                       max_b_error=float(np.max(diff)))
    print("Validated schedules", sum(r["schedule"] for r in blocks), flush=True)
    if all(r["schedule"] for r in blocks):
        with ZipFile(raw/"noise.zip") as z:
            img = nib.Nifti1Image.from_bytes(z.read("noise-raw.nii"))
            _, reference = assess_rf_off(img.dataobj)
            del img
        predictions = {r["block"]: r for r in json.loads(prior.read_bytes())["rows"]["profiles"]}
        with ZipFile(raw/"DTIraw.zip") as z:
            for row, scale in zip(blocks, reference["level"], strict=True):
                entry = predictions[row["name"]]
                row.update(ordinal=scale, spectral=float(np.median(entry["spectral"])),
                           baseline=float(np.median(entry["baseline"])))
                try:
                    row.update(observe(z, row))
                except ValueError as exc:
                    row["failure"] = str(exc)
                if row["index"] % 12 == 0:
                    print("Processed", row["index"], flush=True)
    seal(out/"blocks_records.json", dict(inputs=hashes, rows=blocks))
    seal(out/"blocks.json", summarize(blocks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("out", "raw", "table", "prior"):
        parser.add_argument(item, type=Path)
    args = parser.parse_args()
    run(args.out, args.raw, args.table, args.prior)
