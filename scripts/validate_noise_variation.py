"""Verify frozen datasets and evaluate noise variation and tissue-screen sensitivity."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.acquisition_noise import assess_rf_off, relative_sd
from pie.imaging.directional_noise import directional_noise_trials
from prepare_paired_dwi import signature
from validate_noise_reference import series

PLAN = "7bc45c1fb7779934cab4e603541ebc6a88cbca8970db7cd154d91861dd80c2f6"


def verify(out, files):
    plan = out/"plan.md"
    if signature(plan) != PLAN:
        raise ValueError("Analysis plan changed")
    inputs = {}
    for path in files:
        h = signature(path)
        label = {
            "acquired_water_phantom.zip": "[Acquired water phantom](https://doi.org/10.5281/zenodo.2483105)",
            "noise_records.json": "Previous noise_records.json",
        }.get(path.name, path.name)
        if f"| {label} | {h} |" not in plan.read_text():
            raise ValueError(f"Changed input {path.name}")
        inputs[path.name] = h
    return inputs


def run(out, noise, phantom):
    hashes = verify(out, [noise, phantom])
    report, detail = {}, {}
    with ZipFile(noise) as z:
        for name in ("raw", "norm"):
            img = nib.Nifti1Image.from_bytes(z.read(f"noise-{name}.nii"))
            if img.shape != (96, 96, 56, 72):
                raise ValueError("Unexpected noise geometry")
            if name == "raw":
                grid = img.affine.copy()
            elif not np.allclose(grid, img.affine, atol=.01, rtol=0):
                raise ValueError("Mismatched reference geometry")
            report[name], detail[name] = assess_rf_off(img.dataobj)
            del img
    phantom_rows, settings = {}, {}
    with ZipFile(phantom) as z:
        for mb in ("MBNO", "MB2", "MB3"):
            for sense in (1, 2, 3):
                key = mb+"_"+str(sense)
                img, _ = series(z, mb, sense, noise=True)
                settings[key], phantom_rows[key] = assess_rf_off(img.dataobj, patch=(8, 8, 4))
    means = [np.mean(r["level"]) for r in phantom_rows.values()]
    report["phantom"] = dict(between_cv=relative_sd(means), settings=settings)
    detail["phantom"] = phantom_rows
    seal(out/"variation_records.json", dict(inputs=hashes, rows=detail))
    seal(out/"variation.json", report)
    simulation, counts = directional_noise_trials(np.array(detail["raw"]["observed"])[:, 13],
                                                  np.array(detail["raw"]["adaptive"])[:, 13])
    seal(out/"screen_records.json", counts)
    seal(out/"screen.json", simulation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "noise", "phantom"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.out, args.noise, args.phantom)
