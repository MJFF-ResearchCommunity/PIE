"""Paired spatial specificity and within-specimen tract measurement controls."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from collect_icv_repeats import seal
from pie.imaging.nigral_origin import angular_coefficients
from pie.imaging.qsm_tract import geometry, overlap, transfer_mask
from pie.imaging.separation_pairs import spatial_summary
from pie.imaging.tract_profiles import integrated_tract, tract_weights
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from train_neighbor_atlas import load_atlas
from validate_qsm_tract import INPUTS, read_frames
from validate_separation_pairs import PANELS, measure
from validate_tract_study import load_template


PREVIOUS = "1f26f04f72b750809214081bd7839a8d4c07ffa5932815430b16a8a6c1fac114"


def tract_control(root):
    manifest = checked(root/"manifest.json", INPUTS)
    if any(signature(root/name) != value for name, value in manifest.items()):
        raise ValueError("Changed ex vivo measurement")
    dwi, qsm, brain = [nib.load(root/f"{i}.nii.gz") for i in (58, 70, 56)]
    geometry(dwi)
    geometry(qsm)
    geometry(brain, dwi)
    native, source = [np.asarray(im.dataobj) == 16 for im in (dwi, qsm)]
    hard = transfer_mask(source, qsm.affine, dwi.shape, dwi.affine)
    prob = integrated_tract(source, qsm.affine, dwi.shape, dwi.affine)
    use = binary_dilation(prob > 0., iterations=2) & (np.asarray(brain.dataobj) > 0)
    core = binary_erosion(native)
    both = core | use
    y, g, duplicates = read_frames(root, dwi, both)
    if duplicates or not core.any():
        raise ValueError("Expected a tract interior and distinct gradients")
    weights = tract_weights(prob[use], hard[use])
    ref = angular_coefficients(y[core[both]].mean(axis=0, keepdims=True), g)[0]
    if np.linalg.norm(ref) < 1.e-12:
        raise ValueError("Unresolved interior reference")
    table = {}
    for name, w in weights.items():
        vec = angular_coefficients((w @ y[use[both]])[None, :], g)[0]
        cos = float(vec @ ref/(np.linalg.norm(vec)*np.linalg.norm(ref)))
        error = float(np.linalg.norm(vec-ref)/np.linalg.norm(ref))
        table[name] = dict(cosine=cos, error=error)
    dice = overlap(native, hard, dwi.affine)["dice"]
    estimate = table["separate"]
    passed = (core.sum() >= 20 and dice >= .70 and estimate["cosine"] >= .90
              and estimate["error"] < min(table[k]["error"] for k in ("soft", "hard")))
    return dict(passed=bool(passed), core=int(core.sum()), support=int(use.sum()), dice=dice, rows=table)


def run(out, prior, visits, exo):
    template = load_template(out, "template")
    atlas = load_atlas(prior)
    previous = checked(prior/"human_records.json", PREVIOUS)
    records, summary = {}, {}
    for key, n in PANELS.items():
        rows = measure(visits, key, atlas, template=template)["support"]
        if any(r["smooth"] != p["smooth"] for r, p in zip(rows, previous[key]["support"], strict=True)):
            raise ValueError("Original human measurements changed")
        records[key] = rows
        summary[key] = spatial_summary(rows, n//2)
    seal(out/"paired_records.json", records)
    seal(out/"paired.json", summary)
    seal(out/"specimen.json", tract_control(exo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "visits", "exo"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
