"""Check matched tract placement and directional signal in a single 7T specimen."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.qsm_tract import geometry, overlap, qsm_values, robust_weights, tract_response, transfer_mask
from pie.imaging.nigral_origin import normalize_shell
from pie.imaging.regional_signal import UnresolvedRegion
from prepare_nigral_support import checked
from prepare_paired_dwi import signature

PLAN = "36ce7583d2bdd742034bdb59b7550c550d2b31f30af6f96b6c1756c1c7330390"
INPUTS = "198c2a364b2229104a9f7ffd4eeb781d920be125004afd9ff6ee6df836a80d62"


def read_frames(root, dwi, union):
    b, g, frames = [], [], []
    for i in range(116, 179, 4):
        img = nib.load(root/f"{i+2}.nii.gz")
        geometry(img, dwi)
        if img.shape != dwi.shape+(5,):
            raise ValueError("Unexpected diffusion grouping")
        b.append(np.loadtxt(root/f"{i}.txt"))
        g.append(np.loadtxt(root/f"{i+1}.txt"))
        frames.append(np.asanyarray(img.dataobj)[union])
    b, g, y = np.concatenate(b), np.hstack(g), np.hstack(frames)
    if (not np.array_equal(b, np.repeat([0., 6000.], [20, 60])) or g.shape != (3, 80)
            or not np.isfinite(g).all() or np.max(abs(g[:, :20])) > 1.e-6):
        raise ValueError("Unrecognized acquisition order")
    g = g[:, 20:]
    norms = np.linalg.norm(g, axis=0)
    if not np.allclose(norms, 1., rtol=0, atol=.01):
        raise ValueError("Gradient lengths")
    g /= norms
    repeats = int(np.sum(np.triu(abs(g.T @ g) >= np.cos(np.deg2rad(.1)), k=1)))
    return normalize_shell(y[:, 20:], y[:, :20]), g, repeats


def measure(root, summary):
    dwi, qsm = [nib.load(root/f"{i}.nii.gz") for i in (58, 70)]
    geometry(dwi)
    geometry(qsm)
    if nib.aff2axcodes(dwi.affine) != nib.aff2axcodes(qsm.affine):
        raise ValueError("Different native orientation")
    labels, native = [np.asarray(x.dataobj) == 16 for x in (qsm, dwi)]
    args = (qsm.affine, dwi.shape, dwi.affine)
    db, qb, chi = [nib.load(root/f"{i}.nii.gz") for i in (56, 69, 78)]
    for img, ref in ((db, dwi), (qb, qsm), (chi, qsm)):
        geometry(img, ref)
    brain = overlap(np.asarray(db.dataobj) > 0, transfer_mask(np.asarray(qb.dataobj) > 0, *args), dwi.affine)
    projected = transfer_mask(labels, *args)
    tract = overlap(native, projected, dwi.affine)
    shifts = {}
    for name, delta in zip(("right", "anterior", "superior", "left", "posterior", "inferior"),
                           np.vstack((np.eye(3), -np.eye(3)))*3., strict=True):
        shifts[name] = overlap(native, transfer_mask(labels, *args, shift=delta), dwi.affine)["dice"]
    placement = (brain["dice"] >= .85 and tract["dice"] >= .70 and tract["distance"] <= 2.
                 and tract["dice"] > max(shifts.values()))
    summary.update(brain=brain, tract=tract, shifts=shifts, placement=placement)
    union = native | projected
    y, vectors, duplicates = read_frames(root, dwi, union)
    summary["duplicates"] = duplicates
    table, reference = {}, None
    summary["response"] = table
    for name, mask in (("native", native), ("transfer", projected), ("weighted", projected)):
        w = (robust_weights(qsm_values(chi.dataobj, qsm.affine, np.argwhere(mask), dwi.affine))
             if name == "weighted" else np.full(mask.sum(), 1./mask.sum()))
        table[name], signal = tract_response(y[mask[union]], vectors, w, reference)
        if name == "native":
            reference = signal
    summary["passed"] = placement and not duplicates and all(x["passed"] for x in table.values())


def run(out, root):
    if signature(out/"tract.md") != PLAN:
        raise ValueError("Changed tract protocol")
    manifest = checked(root/"manifest.json", INPUTS)
    if any(signature(root/f) != expected for f, expected in manifest.items()):
        raise ValueError("Unverified source")
    summary = dict(passed=False)
    try:
        measure(root, summary)
    except (UnresolvedRegion, ValueError) as exc:
        summary["failure"] = str(exc)
    seal(out/"tract.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
