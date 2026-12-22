"""Lock the two anatomical references and the equal-budget pose schedule."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

from collect_icv_repeats import seal
from pie.imaging.nigral_alignment import rigid_alignment
from pie.imaging.tract_profiles import TractTemplate, build_templates
from pie.imaging.weak_sources import choose_schedule
from prepare_paired_dwi import signature
from prepare_water_sources import store


PLANS = {"plan": "d14e7f05630430452623e86f79888b342614bf96d2563feff31a59f5786cd243",
         "weak": "a16332a051ad3537a7cbed92699a3ada7e6c161310b3221ffc168499f264e26c",
         "design": "d5e877c9ece6c3e18bb51c6727277cc09c9df3bb9466789c12d362cd180a669e"}
JHU = {
    "JHU-labels.xml": "84aaf30b7aa85a1f8cbb2b2afda368d9db515336dcc2b1df634e857dfa5b8218",
    "JHU-tracts.xml": "d97e37ecca7c8675976f8e7d222e58aa3ce8b20243040c588c6cfcc5b1ab2a65",
    "JHU/JHU-ICBM-labels-1mm.nii.gz": "3c3f5d2f1250a3df60982acff35a75b99fd549a05d5f8124a63f78221aa0ec16",
    "JHU/JHU-ICBM-tracts-prob-1mm.nii.gz": "4dc855d08ffe4899e9b88a71440af3a8d08a80be6360398a1e017dc76556d942",
    "JHU/JHU-ICBM-T2-1mm.nii.gz": "33d49a9e37ff9d81f5203747a1b118e7e150d0c7832844ed935c8ae576c493f4",
}
PD = {"PD25-T2star-template-1mm.nii.gz": "cdf8b43004011d72b884d1ba099b699de5f204cc1a92eb58084fd35b22f96310",
      "PD25-subcortical-1mm.nii.gz": "3ee19e8c166551620f4a612e5c10486fdb295f98aa038f350a2054be0ded617b"}


def verify(out):
    if any(signature(out/(k+".md")) != v for k, v in PLANS.items()):
        raise ValueError("Changed protocol")


def prepare(out, fsl, pd):
    verify(out)
    seal(out/"schedule.json", choose_schedule())
    for folder, hashes in ((fsl, JHU), (pd, PD)):
        if any(signature(folder/k) != v for k, v in hashes.items()):
            raise ValueError("Unexpected atlas data")
    fixed, sn = [nib.load(pd/k) for k in PD]
    labels, prob, t2 = [nib.load(fsl/k) for k in JHU if k.endswith(".nii.gz")]
    for a, b in ((fixed, sn), (labels, prob), (labels, t2)):
        if a.shape != b.shape[:3] or not np.allclose(a.affine, b.affine):
            raise ValueError("Unmatched reference geometry")
    centers = []
    for label in (3, 4):
        points = apply_affine(sn.affine, np.argwhere(np.asanyarray(sn.dataobj) == label))
        centers.append(points[points[:, 1] < np.median(points[:, 1])].mean(0))
    centers = np.array(centers)
    _, transform = rigid_alignment(fixed, t2)
    cst = np.stack([np.asarray(prob.dataobj[..., j]) for j in (2, 3)])
    template, stress = build_templates(np.asanyarray(labels.dataobj), cst, labels.affine, transform, centers)
    output = {}
    for name, item in (("template", template), ("stress", stress)):
        output[name] = store(out/(name+".npz"), vars(item))
    seal(out/"geometry.json", dict(digests=output, travel=np.linalg.norm(
        apply_affine(transform, centers)-centers, axis=1).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "fsl", "pd"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
