"""Secondary Rayleigh second-moment check on the same native RF-off images."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from human_acquisition_lock import save, study
from pie.imaging.dwi_noise import noise_profiles
from validate_massive_acquisition import compare_noise


def run(out, raw):
    hashes = study(out, raw, "noise.zip")
    for key, expected in [
        ("moment.md", "ed59b715ac8a3af344d51467d8ed2be4c239be85a7a4fd7639dc3542734c1443"),
        ("noise_records.json", "3ed90f8bc921f7fd23486d98dc3772bd8a59df31c859238d3b1587e91d3bd920"),
    ]:
        if hashlib.sha256((out/key).read_bytes()).hexdigest() != expected:
            raise ValueError("Follow-up or frozen predictions changed")
    profiles = json.loads((out/"noise_records.json").read_bytes())["rows"]["profiles"]
    with ZipFile(raw/"noise.zip") as z:
        img = nib.Nifti1Image.from_bytes(z.read("noise-raw.nii"))
        ref = noise_profiles(img.dataobj, rf_off=True, reference="moment")["rayleigh"]
    report = compare_noise(ref, profiles)
    halves = np.stack([ref[:36], ref[36:]], axis=1).reshape(72, 27)
    report.update(halves=compare_noise(halves, profiles)["reference"],
                  distinct=len(np.unique(np.median(ref, axis=0))))
    save(out, "moment", hashes, dict(reference=ref.tolist()), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    run(args.out, args.raw)
