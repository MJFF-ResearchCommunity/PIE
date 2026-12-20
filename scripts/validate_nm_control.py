"""Run all first-volume controls even if pair selection failed."""
from hashlib import md5, sha256
from pathlib import Path
import json
import sys

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nm_repeat_qc import translation_control


def run(base):
    raw = (base / "manifest-nm.json").read_bytes()
    if sha256(raw).hexdigest() != "ce7d201a2adf4efb716540f7a7ef7d3f4d26a268008a05e5aeff029f8577d035":
        raise ValueError("Inventory changed")
    previous = json.loads((base / "nm-audit.json").read_text())
    manifest = json.loads(raw)
    keys = sorted(k for k in manifest if "_run-01_" in k and k.endswith(".nii.gz"))
    if len(keys) != 22:
        raise ValueError("Expected all first acquisitions")
    errors = []
    for key, pair in zip(keys, previous, strict=True):
        p = base / key
        if md5(p.read_bytes()).hexdigest() != manifest[key][1]:
            raise ValueError("Unexpected first run")
        error = translation_control(nib.load(p))
        if "control_mm" in pair and abs(error - pair["control_mm"]) > 1e-6:
            raise ValueError("Previous control error changed")
        errors.append(error)
    return dict(n=len(errors), previous_verified=sum("control_mm" in r for r in previous),
                control=sum(e <= .5 for e in errors), median=float(np.median(errors)), maximum=max(errors))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    seal(directory / "nm-control.json", run(directory))
